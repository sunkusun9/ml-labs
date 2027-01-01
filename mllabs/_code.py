import ast
import gc
import importlib
import importlib.util
import json
import keyword
import pickletools
import re
import site
import sys
import sysconfig
import weakref
from importlib.machinery import ModuleSpec
from importlib.metadata import distribution, packages_distributions
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from ._files import numbered, write_text
from ._lock import LOCK_WAIT, OperationLock

PACKAGE = 'project'

_NAME_RE = re.compile(r'[a-z][a-z0-9_]*')
_VERSION_RE = re.compile(r'v([1-9][0-9]*)')
_MODULE_RE = re.compile(r'project\.([a-z][a-z0-9_]*)(?:\.v([1-9][0-9]*))?')
_REF_RE = re.compile(r'project\.([a-z][a-z0-9_]*)(?:\.v([1-9][0-9]*))?\.(\w+)')
_USED_RE = re.compile(r'project\.([a-z][a-z0-9_]*)\.v([1-9][0-9]*)(?:[. ]\w+)?')
_REF_KEYS = ('__ref__', '__callable__')

_mounted = weakref.WeakSet()


# ----------------------------------------------------------------------
# what code imports
# ----------------------------------------------------------------------

def is_local_module(name):
    if name == 'mllabs' or name in sys.builtin_module_names or name in sys.stdlib_module_names:
        return False
    if name == '__main__':
        return True
    try:
        spec = importlib.util.find_spec(name)
    except ValueError:
        return True
    if spec is None:
        return False
    found = [spec.origin] if spec.has_location else list(spec.submodule_search_locations or [])

    def inside(roots):
        roots = [Path(r).resolve() for r in roots]
        return bool(found) and all(
            any(Path(f).resolve().is_relative_to(r) for r in roots) for f in found)

    return not (inside({sysconfig.get_path('purelib'), sysconfig.get_path('platlib'),
                        site.getusersitepackages(), *site.getsitepackages()})
                or inside(_editable_roots(name)))


def _editable_roots(name):
    roots = []
    for dist in packages_distributions().get(name, []):
        direct = json.loads(distribution(dist).read_text('direct_url.json') or '{}')
        if direct.get('dir_info', {}).get('editable'):
            roots.append(url2pathname(urlparse(direct['url']).path))
    return roots


def local_imports(code):
    names, local = set(), set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names.update(a.name.partition('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                local.add('.' * node.level + (node.module or ''))
            else:
                names.add(node.module.partition('.')[0])
    names.discard(PACKAGE)
    return sorted(local | {n for n in names if is_local_module(n)})


def project_imports(code):
    """``{(name, version)}`` of the project code that *code* imports, once pinned."""
    found = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            modules = [node.module, *(f'{node.module}.{a.name}' for a in node.names)]
        else:
            continue
        for module in modules:
            m = _MODULE_RE.fullmatch(module)
            if m and m[2]:
                found.add((m[1], int(m[2])))
    return found


def store_loads(code):
    """``(name, version)`` expressions of each ``<project>.code.load()`` in *code*."""
    for node in ast.walk(ast.parse(code)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'load' and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == 'code'):
            given = dict(zip(('name', 'version'), node.args))
            given.update((k.arg, k.value) for k in node.keywords)
            unpacked = None in given or any(isinstance(a, ast.Starred) for a in node.args)
            if not unpacked:
                yield given.get('name'), given.get('version', ast.Constant(None))


def loaded_code(code):
    """``{(name, version)}`` of the loads in *code* that write both out."""
    return {(n.value, v.value) for n, v in store_loads(code)
            if isinstance(n, ast.Constant) and isinstance(v, ast.Constant) and v.value is not None}


def unversioned_loads(code):
    return [ast.unparse(n) for n, v in store_loads(code)
            if n is not None and isinstance(v, ast.Constant) and v.value is None]


def _pinned_import(node, store, own):
    def latest(name):
        if name == own:
            raise ValueError(f"Code '{own}' imports itself. Name an older version, "
                             f"as in {PACKAGE}.{own}.v1, if that is what it needs")
        return store.latest(name)

    if isinstance(node, ast.Import):
        aliases, changed = [], False
        for a in node.names:
            m = _MODULE_RE.fullmatch(a.name)
            if m and m[2]:
                store.get(m[1], int(m[2]))
            elif m and a.asname:
                a = ast.alias(f'{a.name}.v{latest(m[1])}', a.asname)
                changed = True
            elif a.name.partition('.')[0] == PACKAGE:
                raise ValueError(f"Cannot tell the version in 'import {a.name}'. Write "
                                 f"'from {PACKAGE} import <name>' or "
                                 f"'from {PACKAGE}.<name> import <class or function>'")
            aliases.append(a)
        return ast.unparse(ast.Import(aliases)) if changed else None

    if node.level or node.module.partition('.')[0] != PACKAGE:
        return None
    if node.module == PACKAGE:
        if any(not _NAME_RE.fullmatch(a.name) for a in node.names):
            raise ValueError(f"'{ast.unparse(node)}' does not name code of the project")
        return '; '.join(f'from {PACKAGE}.{a.name} import v{latest(a.name)} as {a.asname or a.name}'
                         for a in node.names)
    m = _MODULE_RE.fullmatch(node.module)
    if m is None:
        raise ValueError(f"'{ast.unparse(node)}' does not name code of the project")
    if m[2]:
        store.get(m[1], int(m[2]))
        return None
    versions = [_VERSION_RE.fullmatch(a.name) for a in node.names]
    if all(versions):
        for v in versions:
            store.get(m[1], int(v[1]))
        return None
    if any(versions):
        raise ValueError(f"'{ast.unparse(node)}' mixes versions of the module with names "
                         f"inside it. Import them separately")
    return ast.unparse(ast.ImportFrom(f'{node.module}.v{latest(m[1])}', node.names, 0))


def pin_imports(code, store, own=None):
    edits = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            new = _pinned_import(node, store, own)
            if new is not None:
                edits.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, new))
    if not edits:
        return code
    lines = code.encode().split(b'\n')
    for line, col, end_line, end_col, new in sorted(edits, reverse=True):
        lines[line - 1:end_line] = [
            lines[line - 1][:col] + new.encode() + lines[end_line - 1][end_col:]]
    return b'\n'.join(lines).decode()


# ----------------------------------------------------------------------
# names in definitions
# ----------------------------------------------------------------------

def _pin_ref(ref, store, move):
    if not ref.startswith(f'{PACKAGE}.'):
        return ref
    m = _REF_RE.fullmatch(ref)
    if m is None or m[2] is None and _VERSION_RE.fullmatch(m[3]):
        raise ValueError(f"{ref!r} does not name a class or function of the project's code. "
                         f"Write {PACKAGE}.<name>.<class or function>")
    name, version, attr = m.groups()
    if version is None or name in move:
        version = store.latest(name)
    else:
        store.get(name, int(version))
    return f'{PACKAGE}.{name}.v{version}.{attr}'


def pin_params(value, store, move=()):
    """*value* with every class or function of the project it names pinned to a version.

    Only ``__ref__`` and ``__callable__`` name one; any other string is data.
    """
    if store is None:
        return value
    if isinstance(value, dict):
        return {k: _pin_ref(v, store, move) if k in _REF_KEYS and isinstance(v, str)
                else pin_params(v, store, move) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(pin_params(v, store, move) for v in value)
    return value


def pin_spec(spec, store, move=()):
    if store is not None and isinstance(spec, str):
        return _pin_ref(spec, store, move)
    return pin_params(spec, store, move)


def pin_definition(obj, store):
    if store is not None:
        obj.processor = pin_spec(obj.processor, store)
        obj.adapter = pin_spec(obj.adapter, store)
        obj.params = pin_params(obj.params, store)


def same_ref(wanted, ref):
    """Whether *ref* is what *wanted* names, where no version means any version."""
    if wanted == ref:
        return True
    w = _REF_RE.fullmatch(wanted)
    r = _REF_RE.fullmatch(ref or '')
    return bool(w and r and w[2] is None and (w[1], w[3]) == (r[1], r[3]))


def any_version_glob(ref):
    """An SQLite ``GLOB`` pattern for what *ref* names in every version, or ``None``."""
    m = _REF_RE.fullmatch(ref)
    return f'{PACKAGE}.{m[1]}.v[1-9]*.{m[3]}' if m and m[2] is None else None


def _names_in(spec, is_name=True):
    if isinstance(spec, str):
        if is_name:
            yield spec
    elif isinstance(spec, dict):
        for k, v in spec.items():
            yield from _names_in(v, k in _REF_KEYS)
    elif isinstance(spec, (list, tuple)):
        for v in spec:
            yield from _names_in(v, False)


def _versions_in(names):
    return {(m[1], int(m[2])) for m in map(_USED_RE.fullmatch, names) if m}


def used_code(*specs):
    """``{(name, version)}`` named by *specs*: processors, adapters, params."""
    return _versions_in(name for spec in specs for name in _names_in(spec))


def pickled_code(data):
    """``{(name, version)}`` named in the pickle *data*, read without loading it."""
    return _versions_in(arg for _, arg, _ in pickletools.genops(data) if isinstance(arg, str))


# ----------------------------------------------------------------------
# stores
# ----------------------------------------------------------------------

class _Source:

    def _closure(self, name, version):
        if self._read(name, version) is None:
            return None
        files, todo = {}, [(name, version)]
        while todo:
            key = todo.pop()
            if key not in files:
                files[key] = self._read(*key)
                todo.extend(project_imports(files[key] or ''))
        return files

    def _mount(self):
        _mounted.add(self)
        for module in list(sys.modules):
            m = _MODULE_RE.fullmatch(module)
            if not m or not m[2]:
                continue
            files = self._closure(m[1], int(m[2]))
            if files is not None and files != getattr(sys.modules[module], '__code_files__', files):
                del sys.modules[module]
                vars(sys.modules[module.rpartition('.')[0]]).pop(f'v{m[2]}', None)


class CodeBundle(_Source):
    """Code that travels with what uses it, such as an Inferencer."""

    def __init__(self, files):
        self.files = files
        self._mount()

    def __reduce__(self):
        return CodeBundle, (self.files,)

    @classmethod
    def of(cls, used):
        files = {}
        for name, version in sorted(used):
            files.update(_find(name, version)[1])
        return cls(files) if files else None

    def names(self):
        return sorted({n for n, _ in self.files})

    def _has(self, name):
        return name in self.names()

    def _read(self, name, version):
        return self.files.get((name, version))

    def _origin(self, name, version):
        return f'<{PACKAGE}.{name}.v{version}>'

    def __repr__(self):
        return f"<CodeBundle {[f'{n}/v{v}' for n, v in sorted(self.files)]}>"


class CodeStore(_Source):

    def __init__(self, path):
        self.path = Path(path).absolute()
        self._mount()

    def __reduce__(self):
        return CodeStore, (self.path,)

    def set(self, name, source):
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name) or keyword.iskeyword(name):
            raise ValueError(f"Invalid code name {name!r}: use lowercase letters, digits and "
                             f"underscores, starting with a letter, and no Python keyword")
        code = self._source_of(name, source)
        self.path.mkdir(parents=True, exist_ok=True)
        with OperationLock(self.path).hold('set', f"Code of {self.path.parent}", wait=LOCK_WAIT):
            code = pin_imports(code, self, own=name)
            version = max(self.versions(name), default=0)
            if version and self.get(name, version) == code:
                return version
            version += 1
            path = self._file(name, version)
            path.parent.mkdir(exist_ok=True)
            write_text(path, code)
        self._mount()
        return version

    @staticmethod
    def _source_of(name, source):
        if isinstance(source, str) and '\n' in source:
            code = source
        elif isinstance(source, (str, Path)) and Path(source).suffix == '.py':
            code = Path(source).read_text(encoding='utf-8-sig')
        else:
            raise TypeError(f"Code '{name}' has to be the path of a .py file or the code itself, "
                            f"got {source!r}")
        code = code.replace('\r\n', '\n').replace('\r', '\n')
        try:
            compile(code, name, 'exec', dont_inherit=True)
            local = local_imports(code)
        except SyntaxError as e:
            raise ValueError(f"Code '{name}' is not valid Python: {e}") from e
        if local:
            raise ValueError(
                f"Code '{name}' imports local files: {', '.join(local)}. Their code would not be "
                f"stored. Add them to the project too, and import them from '{PACKAGE}'.")
        return code

    def _file(self, name, version):
        return self.path / name / f'v{version}.py'

    def _has(self, name):
        return bool(self.versions(name))

    def _read(self, name, version):
        if not _NAME_RE.fullmatch(name):
            return None
        try:
            return self._file(name, version).read_bytes().decode()
        except FileNotFoundError:
            return None

    def _origin(self, name, version):
        return str(self._file(name, version))

    def names(self):
        if not self.path.is_dir():
            return []
        return sorted(p.name for p in self.path.iterdir()
                      if _NAME_RE.fullmatch(p.name) and self.versions(p.name))

    def versions(self, name):
        return numbered(self.path / name, 'v', '.py') if _NAME_RE.fullmatch(name) else []

    def latest(self, name):
        versions = self.versions(name)
        if not versions:
            raise KeyError(f"The project has no code named {name!r}. It has {self.names()}. "
                           f"Add it with project.code.set({name!r}, 'file.py')")
        return versions[-1]

    def get(self, name, version=None):
        code = self._read(name, self.latest(name) if version is None else version)
        if code is None:
            raise KeyError(f"Code '{name}' has no version {version}. It has {self.versions(name)}")
        return code

    def load(self, name, version=None):
        version = self.latest(name) if version is None else version
        self.get(name, version)
        return importlib.import_module(f'{PACKAGE}.{name}.v{version}')

    def list(self):
        return [{'name': n, 'version': v[-1], 'versions': v}
                for n in self.names() for v in [self.versions(n)]]

    def imported_by(self, name, version):
        return [(n, v) for n in self.names() for v in self.versions(n)
                if (name, version) in project_imports(self.get(n, v))]

    def remove_version(self, name, version):
        self.get(name, version)
        if version == self.latest(name):
            raise ValueError(f"Version {version} of code {name!r} is the latest one, which is "
                             f"what a name without a version means")
        users = [f'{n}/v{v}' for n, v in self.imported_by(name, version)]
        if users:
            raise ValueError(f"Version {version} of code {name!r} is imported by {', '.join(users)}")
        self._file(name, version).unlink()

    def __contains__(self, name):
        return self._has(name)

    def __repr__(self):
        return f"<CodeStore {self.path}>"


def mounted_stores():
    return [s for s in _mounted if isinstance(s, CodeStore)]


# ----------------------------------------------------------------------
# import
# ----------------------------------------------------------------------

def _candidates(name, version):
    found = []
    for store in list(_mounted):
        files = store._closure(name, version)
        if files is not None:
            found.append((store, files))
    return found


def _find(name, version):
    found = _candidates(name, version)
    if any(files != found[0][1] for _, files in found):
        found = None
        gc.collect()
        found = _candidates(name, version)
    if not found:
        raise ModuleNotFoundError(
            f"No version {version} of project code {name!r} is open. Open its Project, or give "
            f"code=CodeStore('<project>/code') to what is opened without one",
            name=f'{PACKAGE}.{name}.v{version}')
    if any(files != found[0][1] for _, files in found):
        where = sorted({s._origin(name, version) for s, _ in found})
        raise ImportError(
            f"{PACKAGE}.{name}.v{version} is different code in projects that are open together: "
            f"{', '.join(where)}. Use them in separate processes",
            name=f'{PACKAGE}.{name}.v{version}')
    return found[0]


class _PackageLoader:

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        def missing(attr):
            raise AttributeError(
                f"module {module.__name__!r} has no attribute {attr!r}. Code of a project is "
                f"used by version, as in {PACKAGE}.<name>.v1")
        module.__getattr__ = missing


class _CodeLoader:

    def __init__(self, files, source, origin):
        self.files = files
        self.source = source
        self.origin = origin

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__code_files__ = self.files
        module.__file__ = self.origin
        exec(compile(self.source, self.origin, 'exec', dont_inherit=True), vars(module))

    def get_source(self, fullname):
        return self.source


def _package_spec(fullname):
    return ModuleSpec(fullname, _PackageLoader(), is_package=True)


class _StoredCodeFinder:

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname == PACKAGE:
            return _package_spec(fullname) if any(s.names() for s in list(_mounted)) else None
        m = _MODULE_RE.fullmatch(fullname)
        if m is None:
            return None
        if m[2] is None:
            return _package_spec(fullname) if any(s._has(m[1]) for s in list(_mounted)) else None
        store, files = _find(m[1], int(m[2]))
        key = m[1], int(m[2])
        origin = store._origin(*key)
        return ModuleSpec(fullname, _CodeLoader(files, files[key], origin), origin=origin)


class _FallbackFinder:

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname == PACKAGE:
            return _package_spec(fullname)
        if _MODULE_RE.fullmatch(fullname):
            raise ModuleNotFoundError(
                f"No project code named {fullname.split('.')[1]!r} is open. Open its Project, or "
                f"give code=CodeStore('<project>/code') to what is opened without one",
                name=fullname)
        return None


sys.meta_path.insert(0, _StoredCodeFinder)
sys.meta_path.append(_FallbackFinder)
