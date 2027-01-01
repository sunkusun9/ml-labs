import ast
import base64
import builtins
import importlib.util
import inspect
import json
import pickle
import re
import shutil
import site
import symtable
import sys
import sysconfig
import textwrap
import time
import traceback
import types
import warnings
from importlib.metadata import distribution, packages_distributions
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from ._common import utc_now
from ._issues import _FILE_NAME_RE
from ._pipeline import _validate_params
from ._serialize import deserialize_value, serialize_value
from ._view import View, view_settings

RUNNING = 'running'
DONE = 'done'
ERROR = 'error'


def _source_of(func):
    if isinstance(func, str):
        code = textwrap.dedent(func)
        try:
            body = ast.parse(code).body
        except SyntaxError as e:
            raise ValueError(f"The code of the probe is not valid Python: {e}") from e
        if len(body) != 1 or not isinstance(body[0], ast.FunctionDef) or body[0].decorator_list:
            raise ValueError("The code of a probe is one function defined with def, "
                             "with its imports inside and no decorator")
        return code
    if not isinstance(func, types.FunctionType) or func.__name__ == '<lambda>':
        raise TypeError(f"A probe is a function defined with def, got {func!r}")
    try:
        code = textwrap.dedent(inspect.getsource(func))
        body = ast.parse(code).body
    except (OSError, SyntaxError) as e:
        raise ValueError(f"Cannot read the source code of {func.__name__}: {e}") from e
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise ValueError(f"{func.__name__} has to be a plain function of its own")
    if body[0].decorator_list:
        raise ValueError(f"{func.__name__} has a decorator, which would not be stored with it")
    return code


def _outside_names(code):
    top = symtable.symtable(code, '<probe>', 'exec')
    known = set(dir(builtins)) | {s.get_name() for s in top.get_symbols() if s.is_assigned()}
    used, tables = set(), [top]
    while tables:
        table = tables.pop()
        tables.extend(table.get_children())
        for symbol in table.get_symbols():
            if table is not top and not symbol.is_global():
                continue
            if symbol.is_assigned():
                known.add(symbol.get_name())
            if symbol.is_referenced():
                used.add(symbol.get_name())
    return sorted(used - known)


def _is_local_module(name):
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


def _local_imports(code):
    names, local = set(), set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names.update(a.name.partition('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                local.add('.' * node.level + (node.module or ''))
            else:
                names.add(node.module.partition('.')[0])
    return sorted(local | {n for n in names if _is_local_module(n)})


def _check(name, code):
    outside = _outside_names(code)
    if outside:
        raise ValueError(
            f"Probe '{name}' uses names from outside the function: {', '.join(outside)}. "
            f"Import or define them inside it, or pass them as arguments."
        )
    local = _local_imports(code)
    if local:
        raise ValueError(
            f"Probe '{name}' imports local files: {', '.join(local)}. Their code would not "
            f"be stored, so define what it needs inside the function."
        )


def _load(code, filename):
    space = {'__name__': '__probe__'}
    exec(compile(code, str(filename), 'exec'), space)
    return space[ast.parse(code).body[0].name]


def _as_plain(value):
    if type(value).__module__ == 'numpy' and getattr(value, 'shape', None) == ():
        value = value.item()
    try:
        plain = json.loads(json.dumps(value))
    except (TypeError, ValueError, RecursionError):
        return False, None
    return repr(plain) == repr(value), plain


def _store(value, stem, path):
    if isinstance(value, Path):
        name = stem + value.suffix
        shutil.copyfile(value, path / name)
        return {'kind': 'file', 'file': name}
    figure = value if hasattr(value, 'savefig') else getattr(value, 'figure', None)
    if hasattr(figure, 'savefig'):
        figure.savefig(path / f'{stem}.png', bbox_inches='tight')
        return {'kind': 'figure', 'file': f'{stem}.png'}
    with open(path / f'{stem}.pkl', 'wb') as f:
        pickle.dump(value, f)
    return {'kind': type(value).__name__, 'file': f'{stem}.pkl'}


def _store_all(result, path, where):
    if result is None:
        return {}
    if not isinstance(result, dict):
        result = {'result': result}
    stored = {}
    for i, (key, value) in enumerate(result.items(), 1):
        shown = None
        if isinstance(value, View):
            try:
                shown = view_settings(value)
            except Exception as e:
                warnings.warn(f"{where}: {key!r} is stored without its view: {e}", stacklevel=4)
            value = value.value
        plain, data = _as_plain(value)
        if plain:
            stored[str(key)] = {'kind': 'plain', 'value': data}
            continue
        stem = str(key) if _FILE_NAME_RE.match(str(key)) else f'value{i}'
        (path / 'files').mkdir(exist_ok=True)
        try:
            stored[str(key)] = _store(value, stem, path / 'files')
            if shown:
                stored[str(key)]['view'] = shown
        except Exception as e:
            warnings.warn(f"{where}: could not store {key!r}: {type(e).__name__}: {e}", stacklevel=4)
            stored[str(key)] = {'kind': 'not stored', 'error': f'{type(e).__name__}: {e}'}
    return stored


class Probe:

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.parent.name
        self.number = int(self.path.name)
        self._meta = json.loads((self.path / 'record.json').read_text(encoding='utf-8'))

    @property
    def status(self):
        return self._meta['status']

    @property
    def started_at(self):
        return self._meta['started_at']

    @property
    def elapsed(self):
        return self._meta['elapsed']

    @property
    def error(self):
        return self._meta['error']

    @property
    def params(self):
        return deserialize_value(self._meta['params'])

    @property
    def code(self):
        return (self.path / 'code.py').read_text(encoding='utf-8')

    @property
    def views(self):
        return {k: dict(v['view']) for k, v in self._meta['values'].items() if 'view' in v}

    def keys(self):
        return list(self._meta['values'])

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def __contains__(self, key):
        return key in self._meta['values']

    def __getitem__(self, key):
        if key not in self:
            raise KeyError(f"{self!r} has no {key!r}. It has {self.keys()}")
        stored = self._meta['values'][key]
        if stored['kind'] == 'plain':
            return stored['value']
        if 'file' not in stored:
            raise KeyError(f"{key!r} of {self!r} could not be stored: {stored['error']}")
        path = self.path / 'files' / stored['file']
        if stored['kind'] in ('file', 'figure'):
            return path
        with open(path, 'rb') as f:
            return pickle.load(f)

    def _shown(self):
        return {k: v['value'] if v['kind'] == 'plain' else f"<{v['kind']}>"
                for k, v in self._meta['values'].items()}

    def _summary(self):
        return {'name': self.name, 'number': self.number, 'status': self.status,
                'started_at': self.started_at, 'elapsed': self.elapsed,
                'params': self.params, 'values': self._shown()}

    def _repr_markdown_(self):
        parts = [f'# {self.name}/{self.number}',
                 f'**{self.status}** {self.started_at}, params: `{self.params}`']
        if self.error:
            parts.append(f"```\n{self.error['traceback']}\n```")
        for key, shown in self._shown().items():
            if self._meta['values'][key]['kind'] == 'figure':
                data = base64.b64encode(self[key].read_bytes()).decode()
                parts.append(f'**{key}**\n\n![{key}](data:image/png;base64,{data})')
            else:
                parts.append(f'**{key}**: `{shown}`')
        parts.append(f'```python\n{self.code}\n```')
        return '\n\n'.join(parts)

    def __repr__(self):
        return f"<Probe {self.name}/{self.number} {self.status}>"


class Probes:

    def __init__(self, project):
        self.path = project.path / 'probes'
        self._project = project

    def run(self, name, func=None, /, **params):
        code = self._prepare(name, func, [params])
        record, error = self._run(name, code, params)
        if error is not None:
            raise error
        return record

    def run_many(self, name, func=None, /, params=()):
        params = [dict(p) for p in params]
        if not params:
            raise ValueError("run_many() needs a list of arguments, one dict for each run")
        code = self._prepare(name, func, params)
        return [self._run(name, code, p)[0] for p in params]

    def get(self, name, number=None):
        numbers = self._numbers(name)
        if not numbers:
            raise KeyError(f"No probe named {name!r}")
        if number is not None and number not in numbers:
            raise KeyError(f"Probe '{name}' has no record {number}")
        return Probe(self.path / name / str(numbers[-1] if number is None else number))

    def list(self, name=None):
        return [p._summary() for p in self._records(name)]

    def _records(self, name=None):
        if name is None:
            names = sorted(p.name for p in self.path.iterdir()) if self.path.is_dir() else []
        else:
            names = [name]
        return [Probe(self.path / n / str(i)) for n in names for i in self._numbers(n)]

    def names(self):
        if not self.path.is_dir():
            return []
        return sorted(p.name for p in self.path.iterdir() if self._numbers(p.name))

    def _numbers(self, name):
        path = self.path / name
        if not _FILE_NAME_RE.match(name) or not path.is_dir():
            return []
        return sorted(int(p.name) for p in path.iterdir()
                      if re.fullmatch(r'[1-9][0-9]*', p.name) and (p / 'record.json').is_file())

    def _prepare(self, name, func, params):
        if not isinstance(name, str) or not _FILE_NAME_RE.match(name):
            raise ValueError(
                f"Invalid probe name {name!r}: no spaces, brackets or path "
                f"separators, and no leading dot"
            )
        code = self.get(name).code if func is None else _source_of(func)
        _check(name, code)
        signature = inspect.signature(_load(code, f'<probe {name}>'))
        for p in params:
            _validate_params(p, f"Probe '{name}'")
            try:
                signature.bind(self._project, **p)
            except TypeError as e:
                raise TypeError(f"Probe '{name}': {e}") from None
        return code

    def _new_path(self, name):
        parent = self.path / name
        parent.mkdir(parents=True, exist_ok=True)
        number = max((int(p.name) for p in parent.iterdir() if p.name.isdecimal()), default=0) + 1
        while True:
            try:
                (parent / str(number)).mkdir()
                return parent / str(number)
            except FileExistsError:
                number += 1

    def _run(self, name, code, params):
        path = self._new_path(name)
        (path / 'code.py').write_text(code, encoding='utf-8')
        meta = {'status': RUNNING, 'started_at': utc_now(), 'elapsed': None,
                'params': serialize_value(params), 'error': None, 'values': {}}
        self._save(path, meta)
        start = time.time()
        error = None
        try:
            result = _load(code, path / 'code.py')(self._project, **params)
            meta['elapsed'] = time.time() - start
            meta['values'] = _store_all(result, path, f'{name}/{path.name}')
            meta['status'] = DONE
        except BaseException as e:
            meta['elapsed'] = time.time() - start
            meta['status'] = ERROR
            meta['error'] = {'type': type(e).__name__, 'message': str(e),
                             'traceback': traceback.format_exc()}
            if not isinstance(e, Exception):
                raise
            error = e
        finally:
            self._save(path, meta)
        return Probe(path), error

    @staticmethod
    def _save(path, meta):
        tmp = path / 'record.json.tmp'
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
        tmp.replace(path / 'record.json')

    def __contains__(self, name):
        return bool(self._numbers(name))

    def __repr__(self):
        return f"<Probes {self.path}>"
