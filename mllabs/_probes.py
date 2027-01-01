import ast
import base64
import builtins
import inspect
import json
import pickle
import shutil
import symtable
import textwrap
import time
import traceback
import types
import warnings
from functools import partial
from pathlib import Path

from ._code import local_imports, pin_imports, unversioned_loads
from ._common import utc_now
from ._files import FILE_NAME_RE, numbered, write_json
from ._pipeline import _validate_params
from ._serialize import as_plain, deserialize_value, serialize_value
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


def _check(name, code):
    outside = _outside_names(code)
    if outside:
        raise ValueError(
            f"Probe '{name}' uses names from outside the function: {', '.join(outside)}. "
            f"Import or define them inside it, or pass them as arguments."
        )
    loads = unversioned_loads(code)
    if loads:
        module = loads[0].strip("'")
        raise ValueError(
            f"Probe '{name}' loads project code without a version: {', '.join(loads)}. The "
            f"record would not say which one ran. Import it inside the function, as in "
            f"'from project import {module}', or give load() the version."
        )
    local = local_imports(code)
    if local:
        raise ValueError(
            f"Probe '{name}' imports local files: {', '.join(local)}. Their code would not "
            f"be stored, so define what it needs inside the function, or add the file with "
            f"project.code.set() and import it from 'project'."
        )


def _load(code, filename):
    space = {'__name__': '__probe__'}
    exec(compile(code, str(filename), 'exec'), space)
    return space[ast.parse(code).body[0].name]


def _pickle(value, path):
    with open(path, 'wb') as f:
        pickle.dump(value, f)


def _store(value, stem, folder):
    figure = value if hasattr(value, 'savefig') else getattr(value, 'figure', None)
    if isinstance(value, Path):
        kind, suffix, write = 'file', value.suffix, partial(shutil.copyfile, value)
    elif hasattr(figure, 'savefig'):
        kind, suffix, write = 'figure', '.png', partial(figure.savefig, bbox_inches='tight')
    else:
        kind, suffix, write = type(value).__name__, '.pkl', partial(_pickle, value)
    path, n = folder / f'{stem}{suffix}', 2
    while path.exists():
        path, n = folder / f'{stem}-{n}{suffix}', n + 1
    try:
        write(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {'kind': kind, 'file': path.name}


def _store_all(result, path, where):
    if result is None:
        return {}
    if not isinstance(result, dict):
        result = {'result': result}
    stored = {}
    for i, (given, value) in enumerate(result.items(), 1):
        key, n, shown = str(given), 2, None
        while key in stored:
            key, n = f'{given}-{n}', n + 1
        if key != str(given):
            warnings.warn(f"{where}: two values are named {str(given)!r}, so one is stored as {key!r}",
                          stacklevel=4)
        if isinstance(value, View):
            try:
                shown = view_settings(value)
            except Exception as e:
                warnings.warn(f"{where}: {key!r} is stored without its view: {e}", stacklevel=4)
            value = value.value
        plain, data = as_plain(value)
        if plain:
            stored[key] = {'kind': 'plain', 'value': data}
            continue
        stem = key if FILE_NAME_RE.match(key) else f'value{i}'
        (path / 'files').mkdir(exist_ok=True)
        try:
            stored[key] = _store(value, stem, path / 'files')
            if shown:
                stored[key]['view'] = shown
        except Exception as e:
            warnings.warn(f"{where}: could not store {key!r}: {type(e).__name__}: {e}", stacklevel=4)
            stored[key] = {'kind': 'not stored', 'error': f'{type(e).__name__}: {e}'}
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

    def _last_done(self, name):
        self.get(name)
        for number in reversed(self._numbers(name)):
            probe = self.get(name, number)
            if probe.status == DONE:
                return probe
        raise KeyError(f"No run of probe {name!r} succeeded")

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
        return numbered(self.path / name, holding='record.json') if FILE_NAME_RE.match(name) else []

    def _prepare(self, name, func, params):
        if not isinstance(name, str) or not FILE_NAME_RE.match(name):
            raise ValueError(
                f"Invalid probe name {name!r}: no spaces, brackets or path "
                f"separators, and no leading dot"
            )
        code = self.get(name).code if func is None else _source_of(func)
        _check(name, code)
        code = pin_imports(code, self._project.code)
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
        number = max(numbered(parent), default=0) + 1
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
        write_json(path / 'record.json', meta)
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
            write_json(path / 'record.json', meta)
        return Probe(path), error

    def __contains__(self, name):
        return bool(self._numbers(name))

    def __repr__(self):
        return f"<Probes {self.path}>"
