import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import utc_now
from ._content import _line
from ._issues import _FILE_NAME_RE
from ._lock import OperationLock
from ._probes import _as_plain
from ._refs import ProjectRefs, format_ref, parse_ref

TABLE = 'table'
ARRAY = 'array'
FIGURE = 'figure'
DATA = 'data'
FILE = 'file'
LOCK_WAIT = 10


def _is_polars(value):
    return type(value).__module__.partition('.')[0] == 'polars' and hasattr(value, 'write_parquet')


def _writer(name, value):
    if isinstance(value, (str, Path)):
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f"No file to publish at {source}")
        suffix = '' if Path(name).suffix == source.suffix else source.suffix
        return FILE, suffix, lambda path: shutil.copyfile(source, path)
    if isinstance(value, pd.Series):
        value = value.to_frame()
    if isinstance(value, pd.DataFrame):
        return TABLE, '.parquet', value.to_parquet
    if _is_polars(value):
        return TABLE, '.parquet', value.write_parquet
    if isinstance(value, np.ndarray) and value.ndim:
        if value.dtype.hasobject:
            raise TypeError(f"{name!r} is an array of Python objects, which only Python can read. "
                            f"Make it a DataFrame.")
        return ARRAY, '.npy', lambda path: np.save(path, value, allow_pickle=False)
    figure = value if hasattr(value, 'savefig') else getattr(value, 'figure', None)
    if hasattr(figure, 'savefig'):
        return FIGURE, '.png', lambda path: figure.savefig(path, bbox_inches='tight')
    plain, data = _as_plain(value)
    if plain and data is not None:
        return DATA, '.json', lambda path: path.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    raise TypeError(f"Cannot publish {name!r}, a {type(value).__name__}: give a file path, a DataFrame, "
                    f"an array, a figure or plain data. Save anything else to a file first.")


def _items(items):
    if isinstance(items, (str, Path)):
        items = [items]
    if not isinstance(items, dict):
        items = list(items)
        if not all(isinstance(i, (str, Path)) for i in items):
            raise TypeError("Publish a list of file paths, or a dict of names and values")
        names = [Path(i).name for i in items]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"Two files are named {', '.join(twice)}")
        items = dict(zip(names, items))
    if not items:
        raise ValueError("There is nothing to publish")
    found, files = [], set()
    for name, value in items.items():
        if not isinstance(name, str) or not name.strip() or '\n' in name or '/' in name or '\\' in name:
            raise ValueError(f"Invalid name {name!r}: one line of text, without path separators")
        kind, suffix, write = _writer(name, value)
        stem = name if kind == FILE or _FILE_NAME_RE.match(name) else re.sub(r'[\s()<>\[\]{}]+', '_', name)
        file = stem + ('' if stem.endswith(suffix) else suffix)
        if file.startswith('.') or file.lower() in files:
            raise ValueError(f"{name!r} cannot be stored as {file!r}: "
                             + ("it starts with a dot" if file.startswith('.') else "another one has that name"))
        files.add(file.lower())
        found.append(({'name': name, 'kind': kind, 'file': file}, value, write))
    return found


class Artifact:

    def __init__(self, path, content):
        self.path = Path(path)
        self.id = int(self.path.parent.name)
        self.version = int(self.path.name[1:])
        self._content = content
        self._meta = json.loads((self.path / 'record.json').read_text(encoding='utf-8'))

    @property
    def title(self):
        return json.loads((self.path.parent / 'artifact.json').read_text(encoding='utf-8'))['title']

    @property
    def ref(self):
        return f'@artifact:{self.id}/v{self.version}'

    @property
    def note(self):
        return self._meta['note']

    @property
    def created(self):
        return self._meta['created']

    @property
    def sources(self):
        return list(self._meta['sources'])

    @property
    def outdated(self):
        return [ref for ref, kept in self._meta['content'].items()
                if kept != _sections(self._content, parse_ref(ref)[1])]

    def file(self, name):
        return self.path / 'files' / self._item(name)['file']

    def keys(self):
        return [i['name'] for i in self._meta['items']]

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def __contains__(self, name):
        return name in self.keys()

    def _item(self, name):
        for item in self._meta['items']:
            if item['name'] == name:
                return item
        raise KeyError(f"{self.ref} has no {name!r}. It has {self.keys()}")

    def __getitem__(self, name):
        item, path = self._item(name), self.file(name)
        if item['kind'] == TABLE:
            if item['library'] == 'polars':
                import polars as pl
                return pl.read_parquet(path)
            return pd.read_parquet(path)
        if item['kind'] == ARRAY:
            return np.load(path, allow_pickle=False)
        if item['kind'] == DATA:
            return json.loads(path.read_text(encoding='utf-8'))
        return path

    def _summary(self):
        return {'id': self.id, 'version': self.version, 'title': self.title, 'created': self.created,
                'note': self.note, 'items': [dict(i) for i in self._meta['items']],
                'sources': self.sources, 'outdated': self.outdated}

    def _repr_markdown_(self):
        rows = '\n'.join(f"- **{i['name']}** {i['kind']}, {i['size']:,} bytes" for i in self._meta['items'])
        return '\n\n'.join(p for p in (f'# {self.title}', f'`{self.ref}` {self.created}', self.note, rows,
                                       'From ' + ', '.join(self.sources) if self.sources else '') if p)

    def __repr__(self):
        return f"<Artifact {self.id}/v{self.version} {self.title!r} {self.keys()}>"


def _sections(content, name):
    try:
        return [[r['name'], r['title'], content.read(r['name']).source] for r in content.toc(name)]
    except (KeyError, ValueError):
        return None


class Artifacts:

    def __init__(self, project):
        self.path = project.path / 'artifacts'
        self._content = project.content
        self._refs = ProjectRefs(project)
        self._lock = OperationLock(self.path)

    def publish(self, items, title=None, to=None, note='', sources=()):
        if title is not None:
            title = _line(title, "The title of an artifact")
        elif to is None:
            raise ValueError("A new artifact needs a title. To make a new version of one, name it with to=")
        if to is not None:
            self._require(to)
        if not isinstance(note, str):
            raise ValueError("The note of an artifact has to be a string")
        sources = [sources] if isinstance(sources, str) else list(sources)
        sources = list(dict.fromkeys(format_ref(*self._refs.pin(*parse_ref(s))) for s in sources))
        kept = {s: _sections(self._content, parse_ref(s)[1]) for s in sources if s.startswith('@section:')}
        items = _items(items)

        self.path.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='.new-', dir=self.path))
        try:
            folder.chmod(0o755)
            (folder / 'files').mkdir()
            written = [self._store(folder / 'files', *i) for i in items]
            self._save(folder / 'record.json', {'created': utc_now(), 'note': note.strip(), 'items': written,
                                                'sources': sources, 'content': kept})
            with self._lock.hold('write', 'project.artifacts', wait=LOCK_WAIT):
                id = to if to is not None else max(self._numbers(self.path, ''), default=0) + 1
                owner = self.path / str(id)
                owner.mkdir(exist_ok=True)
                path = owner / f"v{max(self._numbers(owner, 'v'), default=0) + 1}"
                folder.rename(path)
                if title is not None:
                    self._save(owner / 'artifact.json', {'title': title})
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return Artifact(path, self._content)

    @staticmethod
    def _store(folder, item, value, write):
        path = folder / item['file']
        try:
            write(path)
        except Exception as e:
            if isinstance(e, ImportError):
                raise ImportError(f"Storing {item['name']!r} as Parquet needs pyarrow: "
                                  f"pip install 'ml-labs[parquet]'") from e
            raise ValueError(f"Cannot store {item['name']!r}: {type(e).__name__}: {e}") from e
        if item['kind'] == TABLE:
            shape = (value.to_frame() if isinstance(value, pd.Series) else value).shape
            item = {**item, 'library': 'polars' if _is_polars(value) else 'pandas', 'shape': list(shape)}
        elif item['kind'] == ARRAY:
            item = {**item, 'shape': list(value.shape)}
        return {**item, 'size': path.stat().st_size}

    def get(self, id, version=None):
        versions = self._require(id)
        if version is not None and version not in versions:
            raise KeyError(f"Artifact {id} has no version {version}")
        return Artifact(self.path / str(id) / f'v{versions[-1] if version is None else version}', self._content)

    def versions(self, id):
        return self._require(id)

    def list(self):
        return [self.get(i)._summary() for i in self._ids()]

    def _require(self, id):
        if id not in self._ids():
            raise KeyError(f"No artifact {id}")
        return self._numbers(self.path / str(id), 'v')

    @staticmethod
    def _numbers(path, prefix):
        if not path.is_dir():
            return []
        return sorted(int(p.name[len(prefix):]) for p in path.iterdir()
                      if re.fullmatch(prefix + r'[1-9][0-9]*', p.name) and p.is_dir())

    def _ids(self):
        return [i for i in self._numbers(self.path, '') if (self.path / str(i) / 'artifact.json').is_file()]

    @staticmethod
    def _save(path, value):
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf-8')
        tmp.replace(path)

    def __contains__(self, id):
        return id in self._ids()

    def __len__(self):
        return len(self._ids())

    def __iter__(self):
        return (self.get(i) for i in self._ids())

    def __repr__(self):
        return f"<Artifacts {self.path}>"
