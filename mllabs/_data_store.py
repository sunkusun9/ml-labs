import pickle
import re
import sqlite3
import weakref
from pathlib import Path

from ._common import utc_now
from ._data_wrapper import wrap

_NAME_RE = re.compile(r'^[a-z][a-z0-9_]*$')

_SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS versions (
        name        TEXT NOT NULL,
        version     INTEGER NOT NULL,
        created_at  TEXT,
        note        TEXT,
        n_rows      INTEGER,
        rows_since  INTEGER NOT NULL,
        PRIMARY KEY (name, version)
    );
    CREATE TABLE IF NOT EXISTS columns (
        name     TEXT NOT NULL,
        version  INTEGER NOT NULL,
        col      TEXT NOT NULL,
        pos      INTEGER NOT NULL,
        dtype    TEXT,
        since    INTEGER NOT NULL,
        PRIMARY KEY (name, version, col)
    );
"""


def check_data_name(name):
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"Invalid dataset name {name!r}: use lowercase letters, digits and "
            f"underscores, starting with a letter"
        )


class DataStore:

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.path / 'data.db'
        self._loaded = weakref.WeakValueDictionary()
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executescript(_SCHEMA_SQL)

    def _file(self, name, version):
        return self.path / name / f'v{version}.pkl'

    def set(self, name, data, note=None):
        check_data_name(name)
        new = wrap(data)
        latest = self.latest(name)
        if latest is None:
            version = 1
            rows_since = 1
            since = {}
        else:
            d = new.diff_from(self.get(name, latest))
            if not (d['rows_changed'] or d['added'] or d['removed'] or d['changed']):
                return latest
            version = latest + 1
            if d['rows_changed']:
                rows_since = version
                since = {}
            else:
                rows_since = self._rows_since(name, latest)
                fresh = set(map(str, d['added'] + d['changed']))
                since = {c['col']: c['since'] for c in self.columns(name, latest)
                         if c['col'] not in fresh}

        f = self._file(name, version)
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, 'wb') as fp:
            pickle.dump(data, fp)

        dtypes = new.get_dtypes()
        rows = [(name, version, str(c), pos, dtypes[c], since.get(str(c), version))
                for pos, c in enumerate(new._column_list())]
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT INTO versions (name, version, created_at, note, n_rows, rows_since) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (name, version, utc_now(), note, new.get_shape()[0], rows_since),
            )
            conn.executemany(
                "INSERT INTO columns (name, version, col, pos, dtype, since) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
        return version

    def get(self, name, version=None):
        version = self.resolve_version(name, version)
        key = (name, version)
        data = self._loaded.get(key)
        if data is not None:
            return data
        f = self._file(name, version)
        if not f.exists():
            raise KeyError(f"No version {version} of dataset {name!r}")
        with open(f, 'rb') as fp:
            data = pickle.load(fp)
        try:
            self._loaded[key] = data
        except TypeError:
            pass
        return data

    def resolve_version(self, name, version=None):
        if version is None:
            version = self.latest(name)
            if version is None:
                raise KeyError(f"No dataset named {name!r}")
        elif not self._file(name, version).exists():
            raise KeyError(f"No version {version} of dataset {name!r}")
        return version

    def latest(self, name):
        with sqlite3.connect(str(self.db_path)) as conn:
            row = conn.execute(
                "SELECT MAX(version) FROM versions WHERE name = ?", (name,)
            ).fetchone()
        return row[0]

    def _rows_since(self, name, version):
        with sqlite3.connect(str(self.db_path)) as conn:
            row = conn.execute(
                "SELECT rows_since FROM versions WHERE name = ? AND version = ?",
                (name, version),
            ).fetchone()
        if row is None:
            raise KeyError(f"No version {version} of dataset {name!r}")
        return row[0]

    def names(self):
        with sqlite3.connect(str(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT DISTINCT name FROM versions ORDER BY name"
            ).fetchall()
        return [r[0] for r in rows]

    def __contains__(self, name):
        return self.latest(name) is not None

    def versions(self, name):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT version, created_at, note, n_rows, rows_since FROM versions "
                "WHERE name = ? ORDER BY version",
                (name,),
            ).fetchall()
        return [dict(r) for r in rows]

    def columns(self, name, version=None):
        if version is None:
            version = self.latest(name)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT col, dtype, since FROM columns "
                "WHERE name = ? AND version = ? ORDER BY pos",
                (name, version),
            ).fetchall()
        if not rows:
            self._rows_since(name, version)
        return [dict(r) for r in rows]

    def since(self, name, version):
        return (self._rows_since(name, version),
                {c['col']: c['since'] for c in self.columns(name, version)})

    def diff(self, name, old, new):
        old_since = {c['col']: c['since'] for c in self.columns(name, old)}
        new_since = {c['col']: c['since'] for c in self.columns(name, new)}
        rows_changed = self._rows_since(name, old) != self._rows_since(name, new)
        added = [c for c in new_since if c not in old_since]
        removed = [c for c in old_since if c not in new_since]
        changed = [c for c in new_since
                   if c in old_since and old_since[c] != new_since[c]]
        return {'rows_changed': rows_changed, 'added': added,
                'removed': removed, 'changed': changed}

    def remove_version(self, name, version):
        latest = self.latest(name)
        if latest is None or not self._file(name, version).exists():
            raise KeyError(f"No version {version} of dataset {name!r}")
        if version == latest:
            raise ValueError(
                f"Version {version} is the latest of {name!r}; the next set() "
                f"compares against it"
            )
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("DELETE FROM versions WHERE name = ? AND version = ?", (name, version))
            conn.execute("DELETE FROM columns WHERE name = ? AND version = ?", (name, version))
        self._loaded.pop((name, version), None)
        self._file(name, version).unlink()

    def __repr__(self):
        return f"<DataStore {self.path}>"
