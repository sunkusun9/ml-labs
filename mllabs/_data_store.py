import pickle
import sqlite3
import weakref
from pathlib import Path

from ._common import check_name, open_db, utc_now
from ._data_wrapper import wrap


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
    CREATE TABLE IF NOT EXISTS dataset_descriptions (
        name  TEXT PRIMARY KEY,
        text  TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS column_descriptions (
        name  TEXT NOT NULL,
        col   TEXT NOT NULL,
        text  TEXT NOT NULL,
        PRIMARY KEY (name, col)
    );
"""


class DataStore:
    """Versioned registry of named datasets.

    Every dataset is a name; every :meth:`set` that changes it adds a version,
    numbered from 1. Experimenters, Trainers and Collectors bind to a
    ``(name, version)`` pair and keep reading that version after newer ones
    appear, so changing data never leaks into work already bound to it.
    Versions are independent of Pipeline versions.

    Each version records, per column, the version its current values date
    from (``since``), and the same for row identity (``rows_since``). That is
    enough to say what changed between any two versions — :meth:`diff`,
    and the checks in ``Experimenter.data_stale`` — without loading
    either one.

    ``Project`` owns one at ``{project}/data/`` as ``project.datasets``; it can
    also be used on its own.

    Args:
        path (str | Path): Directory for ``data.db`` and the version files
            (``{name}/v{n}.pkl``). Created if missing.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.path / 'data.db'
        self._loaded = weakref.WeakValueDictionary()
        with open_db(self.db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    def _file(self, name, version):
        return self.path / name / f'v{version}.pkl'

    def set(self, name, data, note=None):
        """Store *data* as the next version of *name*, if it changed.

        The new data is compared by value against the latest version. If
        nothing differs — rows, columns, dtypes, values — no version is added
        and the latest number is returned, so re-running a preparation step
        does not pile up versions.

        Args:
            name (str): Dataset name — lowercase letters, digits and
                underscores, starting with a letter.
            data: pandas / polars DataFrame or numpy array.
            note (str, optional): Free text kept with the version.

        Returns:
            int: The version now holding *data* — new, or the unchanged latest.

        Raises:
            ValueError: *name* is not a valid dataset name.
        """
        check_name(name, 'dataset')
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
        with open_db(self.db_path) as conn:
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
        """Load one version of a dataset.

        A loaded version is shared while anyone holds it: Experimenters bound
        to the same version get the same object, not a copy each. Treat it
        as read-only.

        Args:
            name (str): Dataset name.
            version (int, optional): Version number. ``None`` means the latest.

        Returns:
            The data as it was stored (pandas / polars / numpy).

        Raises:
            KeyError: No such dataset or version.
        """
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
        """Turn a version argument into a concrete, existing version number.

        Args:
            name (str): Dataset name.
            version (int, optional): ``None`` means the latest.

        Returns:
            int: The version number.

        Raises:
            KeyError: No such dataset or version.
        """
        if version is None:
            version = self.latest(name)
            if version is None:
                raise KeyError(f"No dataset named {name!r}")
        elif not self._file(name, version).exists():
            raise KeyError(f"No version {version} of dataset {name!r}")
        return version

    def latest(self, name):
        """The latest version number of *name*, or ``None`` if there is none."""
        with open_db(self.db_path) as conn:
            row = conn.execute(
                "SELECT MAX(version) FROM versions WHERE name = ?", (name,)
            ).fetchone()
        return row[0]

    def _rows_since(self, name, version):
        with open_db(self.db_path) as conn:
            row = conn.execute(
                "SELECT rows_since FROM versions WHERE name = ? AND version = ?",
                (name, version),
            ).fetchone()
        if row is None:
            raise KeyError(f"No version {version} of dataset {name!r}")
        return row[0]

    def names(self):
        """Every dataset name, sorted. ``name in store`` asks about one."""
        with open_db(self.db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT name FROM versions ORDER BY name"
            ).fetchall()
        return [r[0] for r in rows]

    def __contains__(self, name):
        return self.latest(name) is not None

    def versions(self, name):
        """The versions of *name*, oldest first.

        Returns:
            list[dict]: One per version — ``version``, ``created_at``,
            ``note``, ``n_rows`` and ``rows_since`` (the version its row
            identity dates from). Empty for an unknown name.
        """
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT version, created_at, note, n_rows, rows_since FROM versions "
                "WHERE name = ? ORDER BY version",
                (name,),
            ).fetchall()
        return [dict(r) for r in rows]

    def columns(self, name, version=None):
        """The columns of one version, in their original order.

        Args:
            name (str): Dataset name.
            version (int, optional): ``None`` means the latest.

        Returns:
            list[dict]: One per column — ``col`` (as a string; numpy column
            offsets become ``'0'``, ``'1'``, ...), ``dtype``, and ``since``:
            the version this column's current values date from. A changed
            or added column gets the new version; an untouched one keeps its
            old ``since``; a row change resets every column.

        Raises:
            KeyError: No such version.
        """
        if version is None:
            version = self.latest(name)
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT col, dtype, since FROM columns "
                "WHERE name = ? AND version = ? ORDER BY pos",
                (name, version),
            ).fetchall()
        if not rows:
            self._rows_since(name, version)
        return [dict(r) for r in rows]

    def describe(self, name, text=None, columns=None):
        self.resolve_version(name)
        columns = {str(col): value for col, value in (columns or {}).items()}
        for what, value in [(name, '' if text is None else text), *columns.items()]:
            if not isinstance(value, str):
                raise TypeError(f"The description of {what!r} must be text, not {value!r}")
        with open_db(self.db_path) as conn:
            known = {r[0] for r in conn.execute(
                "SELECT DISTINCT col FROM columns WHERE name = ?", (name,))}
            unknown = [col for col in columns if col not in known]
            if unknown:
                raise ValueError(f"Dataset {name!r} has no column {', '.join(map(repr, unknown))}")
            if text is not None:
                conn.execute("DELETE FROM dataset_descriptions WHERE name = ?", (name,))
                if text.strip():
                    conn.execute("INSERT INTO dataset_descriptions VALUES (?, ?)", (name, text.strip()))
            conn.executemany("DELETE FROM column_descriptions WHERE name = ? AND col = ?",
                             [(name, col) for col in columns])
            conn.executemany("INSERT INTO column_descriptions VALUES (?, ?, ?)",
                             [(name, col, value.strip()) for col, value in columns.items() if value.strip()])

    def description(self, name):
        self.resolve_version(name)
        with open_db(self.db_path) as conn:
            row = conn.execute(
                "SELECT text FROM dataset_descriptions WHERE name = ?", (name,)).fetchone()
        return row[0] if row else ''

    def column_descriptions(self, name, version=None):
        version = self.resolve_version(name, version)
        with open_db(self.db_path) as conn:
            return dict(conn.execute(
                "SELECT d.col, d.text FROM column_descriptions d "
                "JOIN columns c ON c.name = d.name AND c.col = d.col "
                "WHERE d.name = ? AND c.version = ? ORDER BY c.pos", (name, version)).fetchall())

    def since(self, name, version):
        """What ``data_stale`` compares: ``(rows_since, {col: since})`` of one version.

        Two versions agree on a column exactly when its ``since`` is the same
        in both, and on row identity when ``rows_since`` is.

        Raises:
            KeyError: No such version.
        """
        return (self._rows_since(name, version),
                {c['col']: c['since'] for c in self.columns(name, version)})

    def diff(self, name, old, new):
        """What changed between two versions, read from ``since`` alone.

        Neither version is loaded, and the versions need not be adjacent —
        ``diff(name, 2, 5)`` is exact without walking 3 and 4. A column
        changed and then changed back counts as changed.

        Args:
            name (str): Dataset name.
            old (int): The earlier version.
            new (int): The later version.

        Returns:
            dict: ``rows_changed`` (bool), and ``added`` / ``removed`` /
            ``changed`` column lists — the same shape as
            ``DataWrapper.diff_from``.

        Raises:
            KeyError: No such version.
        """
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
        """Delete one version's file and records.

        The latest version cannot be removed — the next :meth:`set` compares
        against it. This store does not know who is bound to a version;
        ``Project.remove_data_version`` checks that first. Version numbers
        are never reused.

        Raises:
            KeyError: No such version.
            ValueError: *version* is the latest.
        """
        latest = self.latest(name)
        if latest is None or not self._file(name, version).exists():
            raise KeyError(f"No version {version} of dataset {name!r}")
        if version == latest:
            raise ValueError(
                f"Version {version} is the latest of {name!r}; the next set() "
                f"compares against it"
            )
        with open_db(self.db_path) as conn:
            conn.execute("DELETE FROM versions WHERE name = ? AND version = ?", (name, version))
            conn.execute("DELETE FROM columns WHERE name = ? AND version = ?", (name, version))
        self._loaded.pop((name, version), None)
        self._file(name, version).unlink()

    def __repr__(self):
        return f"<DataStore {self.path}>"
