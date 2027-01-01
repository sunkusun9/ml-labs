"""The state of one Experimenter or Trainer, living in its own directory.

Each builds its store from its ``path`` rather than being handed one, so
everything needed to reopen it is inside that directory and nothing has to be
resolved from a Project. The project-wide question of *which* ones exist is a
different one, answered by :class:`~mllabs._project_store.ProjectStore`.

Three kinds of state live here:

- the meta row (the bound dataset's name and pinned version, and
  ``pipeline_version``, which is provenance for the Pipeline copy — see below)
- the splits, as a pickle blob rather than columns: splitters are arbitrary
  sklearn objects and not ref-serializable. The resolved ``split_indices`` go
  with them, so reopening gives the same folds even from an unseeded splitter
- the Pipeline, written beside the db as ``pipeline.pkl`` rather than into it,
  via :meth:`DirectoryStore.save_pipeline`
"""
import pickle as pkl
import sqlite3
from pathlib import Path

from ._common import load_pipeline, open_db, save_pipeline


class DirectoryStore:

    DB_NAME = None
    TABLE = None
    SPLITS = None
    COLUMNS = ('name', 'data_name', 'data_version', 'pipeline_version', 'change_id')
    SCHEMA = None

    def __init__(self, path):
        self.path = Path(path)
        self.db_path = self.path / self.DB_NAME
        self.path.mkdir(parents=True, exist_ok=True)
        with open_db(self.db_path) as conn:
            conn.executescript(self.SCHEMA)

    @classmethod
    def stored_at(cls, path):
        """Whether *path* holds a saved one.

        Asking must not bring it into being, which constructing the store
        would do.
        """
        return (Path(path) / cls.DB_NAME).exists()

    @classmethod
    def open(cls, path):
        """``(store, meta)`` of the one saved at *path*, or ``KeyError``."""
        store = cls(path) if cls.stored_at(path) else None
        meta = store.fetch() if store is not None else None
        if meta is None:
            raise KeyError(f"No {cls.TABLE} saved at {path}")
        return store, meta

    def save(self, meta, splits=None):
        """Write the given columns, and *splits* if given, in one transaction.

        The split indices point into the rows of ``data_version``, so the two
        must not be stored apart.
        """
        unknown = set(meta) - set(self.COLUMNS)
        if unknown:
            raise ValueError(f"Unknown {self.TABLE} meta column(s): {sorted(unknown)}")
        if 'name' not in meta:
            raise ValueError(f"{self.TABLE} meta requires 'name'")
        values = dict(meta)
        if splits is not None:
            values[self.SPLITS] = pkl.dumps(splits)
        with open_db(self.db_path) as conn:
            conn.execute(f"INSERT OR IGNORE INTO {self.TABLE} (name) VALUES (?)", (meta['name'],))
            conn.execute(
                f"UPDATE {self.TABLE} SET {', '.join(f'{c} = ?' for c in values)} WHERE name = ?",
                [*values.values(), meta['name']])

    def set(self, column, value):
        if column not in self.COLUMNS or column == 'name':
            raise ValueError(f"Cannot set {self.TABLE} column {column!r}")
        with open_db(self.db_path) as conn:
            conn.execute(f"UPDATE {self.TABLE} SET {column} = ?", (value,))

    def fetch(self):
        """The meta row as a dict (without the splits), or ``None``."""
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(f"SELECT {', '.join(self.COLUMNS)} FROM {self.TABLE}").fetchone()
        return None if row is None else dict(row)

    def load_splits(self):
        blob = self.splits_blob()
        return None if blob is None else pkl.loads(blob)

    def splits_blob(self):
        with open_db(self.db_path) as conn:
            row = conn.execute(f"SELECT {self.SPLITS} FROM {self.TABLE}").fetchone()
        return None if row is None else row[0]

    def save_pipeline(self, pipeline):
        """Write the adopted Pipeline beside the db."""
        save_pipeline(self.path, pipeline)

    def load_pipeline(self):
        """The Pipeline saved beside the db, or ``None`` if there is none."""
        return load_pipeline(self.path)

    def __repr__(self):
        return f"<{type(self).__name__} {self.db_path}>"


class ExperimenterStore(DirectoryStore):

    DB_NAME = '__exp.db'
    TABLE = 'experimenter'
    SPLITS = 'splitters'
    COLUMNS = (*DirectoryStore.COLUMNS, 'title')
    SCHEMA = """
        CREATE TABLE IF NOT EXISTS experimenter (
            name             TEXT PRIMARY KEY,
            data_name        TEXT,
            data_version     INTEGER,
            title            TEXT,
            pipeline_version INTEGER,
            splitters        BLOB,
            change_id        TEXT
        );
    """


class TrainerStore(DirectoryStore):
    """A Trainer may have no splitter at all (a single full-data fold), and
    has no ``title``: nothing here is compared against another Trainer."""

    DB_NAME = '__trainer.db'
    TABLE = 'trainer'
    SPLITS = 'splits'
    SCHEMA = """
        CREATE TABLE IF NOT EXISTS trainer (
            name             TEXT PRIMARY KEY,
            data_name        TEXT,
            data_version     INTEGER,
            pipeline_version INTEGER,
            splits           BLOB,
            change_id        TEXT
        );
    """
