"""One Experimenter's own persisted state, living in its own directory.

An Experimenter owns this — it builds one from its ``path`` rather than being
handed one, so everything needed to reopen it is inside that directory and
nothing has to be resolved from a Project. The project-wide question of *which*
Experimenters exist is a different one, answered by
:class:`~mllabs._project_store.ProjectStore`.

Three kinds of state live here:

- the meta row (the bound dataset's name and pinned version, title, and
  ``pipeline_version``, which is provenance for the Pipeline copy — see below)
- the splitters, as a pickle blob rather than columns: they are arbitrary
  sklearn objects and not ref-serializable. The resolved ``split_indices`` go
  with them, so reopening gives the same folds even from an unseeded splitter
- the Pipeline, written beside the db as ``pipeline.pkl`` rather than into it,
  via :meth:`save_pipeline`
"""
import pickle as pkl
import sqlite3
from pathlib import Path

from ._common import load_pipeline, open_db, save_pipeline

_SCHEMA_SQL = """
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

_COLUMNS = ('name', 'data_name', 'data_version', 'title', 'pipeline_version', 'change_id')

#: Basename of the Experimenter's own db, without the ``.db`` suffix.
DB_NAME = '__exp'


class ExperimenterStore:
    """SQLite-backed state for the single Experimenter rooted at *path*."""

    def __init__(self, path, name=DB_NAME):
        self.path = Path(path)
        self.db_path = self.path / f'{name}.db'
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open_db(self.db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    @staticmethod
    def stored_at(path, name=DB_NAME):
        """Whether *path* holds a saved Experimenter.

        A static method because constructing the store creates the directory
        and an empty db — asking whether one exists must not bring it into
        being. Which file answers the question is this class's business, so
        callers do not spell the name out.
        """
        return (Path(path) / f'{name}.db').exists()

    def save(self, meta):
        """Insert or replace the meta row from a ``{column: value}`` dict.

        Leaves ``splitters`` alone — it is written by :meth:`save_splitters`,
        and an ``INSERT OR REPLACE`` naming only the meta columns would blank
        it out.
        """
        unknown = set(meta) - set(_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown experimenter meta column(s): {sorted(unknown)}")
        if 'name' not in meta:
            raise ValueError("experimenter meta requires 'name'")
        columns = [c for c in _COLUMNS if c in meta]
        assignments = ', '.join(f"{c} = ?" for c in columns if c != 'name')
        values = [meta[c] for c in columns if c != 'name']
        with open_db(self.db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO experimenter (name) VALUES (?)", (meta['name'],))
            if assignments:
                conn.execute(
                    f"UPDATE experimenter SET {assignments} WHERE name = ?",
                    values + [meta['name']],
                )

    def set(self, name, column, value):
        """Update a single column without touching the rest of the row."""
        if column not in _COLUMNS or column == 'name':
            raise ValueError(f"Cannot set experimenter column {column!r}")
        with open_db(self.db_path) as conn:
            conn.execute(
                f"UPDATE experimenter SET {column} = ? WHERE name = ?", (value, name)
            )

    def fetch(self, name=None):
        """The meta row as a dict (without ``splitters``), or ``None``.

        *name* is optional: there is only ever one row, so omitting it reads
        whichever Experimenter this directory holds.
        """
        query = "SELECT * FROM experimenter"
        params = ()
        if name is not None:
            query += " WHERE name = ?"
            params = (name,)
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(query, params).fetchone()
        if row is None:
            return None
        return {k: row[k] for k in _COLUMNS}

    def exists(self, name=None):
        return self.fetch(name) is not None

    def save_splitters(self, name, splitters, data_version=None):
        """Store ``{'sp', 'sp_v', 'splitter_params', 'split_indices'}`` as a blob.

        *data_version* moves in the same transaction when given: the indices
        point into that version's rows.
        """
        with open_db(self.db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO experimenter (name) VALUES (?)", (name,))
            conn.execute(
                "UPDATE experimenter SET splitters = ?, "
                "data_version = COALESCE(?, data_version) WHERE name = ?",
                (pkl.dumps(splitters), data_version, name),
            )

    def load_splitters(self, name=None):
        """The stored splitters dict, or ``None`` if there are none."""
        blob = self.splitters_blob(name)
        return None if blob is None else pkl.loads(blob)

    def splitters_blob(self, name=None):
        query = "SELECT splitters FROM experimenter"
        params = ()
        if name is not None:
            query += " WHERE name = ?"
            params = (name,)
        with open_db(self.db_path) as conn:
            row = conn.execute(query, params).fetchone()
        return None if row is None else row[0]

    def save_pipeline(self, pipeline):
        """Write the Pipeline this Experimenter adopted, beside the db."""
        save_pipeline(self.path, pipeline)

    def load_pipeline(self):
        """The Pipeline saved beside the db, or ``None`` if there is none."""
        return load_pipeline(self.path)

    def remove(self, name=None):
        query = "DELETE FROM experimenter"
        params = ()
        if name is not None:
            query += " WHERE name = ?"
            params = (name,)
        with open_db(self.db_path) as conn:
            conn.execute(query, params)

    def __repr__(self):
        return f"<ExperimenterStore {self.db_path}>"
