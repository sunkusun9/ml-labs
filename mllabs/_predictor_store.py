"""SQLite persistence for a Trainer's :class:`~mllabs.Predictor` definitions.

One table, ``predictors``, keyed by name — the same identity the artifacts
use, so redefining a name overwrites its row exactly as it overwrites the
artifact directory.

Definitions only. A Predictor's per-split outcome (fit_time, error, which
fold, ...) is execution history and lives in the Trainer's predictor
``NodeStore`` alongside the artifacts it describes, recorded by
``NodeInfoTracker`` the same way Pipeline nodes are, and its status is read
from there. That split is why this store is much smaller than
:class:`~mllabs.TrialStore`, which carries both halves: a TrialStore is
project-wide and has to answer "which Experimenter ran this, and how did it
go", whereas each Trainer's history is already scoped by being its own store.

Scoped per Trainer rather than per project for the same reason: what this
answers is "what is *this* Trainer training", which is that Trainer's own
state, not a project-wide fact. Restoring it is what lets
:meth:`Trainer.load_trainer` come back with its selection intact.
"""
import json
import sqlite3
from pathlib import Path

from ._common import open_db
from ._predictor import Predictor
from ._serialize import deserialize_from_json, serialize_to_json

#: Registered, with at least one split still to train.
INIT = 'init'
#: Every split built — this is what :meth:`Trainer.to_inferencer` can ship.
TRAINED = 'trained'
#: At least one split failed. One bad fold is a bad Predictor.
ERROR = 'error'

_SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS predictors (
        name             TEXT PRIMARY KEY,
        desc             TEXT,
        processor        TEXT NOT NULL,
        method           TEXT,
        adapter          TEXT,
        params           TEXT,
        edges            TEXT,
        tag              TEXT,
        src_trial        TEXT,
        src_experimenter TEXT,
        pipeline_version INTEGER
    );
"""


class PredictorStore:
    """Registry of one Trainer's Predictor definitions.

    Args:
        path: Directory holding the store — the Trainer's predictor
            directory, shared with the ``NodeStore`` keeping the artifacts
            (different file names, so they coexist).
    """

    def __init__(self, path, name='__predictors'):
        self.db_path = Path(path) / f'{name}.db'
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open_db(self.db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    def register(self, predictor):
        """Store *predictor*'s definition under its name.

        An upsert rather than ``INSERT OR REPLACE``, which would move the row
        to the end and change the order of the registry.
        """
        with open_db(self.db_path) as conn:
            conn.execute(
                "INSERT INTO predictors "
                "(name, desc, processor, method, adapter, params, edges, tag, "
                "src_trial, src_experimenter, pipeline_version) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET "
                "desc=excluded.desc, processor=excluded.processor, "
                "method=excluded.method, adapter=excluded.adapter, "
                "params=excluded.params, edges=excluded.edges, "
                "tag=excluded.tag, src_trial=excluded.src_trial, "
                "src_experimenter=excluded.src_experimenter, "
                "pipeline_version=excluded.pipeline_version",
                (predictor.name, predictor.desc, predictor.processor,
                 predictor.method, serialize_to_json(predictor.adapter),
                 serialize_to_json(predictor.params), json.dumps(predictor.edges),
                 json.dumps(predictor.tag), predictor.src_trial,
                 predictor.src_experimenter, predictor.pipeline_version),
            )

    def register_all(self, predictors):
        """Register every Predictor in *predictors*."""
        for p in predictors:
            self.register(p)

    def remove(self, name):
        with open_db(self.db_path) as conn:
            conn.execute("DELETE FROM predictors WHERE name = ?", (name,))

    def has(self, predictor):
        """Whether *predictor*'s exact definition is the one stored under its name.

        ``pipeline_version`` counts, for the same reason it does in
        ``TrialStore.has``: it decides which Trainer state the definition may
        be trained under, so the same fields against another version are
        another definition.
        """
        stored = self.get_by_name(predictor.name)
        return (stored is not None
                and stored.get_spec() == predictor.get_spec()
                and stored.pipeline_version == predictor.pipeline_version)

    def get_by_name(self, name):
        """Stored :class:`~mllabs.Predictor` for *name*, or ``None``."""
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM predictors WHERE name = ?", (name,)
            ).fetchone()
        return self._row_to_predictor(row) if row else None

    def list_predictors(self):
        """Every stored :class:`~mllabs.Predictor`, in the order they were registered."""
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM predictors ORDER BY rowid").fetchall()
        return [self._row_to_predictor(r) for r in rows]

    @staticmethod
    def _row_to_predictor(row):
        return Predictor(
            name=row['name'],
            processor=row['processor'],
            edges=json.loads(row['edges']) if row['edges'] else {},
            method=row['method'],
            adapter=deserialize_from_json(row['adapter']),
            params=deserialize_from_json(row['params']),
            desc=row['desc'],
            tag=json.loads(row['tag']) if row['tag'] else [],
            src_trial=row['src_trial'],
            src_experimenter=row['src_experimenter'],
            pipeline_version=row['pipeline_version'],
        )

    def __repr__(self):
        return f"<PredictorStore {self.db_path}>"
