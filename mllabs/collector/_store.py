import json
import sqlite3
from pathlib import Path

from .._common import open_db
from .._serialize import serialize_to_json, deserialize_from_json
from .._pipeline import _ref_hint

_SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS collectors (
        name      TEXT PRIMARY KEY,
        collector TEXT NOT NULL,
        connector TEXT,
        params    TEXT,
        path      TEXT,
        data_version INTEGER
    );
"""


def _validate_collector(collector, where):
    """collector must be a ``"module.ClassName"`` string, never a class/instance.

    Same rule as ``_pipeline._validate_processor`` and the same reason:
    nothing downstream resolves a live class back to a string, so one stored
    here would silently fail ``Connector.match``, which compares the stored
    value as a string.
    """
    if isinstance(collector, str):
        return
    hint = _ref_hint(collector)
    suffix = f" Use {hint!r} instead." if hint else ""
    raise TypeError(
        f"{where}: collector must be a \"module.ClassName\" string, got "
        f"{type(collector).__name__}.{suffix}"
    )


def _validate_connector(connector, where):
    """connector must be a string ref or a ``{'__ref__': ..., '__params__': ...}`` spec.

    Same rule as ``_pipeline._validate_adapter`` — a live ``Connector``
    instance is rejected so the definition stays plain data.
    """
    if connector is None or isinstance(connector, str):
        return
    if isinstance(connector, dict) and '__ref__' in connector:
        return
    hint = _ref_hint(connector)
    suffix = f" Use {hint!r} or {{'__ref__': {hint!r}, '__params__': {{...}}}}." if hint else ""
    raise TypeError(
        f"{where}: connector must be a \"module.ClassName\" string or a "
        f"{{'__ref__': ...}} spec, got {type(connector).__name__}.{suffix}"
    )


class CollectorEntity:
    __slots__ = ('name', 'collector', 'connector', 'path', 'data_version')

    def __init__(self, name, collector, connector=None, path=None, data_version=None):
        self.name = name
        self.collector = collector
        self.connector = connector
        self.path = path
        self.data_version = data_version

    @classmethod
    def of(cls, name, collector, connector, path, data_version=None):
        """*collector*/*connector* are already validated spec values by the
        time this is called (see ``Collectors.set_collector``) — this just
        assembles them, no conversion left to do."""
        return cls(
            name=name,
            collector=collector,
            connector=connector,
            path=str(path) if path is not None else None,
            data_version=data_version,
        )

    def location(self, root):
        return Path(self.path) if self.path is not None else Path(root) / self.name

    def __eq__(self, other):
        return (isinstance(other, CollectorEntity)
                and all(getattr(self, s) == getattr(other, s) for s in self.__slots__))

    def __repr__(self):
        return (f"<CollectorEntity {self.name!r} collector={self.collector!r} "
                f"connector={self.connector!r} path={self.path!r} "
                f"data_version={self.data_version!r}>")


class CollectorStore:
    """Persistence for Collector definitions — storage only.

    Reads and writes ``CollectorEntity``/params, nothing more. Turning those
    back into a live Collector instance is ``Collectors``' job (see
    ``_registry.py``'s ``_build``) — this class never imports or instantiates
    anything itself.

    ``params`` is a ``TEXT`` column (``serialize_to_json``/``deserialize_from_json``),
    same shape as ``connector`` and the same mechanism ``PipelineBuilder``
    uses for node/group params. A dataset a Collector reads is named in its
    params (plain string) and pinned by ``data_version`` here.
    """

    def __init__(self, path, name='collectors'):
        self.path = Path(path)
        self.db_path = self.path / f'{name}.db'
        self.path.mkdir(parents=True, exist_ok=True)
        with open_db(self.db_path) as conn:
            conn.executescript(_SCHEMA_SQL)

    def register(self, entity, params=None):
        with open_db(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO collectors "
                "(name, collector, connector, params, path, data_version) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (entity.name, entity.collector, json.dumps(entity.connector),
                 serialize_to_json(params or {}), entity.path, entity.data_version),
            )

    def remove(self, name):
        with open_db(self.db_path) as conn:
            conn.execute("DELETE FROM collectors WHERE name = ?", (name,))

    def get_params(self, name):
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT params FROM collectors WHERE name = ?", (name,)
            ).fetchone()
        if row is None or row['params'] is None:
            return None
        return deserialize_from_json(row['params'])

    def get_entity(self, name):
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM collectors WHERE name = ?", (name,)
            ).fetchone()
        return self._row_to_entity(row) if row else None

    def list_entities(self):
        with open_db(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM collectors ORDER BY rowid").fetchall()
        return [self._row_to_entity(r) for r in rows]

    def names(self):
        with open_db(self.db_path) as conn:
            return [r[0] for r in conn.execute(
                "SELECT name FROM collectors ORDER BY rowid").fetchall()]

    @staticmethod
    def _row_to_entity(row):
        return CollectorEntity(
            name=row['name'],
            collector=row['collector'],
            connector=json.loads(row['connector']) if row['connector'] else None,
            path=row['path'],
            data_version=row['data_version'],
        )

    def __repr__(self):
        return f"<CollectorStore {self.db_path}>"
