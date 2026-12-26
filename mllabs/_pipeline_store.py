"""SQLite persistence for Pipeline groups, nodes, and datasource.

All table/schema knowledge lives here. The database is the graph: a
:class:`DefinitionSession` answers questions about it with queries and hands
out plain dicts, one row at a time unless everything is asked for.
"""
import json
import pickle as pkl
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ._serialize import deserialize_from_json, serialize_to_json

_SCHEMA_SQL = """
    CREATE TABLE meta (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    CREATE TABLE grps (
        name TEXT PRIMARY KEY,
        processor TEXT,
        edges TEXT,
        method TEXT,
        parent TEXT,
        adapter TEXT,
        params TEXT,
        desc TEXT
    );
    CREATE INDEX grps_parent ON grps(parent);
    CREATE TABLE nodes (
        name TEXT PRIMARY KEY,
        grp TEXT NOT NULL,
        processor TEXT,
        edges TEXT,
        method TEXT,
        adapter TEXT,
        params TEXT,
        desc TEXT
    );
    CREATE INDEX nodes_grp ON nodes(grp);
    CREATE TABLE refs (
        node TEXT NOT NULL,
        src TEXT,
        UNIQUE (node, src)
    );
    CREATE INDEX refs_src ON refs(src);
    CREATE TABLE datasource (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        schema TEXT NOT NULL,
        targets TEXT NOT NULL
    );
    CREATE TABLE versions (
        version INTEGER PRIMARY KEY
    );
    INSERT INTO datasource (id, schema, targets) VALUES (1, '{}', '[]');
    INSERT INTO grps (name, edges, params) VALUES ('__datasource__', '{}', '{}');
"""

_GRP_COLUMNS = ('name', 'processor', 'edges', 'method', 'parent', 'adapter', 'params', 'desc')
_NODE_COLUMNS = ('name', 'grp', 'processor', 'edges', 'method', 'adapter', 'params', 'desc')
_JSON_COLUMNS = {'processor', 'edges', 'adapter', 'params'}

#: A version in ``versions``. Every row is one: being stored is what publishing
#: *is*, so the table needs no column to say so.
PUBLISHED = 'published'
#: A built snapshot that was never registered — :meth:`PipelineBuilder.draft`.
#: Unnumbered, and refused by ``set_pipeline`` on both Experimenter and Trainer.
#: Exists at runtime only: reaching the store is what would make it published.
DRAFT = 'draft'


def _encode(obj, columns):
    values = [getattr(obj, c) for c in columns]
    return [serialize_to_json(v) if c in _JSON_COLUMNS and v is not None else v
            for c, v in zip(columns, values)]


def _decode(row):
    if row is None:
        return None
    ret = {c: deserialize_from_json(row[c]) if c in _JSON_COLUMNS else row[c]
           for c in row.keys()}
    ret['edges'] = ret['edges'] or {}
    ret['params'] = ret['params'] or {}
    return ret


class DefinitionSession:
    """Queries over the definitions, inside one transaction.

    ``None`` stands for the DataSource wherever a node name is taken.
    """

    def __init__(self, conn):
        self.conn = conn

    def _names(self, sql, *args):
        return [r[0] for r in self.conn.execute(sql, args)]

    def _save(self, table, columns, obj):
        self.conn.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' * len(columns))}) "
            f"ON CONFLICT(name) DO UPDATE SET "
            f"{', '.join(f'{c} = excluded.{c}' for c in columns[1:])}",
            _encode(obj, columns),
        )

    def pipeline_id(self):
        return self._names("SELECT value FROM meta WHERE key = 'pipeline_id'")[0]

    def datasource(self):
        row = self.conn.execute("SELECT schema, targets FROM datasource").fetchone()
        return {'schema': json.loads(row['schema']), 'targets': json.loads(row['targets'])}

    def save_datasource(self, schema, targets):
        self.conn.execute("UPDATE datasource SET schema = ?, targets = ?",
                          (json.dumps(schema), json.dumps(targets)))

    # -- groups --------------------------------------------------------

    def grp(self, name):
        return _decode(self.conn.execute("SELECT * FROM grps WHERE name = ?", (name,)).fetchone())

    def grps(self):
        return [_decode(r) for r in self.conn.execute("SELECT * FROM grps ORDER BY rowid")]

    def grp_names(self):
        return self._names("SELECT name FROM grps ORDER BY rowid")

    def grp_chain(self, name):
        """*name* and its ancestors, nearest first."""
        return [_decode(r) for r in self.conn.execute("""
            WITH RECURSIVE up(name, depth) AS (
                SELECT ?, 0
                UNION ALL
                SELECT grps.parent, depth + 1 FROM grps JOIN up USING (name)
                WHERE grps.parent IS NOT NULL
            )
            SELECT grps.* FROM grps JOIN up USING (name) ORDER BY depth
        """, (name,))]

    def children(self, name):
        return self._names("SELECT name FROM grps WHERE parent = ? ORDER BY rowid", name)

    def members(self, name):
        return self._names("SELECT name FROM nodes WHERE grp = ? ORDER BY rowid", name)

    def members_below(self, name):
        """Nodes in *name* or any group under it."""
        return self._names("""
            WITH RECURSIVE below(name) AS (
                SELECT ? UNION SELECT grps.name FROM grps JOIN below ON grps.parent = below.name
            )
            SELECT nodes.name FROM nodes JOIN below ON nodes.grp = below.name ORDER BY nodes.rowid
        """, name)

    def save_grp(self, grp):
        self._save('grps', _GRP_COLUMNS, grp)

    def rename_grp(self, name_from, name_to):
        self.conn.execute("UPDATE grps SET name = ? WHERE name = ?", (name_to, name_from))
        self.conn.execute("UPDATE grps SET parent = ? WHERE parent = ?", (name_to, name_from))
        self.conn.execute("UPDATE nodes SET grp = ? WHERE grp = ?", (name_to, name_from))

    def remove_grp(self, name):
        self.conn.execute("DELETE FROM grps WHERE name = ?", (name,))

    # -- nodes ---------------------------------------------------------

    def node(self, name):
        return _decode(self.conn.execute("SELECT * FROM nodes WHERE name = ?", (name,)).fetchone())

    def nodes(self):
        return [_decode(r) for r in self.conn.execute("SELECT * FROM nodes ORDER BY rowid")]

    def node_names(self):
        return self._names("SELECT name FROM nodes ORDER BY rowid")

    def save_node(self, node):
        self._save('nodes', _NODE_COLUMNS, node)

    def remove_node(self, name):
        self.conn.execute("DELETE FROM nodes WHERE name = ?", (name,))
        self.conn.execute("DELETE FROM refs WHERE node = ?", (name,))

    # -- who reads whom ------------------------------------------------

    def refs(self):
        return [tuple(r) for r in self.conn.execute(
            "SELECT refs.src, refs.node FROM refs JOIN nodes ON nodes.name = refs.node "
            "ORDER BY nodes.rowid")]

    def save_refs(self, name, sources):
        self.conn.execute("DELETE FROM refs WHERE node = ?", (name,))
        self.conn.executemany("INSERT INTO refs (node, src) VALUES (?, ?)",
                              [(name, src) for src in sources])

    def sources(self, name):
        return self._names("SELECT src FROM refs WHERE node = ?", name)

    def readers(self, name):
        return self._names(
            "SELECT nodes.name FROM refs JOIN nodes ON nodes.name = refs.node "
            "WHERE refs.src IS ? ORDER BY nodes.rowid", name)

    def descendants(self, name):
        """Every node downstream of *name*; includes *name* itself only in a cycle."""
        return self._names("""
            WITH RECURSIVE below(name) AS (
                SELECT node FROM refs WHERE src IS ?
                UNION SELECT refs.node FROM refs JOIN below ON refs.src = below.name
            )
            SELECT name FROM below
        """, name)

    def with_ancestors(self, names):
        return self._names("""
            WITH RECURSIVE up(name) AS (
                SELECT value FROM json_each(?)
                UNION SELECT refs.src FROM refs JOIN up ON refs.node = up.name
                WHERE refs.src IS NOT NULL
            )
            SELECT nodes.name FROM nodes JOIN up USING (name) ORDER BY nodes.rowid
        """, json.dumps(list(names)))


class PipelineStore:
    """A Pipeline's definitions in ``{name}.db``, or in memory without a path."""

    def __init__(self, path=None, name='pipeline'):
        self.db_path = None if path is None else Path(path) / f'{name}.db'
        self._memory = self._connect(':memory:') if path is None else None
        self._session = None

    @staticmethod
    def _connect(target):
        conn = sqlite3.connect(target, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def exists(self):
        return self.db_path is not None and self.db_path.exists()

    def initialize(self, pipeline_id):
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._memory or self._connect(str(self.db_path))
        try:
            conn.executescript(f"BEGIN; {_SCHEMA_SQL} COMMIT;")
            conn.execute("INSERT INTO meta (key, value) VALUES ('pipeline_id', ?)", (pipeline_id,))
        finally:
            if conn is not self._memory:
                conn.close()

    @contextmanager
    def session(self, write=False):
        """One transaction. A nested call joins the one already open, so a check
        and the write it guards see the same definitions."""
        if self._session is not None:
            yield self._session
            return
        conn = self._memory or self._connect(str(self.db_path))
        try:
            conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            self._session = DefinitionSession(conn)
            yield self._session
            conn.execute('COMMIT')
        finally:
            self._session = None
            if conn.in_transaction:
                conn.execute('ROLLBACK')
            if conn is not self._memory:
                conn.close()

    def copy_to(self, other, node_names=None):
        """Copy the definitions into *other*, or only *node_names* with their
        ancestors and groups. Versions stay behind."""
        with self.session() as src, other.session(write=True) as dst:
            nodes = src.node_names() if node_names is None else src.with_ancestors(node_names)
            if node_names is None:
                grps = src.grp_names()
            else:
                grps = {g['name'] for n in nodes for g in src.grp_chain(src.node(n)['grp'])}
            for table, column, names in (
                ('datasource', None, None), ('grps', 'name', grps),
                ('nodes', 'name', nodes), ('refs', 'node', nodes),
            ):
                where, args = '', ()
                if column is not None:
                    where = f"WHERE {column} IN (SELECT value FROM json_each(?))"
                    args = (json.dumps(list(names)),)
                rows = [tuple(r) for r in src.conn.execute(
                    f"SELECT * FROM {table} {where} ORDER BY rowid", args)]
                if rows:
                    dst.conn.executemany(
                        f"INSERT OR REPLACE INTO {table} VALUES ({', '.join('?' * len(rows[0]))})",
                        rows)

    # ------------------------------------------------------------------
    # built Pipeline versions
    # ------------------------------------------------------------------

    def publish(self, pipeline, version=None):
        """Freeze *pipeline* as the next version; return the version number.

        Two artifacts, because they answer different needs. ``v{n}.pkl`` is the
        built Pipeline, which is what an Experimenter or Trainer adopts.
        ``v{n}_builder.db`` is a copy of the definitions it was built from, kept
        because ``build()`` resolves group inheritance away — a built snapshot
        has no groups left to edit, so it could never come back as a working
        definition.

        Nothing is demoted. Every stored version stays :data:`PUBLISHED` and
        stays adoptable; the newest is merely the one an omitted version number
        resolves to. That is also what keeps the pickled ``status`` honest — it
        is written here, once, and no later call can make it wrong.

        Args:
            pipeline (Pipeline): The built Pipeline to freeze.
            version (int, optional): Number to publish under. Defaults to the
                next one. ``Project`` passes 0 to seed the empty baseline, so
                that "there is always a published version" holds from the
                moment a project exists.
        """
        with self.session(write=True) as db:
            if version is None:
                version = db._names("SELECT COALESCE(MAX(version), 0) + 1 FROM versions")[0]
            files = self._version_files(version)
            pipeline.version = version
            pipeline.status = PUBLISHED
            with open(files['path'], 'wb') as f:
                pkl.dump(pipeline, f)
            Path(files['builder_path']).unlink(missing_ok=True)
            definitions = PipelineStore(self.db_path.parent, f'v{version}_builder')
            definitions.initialize(db.pipeline_id())
            self.copy_to(definitions)
            db.conn.execute("INSERT INTO versions (version) VALUES (?)", (version,))
        return version

    def _version_files(self, version):
        return {'version': version,
                'path': str(self.db_path.parent / f'v{version}.pkl'),
                'builder_path': str(self.db_path.parent / f'v{version}_builder.db')}

    def load_version(self, version=None):
        """A stored Pipeline by number, or the latest one if *version* is omitted."""
        row = self._version_row(version)
        with open(row['path'], 'rb') as f:
            return pkl.load(f)

    def get_status(self, version):
        """:data:`PUBLISHED` if *version* is stored, ``None`` if there is no such version.

        Two answers rather than three: a stored version is published, and a
        draft was never stored, so there is nothing else a row could report.
        """
        if not self.exists():
            return None
        with self.session() as db:
            found = db._names("SELECT version FROM versions WHERE version = ?", version)
        return PUBLISHED if found else None

    def remove_version(self, version):
        """Delete a stored version and both its files. Not the latest one.

        The latest is what an omitted version number resolves to, so deleting
        it would silently move that pointer: the next ``set_experimenter`` would
        adopt a different definition than the one before it did, with nothing
        in the call to say so. Any older version goes freely — every
        Experimenter and Trainer keeps its own Pipeline copy, so what is lost is
        what a provenance pointer refers to, not anything that ran.

        Raises:
            KeyError: If there is no such version.
            ValueError: If it is the latest one.
        """
        if not self.exists():
            raise KeyError(f"No pipeline db at {self.db_path}")
        with self.session(write=True) as db:
            row = self._version_row(version)
            if row['version'] == self._version_row()['version']:
                raise ValueError(
                    f"Pipeline version {version} is the latest one, which is what "
                    f"an omitted version resolves to. Publish a newer definition "
                    f"first, or remove an older version."
                )
            for key in ('path', 'builder_path'):
                Path(row[key]).unlink(missing_ok=True)
            db.conn.execute("DELETE FROM versions WHERE version = ?", (version,))

    def list_versions(self):
        if not self.exists():
            return []
        with self.session() as db:
            versions = db._names("SELECT version FROM versions ORDER BY version")
        return [self._version_files(v) for v in versions]

    def _version_row(self, version=None):
        if not self.exists():
            raise KeyError(f"No pipeline db at {self.db_path}")
        with self.session() as db:
            if version is None:
                found = db._names("SELECT version FROM versions ORDER BY version DESC LIMIT 1")
            else:
                found = db._names("SELECT version FROM versions WHERE version = ?", version)
        if not found:
            raise KeyError(
                f"No pipeline version in {self.db_path}" if version is None
                else f"No pipeline version {version!r} in {self.db_path}"
            )
        return self._version_files(found[0])
