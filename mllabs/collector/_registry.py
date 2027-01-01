import functools
import shutil
from contextlib import nullcontext
from pathlib import Path

from ._collect_hist import CollectHist
from ._store import CollectorEntity, CollectorStore, _validate_collector, _validate_connector
from .._code import pin_params, pin_spec
from .._common import as_names, check_name
from .._lock import operation
from .._serialize import resolve_processor, resolve_instance, resolve_ref_values
from .._pipeline import _validate_params


class Collectors:
    """Registry that owns Collector instances and their storage.

    One registry belongs to one Experimenter — it builds its own over
    ``{exp path}/collectors`` and hands it out as ``Experimenter.collectors``.
    Everything a Collector writes is keyed by node name and nothing more
    (``MetricCollector``'s PK is ``(node, idx, inner_idx, split)``; the
    file-based ones use ``{path}/{node}...``), so the path is what keeps two
    Experimenters apart. Sharing one registry between them would have them overwrite
    each other's results for every Trial whose name they have in common —
    silently, and precisely when the results were worth comparing.

    Registration persists immediately when the registry has a path: a
    :class:`CollectorEntity` row with its constructor params goes into
    ``{path}/collectors.db``. Constructing a registry over that path rebuilds
    every Collector registered before from that row — the instance itself is
    never stored.

    ``hist`` is the :class:`~mllabs.CollectHist` over the same path — one row
    per (collector, node, fold) describing what that collect call did. It has
    no ``experimenter`` column because the registry holding it already belongs
    to one.

    A Collector class that reads a dataset names the param holding it in
    ``data_param``. That param stores the dataset name as plain text, the
    version is pinned in the entity's ``data_version``, and ``_build`` swaps
    the name for a zero-argument loader over :attr:`datastore` — the data is
    read when the Collector first needs it, not when the registry is built.

    Args:
        path (str | Path, optional): Base directory. A Collector registered
            without an explicit ``path`` gets ``{path}/{name}``. Without a path
            the registry is memory-only — nothing is persisted, history included.
        datastore (DataStore, optional): Where a ``data_param`` dataset is
            read from. Needed only by Collectors that declare one.
        operation (callable, optional): The owning Experimenter's lock, taken
            by every method that changes the registry.
        code (CodeStore, optional): Where code of the project that a
            definition names is pinned to a version.
    """

    def __init__(self, path=None, datastore=None, operation=None, code=None):
        self.path = Path(path) if path is not None else None
        self.code = code
        self._store = CollectorStore(self.path) if self.path is not None else None
        self._operation = operation or (lambda name, logger=None: nullcontext())
        self.datastore = datastore
        self.collectors = {} if self._store is None else {
            e.name: self._build(e, self._store.get_params(e.name))
            for e in self._store.list_entities()
        }
        self.hist = CollectHist(self.path) if self.path is not None else None

    @staticmethod
    def stored_data_bindings(path):
        """``{collector name: (dataset, version)}`` for the registry at *path*,
        read from its definition rows — nothing is built and no data loaded."""
        path = Path(path)
        if not (path / 'collectors.db').exists():
            return {}
        store = CollectorStore(path)
        out = {}
        for e in store.list_entities():
            if e.data_version is None:
                continue
            data_param = resolve_processor(e.collector).data_param
            out[e.name] = (store.get_params(e.name)[data_param], e.data_version)
        return out

    def _pin_data(self, collector, params, data_version):
        data_param = resolve_processor(collector).data_param
        if data_param is None or data_param not in (params or {}):
            if data_version is not None:
                raise ValueError(f"{collector} reads no dataset; data_version must be None")
            return None
        if self.datastore is None:
            raise ValueError(
                f"{collector} reads dataset {params[data_param]!r}, "
                f"but this registry has no DataStore"
            )
        return self.datastore.resolve_version(params[data_param], data_version)

    def _build(self, entity, params):
        cls = resolve_processor(entity.collector)
        kwargs = resolve_ref_values(dict(params or {}))
        if entity.data_version is not None:
            if self.datastore is None:
                raise ValueError(
                    f"Collector {entity.name!r} reads dataset "
                    f"{kwargs[cls.data_param]!r}, but this registry has no DataStore"
                )
            kwargs[cls.data_param] = functools.partial(
                self.datastore.get, kwargs[cls.data_param], entity.data_version)
        obj = cls(entity.name, resolve_instance(entity.connector), **kwargs)
        obj.path = entity.location(self.path)
        return obj

    # ------------------------------------------------------------------
    # registration
    # ------------------------------------------------------------------

    @operation
    def set_collector(self, name, collector, connector, path=None, params=None,
                      data_version=None, exist='skip'):
        """Build and register a Collector from its parts.

        Args:
            name (str): Collector name — what an Experiment refers to it by.
            collector (str): ``"module.ClassName"`` reference — never a class
                or instance, same rule ``PipelineBuilder`` enforces for a
                node's processor.
            connector: ``None`` / ``"module.ClassName"`` string / ``{"__ref__":
                ..., "__params__": {...}}`` spec — never a live
                :class:`~mllabs.Connector` instance, same rule for a node's
                adapter.
            path (str | Path, optional): Storage directory. Defaults to
                ``{registry path}/{name}``, which moves with the registry; one
                given here is stored as an absolute path. Required if the
                registry has no path.
            params (dict): Remaining constructor parameters (everything after
                ``name``/``connector``). ``{"__callable__": "mod.fn"}`` resolves
                to the referenced object (not called); ``{"__ref__": "mod.Cls",
                "__params__": {...}}`` is instantiated. The class's
                ``data_param``, if any, holds a dataset name. Live objects are
                rejected — same rule ``PipelineBuilder.set_grp``/``set_node``
                enforce for a node's params, checked the same way.
            data_version (int, optional): Version of the ``data_param``
                dataset; ``None`` pins the latest at registration. Must stay
                ``None`` for a Collector that reads no dataset.
            exist (str): ``'skip'`` (default) returns the existing collector;
                ``'error'`` raises; ``'replace'`` drops it — results and
                history included — and rebuilds it.

        Returns:
            Collector: The registered collector.

        Raises:
            TypeError: If *collector*/*connector*/*params* hold a live object
                rather than plain data or a ref spec.
        """
        check_name(name, 'Collector')
        where = f"set_collector({name!r})"
        _validate_collector(collector, where)
        _validate_connector(connector, where)
        _validate_params(params, where)
        if name in self.collectors:
            if exist == 'skip':
                return self.collectors[name]
            if exist == 'error':
                raise RuntimeError(f"Collector '{name}' already registered")
            if exist != 'replace':
                raise ValueError(f"Unknown exist mode: {exist!r}")
        collector = pin_spec(collector, self.code)
        connector = pin_spec(connector, self.code)
        params = pin_params(params, self.code)
        data_version = self._pin_data(collector, params, data_version)
        if name in self.collectors:
            self.remove_collector(name)

        if path is not None:
            path = Path(path).absolute()
        elif self.path is None:
            raise ValueError(
                f"Collector '{name}': no path given and the registry has no base path"
            )

        entity = CollectorEntity.of(name, collector, connector, path, data_version)
        obj = self._build(entity, params)
        self.collectors[name] = obj
        if self._store is not None:
            self._store.register(entity, params)
        return obj

    def get_collector(self, name):
        return self.collectors.get(name)

    @operation
    def remove_collector(self, name):
        """Drop *name* — its definition, its ``hist`` rows and its ``path``
        directory, which is the Collector's own storage.

        Raises:
            KeyError: If *name* is not registered.
        """
        self.resolve(name)
        obj = self.collectors.pop(name)
        if self._store is not None:
            self._store.remove(name)
        if self.hist is not None:
            self.hist.remove_hist(collector_name=name)
        if obj.path is not None and obj.path.exists():
            shutil.rmtree(obj.path)
        return obj

    def names(self):
        return list(self.collectors)

    @operation
    def remove_results(self, node_name):
        """Drop everything collected for *node_name* — data and history both.

        The registry is the only thing that sees both halves: ``hist`` records
        what each collect call did, while the result itself is inside whichever
        Collector produced it. Removing one without the other leaves a history
        row pointing at data that is gone, or data no history accounts for.

        Definitions are untouched — this removes what a node produced, not the
        Collectors that were watching for it.
        """
        if self.hist is not None:
            self.hist.remove_hist(node_name=node_name)
        for collector in self.collectors.values():
            collector.reset_nodes([node_name])

    def __contains__(self, name):
        return name in self.collectors

    def __len__(self):
        return len(self.collectors)

    def __iter__(self):
        return iter(self.collectors.values())

    # ------------------------------------------------------------------
    # lookup
    # ------------------------------------------------------------------

    def resolve(self, names):
        """Collector instances for a name or a list of them (``None`` → every one).

        Raises:
            KeyError: If a name is not registered — a silent miss would look
                exactly like "this collector produced nothing".
        """
        if names is None:
            return list(self.collectors.values())
        names = as_names(names)
        missing = [n for n in names if n not in self.collectors]
        if missing:
            raise KeyError(f"Collector(s) not registered: {sorted(missing)}")
        return [self.collectors[n] for n in names]

    def match(self, node_attrs, names=None):
        """Collectors among *names* whose Connector matches *node_attrs*."""
        return [c for c in self.resolve(names) if c.connector.match(node_attrs)]

    def __repr__(self):
        return f"<Collectors {sorted(self.collectors)} path={self.path}>"
