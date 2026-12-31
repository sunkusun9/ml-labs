import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import ShuffleSplit

from ._data_wrapper import wrap, unwrap, DataWrapperProvider
from ._flow import TrainDataFlow
from ._store import NodeStore
from ._experimenter_store import ExperimenterStore
from ._describer import desc_spec
from ._logger import resolve_logger
from .collector import Collectors
from ._os_log import OsLogMixin
from ._lock import OperationLock, OperationMixin, operation
from ._common import (resolve_common_status, require_built_pipeline,
                      require_published_pipeline, error_payload)
from ._pipeline import (Pipeline, data_edges_stale, pipeline_edges_stale,
                        split_inputs_changed)


def _map_splits(fn, raw_splits):
    return [
        (fn(test_idx), [(fn(train_idx), None if valid_idx is None else fn(valid_idx))
                        for train_idx, valid_idx in inner_folds])
        for test_idx, inner_folds in raw_splits
    ]


def _same_splits(a, b):
    def flat(raw_splits):
        return [idx for test_idx, inner_folds in raw_splits
                for idx in (test_idx, *(i for fold in inner_folds for i in fold))]
    a, b = flat(a), flat(b)
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))




class OuterFold:
    """One outer fold: test indices and per-inner-fold TrainDataFlows.

    Every TrainDataFlow of every OuterFold shares the same NodeStore (the
    Experimenter's own — see ``Experimenter.node_store``); only ``outer_idx``/``j``
    (inner_idx) tell them apart.

    DataWrapperProvider inside each TrainDataFlow persists only indices — DataWrapper is transient.
    """

    def __init__(self, outer_idx, store, data, test_idx, train_idx_list, cache=None):
        self.outer_idx = outer_idx
        self.test_idx = test_idx
        self.data = data
        self.train_data_flows = [
            TrainDataFlow(
                store=store,
                data_source=DataWrapperProvider(data, train_idx, valid_idx=valid_idx,
                                                test_idx=test_idx),
                cache=cache,
                outer_idx=outer_idx,
                inner_idx=j,
            )
            for j, (train_idx, valid_idx) in enumerate(train_idx_list)
        ]

    def get_data(self, data, edges, inner_idx=0):
        return self.train_data_flows[inner_idx].get_data(data, edges)

    def get_test_data(self, edges, inner_idx=0):
        return self.train_data_flows[inner_idx].get_test(edges)



class Experimenter(OperationMixin, OsLogMixin):
    """Executes and manages a Pipeline experiment on a single dataset.

    Splits data using *sp* (outer) and optionally *sp_v* (inner), then runs
    node builds and Trial experiments fold-by-fold.

    No ``Project`` dependency, and nothing to inject but a ``cache``: an
    Experimenter owns its own :class:`~mllabs.ExperimenterStore`, built from
    ``path``, and everything needed to reopen it lives in that directory.
    ``Project`` only supplies the path and records the name in its index.

    Constructing is *creating*. It splits the data and writes a fresh state,
    so pointing it at an existing directory starts over rather than
    resuming — :meth:`load_experimenter` is how an existing one comes back.
    A Pipeline is never a constructor argument either way; adopt one with
    :meth:`set_pipeline`, which saves it as this Experimenter's ``pipeline.pkl``.

    Args:
        path: Its own base directory (``{project}/exp/{name}`` when
            created via a Project), created if it does not exist.
        name (str): Experimenter name. This is its identity — the directory
            above and the key used in TrialStore history.
        datastore (DataStore): Where the bound dataset is read from. Injected
            like *cache* and not persisted.
        data (str): Name of the dataset in *datastore* this Experimenter runs
            on. Fixed for its life — a different dataset is a different
            Experimenter.
        data_version (int, optional): The version to pin. Omitted, the latest
            at construction. Name and version are persisted, so reopening
            reads exactly this version again.
        sp: Outer splitter (sklearn splitter API). Default
            ``ShuffleSplit(n_splits=1, random_state=1)``.
        sp_v: Inner splitter for nested cross-validation. ``None`` disables.
        splitter_params (dict, optional): Maps splitter keyword args to column
            names in *data*, e.g. ``{'y': 'target'}``.
        title (str, optional): Human-readable experiment title.
        cache (DataCache, optional): Shared LRU cache.
        trial_store (TrialStore, optional): Where this Experimenter reads the
            Trials it is asked to run and records what they did. Injected once,
            like *cache*, rather than re-supplied per call — a project has
            exactly one and it does not change over an Experimenter's life. It
            is not persisted: a ``TrialStore`` is project-level, and an
            Experimenter reopened from its own directory has no way to find one
            that would not amount to guessing at the layout above it.

    Attributes:
        cache (DataCache): Shared LRU cache, or ``None``.
        collectors (Collectors): This Experimenter's own Collector registry, over
            ``{path}/collectors`` — definitions, collected data and
            :class:`~mllabs.CollectHist` alike. It belongs here rather
            than to the project because what a Collector writes is keyed by node
            name and nothing else, so two Experimenters sharing a registry would
            overwrite each other on any Trial name they have in common.
            Constructing the Experimenter restores it, so reopening one
            brings back its Collectors with it.
        pipeline (Pipeline): The adopted Pipeline, kept as this Experimenter's own
            ``pipeline.pkl``. ``pipeline_version`` is recorded too, but only
            as provenance — it names the published version this copy was
            taken from, and is ``None`` for an unpublished draft.

    Note:
        ``build``, ``exp`` and other node-graph-aware methods use
        ``self.pipeline`` — call :meth:`set_pipeline` first.
    """

    def __init__(
            self, path, name, datastore, data, data_version=None,
            sp = ShuffleSplit(n_splits=1, random_state=1), sp_v=None,
            splitter_params=None, title=None,
            cache=None, trial_store=None
        ):
        self._set_up(path, name, datastore, data, data_version, sp, sp_v,
                     splitter_params, title, cache, trial_store)
        raw_splits = self._compute_splits()
        if not _same_splits(raw_splits, self._compute_splits()):
            warnings.warn(
                f"Experimenter {name!r}: the splitter gives different folds each time it "
                f"runs. This Experimenter keeps the folds it was created with, but creating "
                f"it again will not reproduce them. Set random_state to an integer.",
                stacklevel=2)
        self.outer_folds = self._make_outer_folds(raw_splits)
        self.pipeline = Pipeline.empty()
        with self._lock.hold('create', f"Experimenter {name!r}"):
            self._save()
            self._mark_changed()

    def _set_up(self, path, name, datastore, data, data_version, sp, sp_v,
                splitter_params, title, cache, trial_store):
        self.name = name
        self.trial_store = trial_store
        self.datastore = datastore
        self.data_name = data
        self.data_version = datastore.resolve_version(data, data_version)
        self.data = wrap(datastore.get(data, self.data_version))
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._store = ExperimenterStore(self.path)
        self._lock = OperationLock(self.path)
        self.title = title
        self.sp = sp
        self.sp_v = sp_v
        self.splitter_params = splitter_params if splitter_params is not None else {}

        self.cache = cache
        self.node_store = NodeStore(self.path / '__folds')
        self.collectors = Collectors(self.path / 'collectors', datastore=datastore,
                                     operation=self._operation)

    def _reopen(self):
        fresh = vars(self._open(self.path, self.datastore, self.cache, self.trial_store))
        self.collectors.collectors = fresh.pop('collectors').collectors
        del fresh['_lock']
        self.__dict__.update(fresh)

    def _compute_splits(self):
        split_params = {}
        for k, v in self.splitter_params.items():
            split_params[k] = unwrap(self.data.select_columns(v))

        raw_splits = []
        for outer_train_idx, test_idx in self.sp.split(unwrap(self.data), **split_params):
            if self.sp_v is not None:
                train_data = self.data.iloc(outer_train_idx)
                inner_split_params = {'X': unwrap(train_data)}
                for k, v in self.splitter_params.items():
                    inner_split_params[k] = unwrap(train_data.select_columns(v))
                inner_folds = [
                    (outer_train_idx[train_idx], outer_train_idx[valid_idx])
                    for train_idx, valid_idx in self.sp_v.split(**inner_split_params)
                ]
            else:
                inner_folds = [(outer_train_idx, None)]
            raw_splits.append((test_idx, inner_folds))
        return raw_splits

    def _current_splits(self):
        return [
            (fold.test_idx,
             [(f.data_source.train_idx, f.data_source.valid_idx)
              for f in fold.train_data_flows])
            for fold in self.outer_folds
        ]

    def _make_outer_folds(self, raw_splits):
        return [
            OuterFold(
                outer_idx=i,
                store=self.node_store,
                data=self.data,
                test_idx=test_idx,
                train_idx_list=inner_folds,
                cache=self.cache,
            )
            for i, (test_idx, inner_folds) in enumerate(raw_splits)
        ]

    @property
    def pipeline_version(self):
        """The adopted Pipeline's version — ``None`` only for an in-memory build.

        Read off :attr:`pipeline` rather than kept beside it, so there is no
        second copy to fall out of step with it.
        """
        return self.pipeline.version

    @staticmethod
    def load_experimenter(path, datastore, cache=None, trial_store=None):
        """Reopen the Experimenter rooted at *path*.

        Everything comes out of that directory — meta and splits from its
        ``__exp.db``, the Pipeline from its ``pipeline.pkl`` — so no Project
        is involved and no ``pipeline_version`` is resolved. The splits come
        back as the stored indices rather than being recomputed. The bound
        dataset's name and pinned version are in the meta, and are read back
        from *datastore*. The name is the directory's own.

        Args:
            path: The Experimenter's base directory.
            datastore (DataStore): Holds the dataset this Experimenter is
                bound to, and any its Collectors read.
            cache (DataCache, optional): Shared LRU cache.
            trial_store (TrialStore, optional): Not saved on disk, so a
                reopened Experimenter has one only if it is given one here.

        Returns:
            Experimenter: The reopened Experimenter.

        Raises:
            KeyError: If *path* holds no saved Experimenter, or *datastore*
                no longer holds its pinned dataset version.
        """
        return Experimenter._open(path, datastore, cache, trial_store)

    @staticmethod
    def _open(path, datastore, cache, trial_store):
        path = Path(path)
        store = ExperimenterStore(path) if ExperimenterStore.stored_at(path) else None
        meta = store.fetch() if store is not None else None
        splitters = store.load_splitters() if store is not None else None
        if meta is None or splitters is None:
            raise KeyError(f"No experimenter saved at {path}")
        split_indices = splitters.pop('split_indices', None)

        exp = object.__new__(Experimenter)
        exp._change_id = meta['change_id']
        exp._set_up(path, meta['name'], datastore, meta['data_name'], meta['data_version'],
                    title=meta['title'], cache=cache, trial_store=trial_store,
                    **splitters)
        exp.outer_folds = exp._make_outer_folds(
            exp._compute_splits() if split_indices is None
            else _map_splits(lambda idx: idx.astype(np.intp), split_indices))
        exp.pipeline = store.load_pipeline() or Pipeline.empty()
        return exp

    @operation
    def set_pipeline(self, pipeline):
        """Adopt an already-loaded Pipeline. It must be a published version.

        Takes the Pipeline object directly rather than a version number —
        this class has no way to load one by version itself (see the class
        docstring); ``Project.set_experimenter()`` resolves that before
        calling this. ``self.pipeline_version`` is read straight off
        *pipeline* (its ``.version``), so it's never tracked as a separate,
        possibly-diverging value.

        The same gate as ``Trainer.set_pipeline``, and any published version
        passes. This used to accept a draft too, on the grounds that
        experimenting against a definition under edit is the point of
        experimenting — but a Trial carries the version it was authored
        against and is refused unless this Experimenter holds it, and an
        adopted draft holds nothing to compare with. Publishing costs nothing
        anyway: an unchanged definition builds to the number it already has.

        The Pipeline is written to this Experimenter's own ``pipeline.pkl``,
        which is what the constructor reads back — reopening needs only this
        directory, never a Project. Persisting requires an
        ``experimenter_store``; without one this Experimenter keeps the
        Pipeline in memory only, the same way it skips saving its meta.

        Moving between versions diffs the two Pipelines (:meth:`Pipeline.diff_from`)
        and drops exactly the node artifacts the change invalidates: nodes
        whose definition or inputs differ, everything downstream of them, and
        nodes that no longer exist. A Trial's results and history are kept —
        they document what ran, on which version. Those that read something
        the change reaches (:meth:`stale_trials`) are marked not reproducible,
        for good.

        Args:
            pipeline (Pipeline): Already-built, already-published Pipeline.

        Returns:
            Pipeline: *pipeline*, unchanged.

        Raises:
            ValueError: If *pipeline* is a draft.
        """
        require_built_pipeline(pipeline)
        require_published_pipeline(pipeline)
        stale = self.stale_nodes(pipeline)
        self._mark_trials(self.stale_trials(pipeline))
        if stale:
            self.reset_nodes(stale)
        self.pipeline = pipeline
        self._store.save_pipeline(pipeline)
        self._store.set(self.name, 'pipeline_version', self.pipeline_version)
        return pipeline

    def stale_nodes(self, pipeline):
        """Nodes whose artifacts adopting *pipeline* would drop.

        The answer :meth:`set_pipeline` acts on, available before acting — that
        call resets exactly this list, because it is this method's caller. One
        implementation, so a preview cannot drift from the act it previews.

        Asked before rather than after because adoption *spends* the answer:
        staleness is derived by comparing two Pipelines
        (:meth:`Pipeline.diff_from`) and immediately turned into deletions, so
        afterwards there is no stale artifact left to find. Pass the published
        Pipeline instead of a draft and the same call answers whether this
        Experimenter is behind, and what catching up would cost.

        Nothing is stale while nothing is adopted: the empty Pipeline is the
        absence of a prior definition, not a claim that nothing was built, and
        diffing against it would name every node here.

        Args:
            pipeline (Pipeline): The candidate, already built. Building is what
                mints a version, so build first and then ask — this never
                builds, and so never publishes.

        Returns:
            list[str]: Node names, sorted. Names, not a claim that each has an
            artifact here — ``get_status(name)`` says which ones actually cost
            something to drop.
        """
        require_built_pipeline(pipeline)
        if self.pipeline.is_empty:
            return []
        return sorted(pipeline.diff_from(self.pipeline))

    def stale_trials(self, pipeline):
        stale = set(self.stale_nodes(pipeline))
        if self.pipeline.is_empty:
            return []
        return self._trials_where(
            lambda edges: pipeline_edges_stale(edges, stale, self.pipeline, pipeline))

    def _trials_where(self, is_stale):
        if self.trial_store is None:
            return []
        names = []
        for name, reproducible in self.trial_store.reproducible(self.name).items():
            if not reproducible:
                continue
            trial = self.trial_store.get_by_name(name)
            if trial is None or is_stale(trial.edges):
                names.append(name)
        return names

    def _mark_trials(self, names):
        if names:
            self.trial_store.mark_not_reproducible(names, self.name)

    def data_stale(self, version=None):
        """What moving to *version* of the dataset would reach, without moving.

        Decided from ``DataStore.since`` alone — neither version is loaded:

        - **splits**: the row identity changed, or a column ``splitter_params``
          reads did. Then the splits are recomputed and everything goes.
          Otherwise the existing fold indices carry over unchanged.
        - **nodes**: a node whose DataSource columns resolve differently or
          changed between the versions, and everything reading such a node.
          A DataSource dtype selector (``*@numeric``) cannot be checked this
          way and counts as stale.
        - **trials**: reproducible Trials that read a stale node or a changed
          column — or that read a node no longer in the Pipeline, or whose
          definition is gone, since they cannot be checked. Moving marks them
          not reproducible and keeps their results.

        What is not listed gives the same result on the new version.

        Args:
            version (int, optional): Target version of this Experimenter's
                dataset. ``None`` means the latest.

        Returns:
            dict: ``{'splits': bool, 'nodes': [...], 'trials': [...]}``, names
            sorted. All empty when *version* is the current one.

        Raises:
            KeyError: No such version.
        """
        version = self.datastore.resolve_version(self.data_name, version)
        if version == self.data_version:
            return {'splits': False, 'nodes': [], 'trials': []}
        old = self.datastore.since(self.data_name, self.data_version)
        new = self.datastore.since(self.data_name, version)
        splits = split_inputs_changed(self.splitter_params, old, new)
        if splits:
            nodes = set(self.pipeline.topo_order())
        else:
            nodes = self.pipeline.data_stale_nodes(old[1], new[1])

        trials = self._trials_where(lambda edges: (
            splits
            or pipeline_edges_stale(edges, nodes, self.pipeline, self.pipeline)
            or data_edges_stale(edges, nodes, old[1], new[1])))
        return {'splits': splits, 'nodes': sorted(nodes), 'trials': trials}

    @operation
    def _move_data(self, version):
        plan = self.data_stale(version)
        if version == self.data_version:
            return plan
        data = wrap(self.datastore.get(self.data_name, version))
        self.pipeline.check_data_compatibility(data)

        self._mark_trials(plan['trials'])
        self.reset_nodes(plan['nodes'])

        raw_splits = None if plan['splits'] else self._current_splits()
        self.data_version = version
        self.data = data
        self.outer_folds = self._make_outer_folds(
            self._compute_splits() if raw_splits is None else raw_splits)
        for collector in self.collectors:
            collector._experimenter = None
        self._store.save_splitters(self.name, self._splitters(), data_version=version)
        return plan

    def _require_trial_store(self):
        if self.trial_store is None:
            raise RuntimeError(
                "No trial_store. An Experimenter made by Project.set_experimenter() / "
                "load_experimenter() gets the project's; a standalone one takes it "
                "as Experimenter(..., trial_store=...)."
            )
        return self.trial_store

    def get_n_splits(self):
        return len(self.outer_folds)

    def get_n_splits_inner(self):
        return len(self.outer_folds[0].train_data_flows)

    def _all_stores(self):
        """Flatten every fold's flow into one list."""
        return [
            store
            for outer_fold in self.outer_folds
            for store in outer_fold.train_data_flows
        ]

    def get_status(self, node_name):
        """Return the disk status of a Pipeline node across all folds.

        One :class:`NodeStore` covers this whole Experimenter, every fold sharing the
        same instance (told apart by ``outer_idx``/``inner_idx``). Returns
        the common status if all folds agree, or ``'inconsistent'`` if they
        differ.

        Nodes only. A Trial persists nothing, so it is always ``None`` here
        no matter how many times it has run — its per-fold status lives in
        ``TrialStore.get_status(trial_name, experimenter)``.

        Returns:
            ``'built'``, ``'error'``, ``None`` (init), or ``'inconsistent'``.
        """
        return resolve_common_status(
            status
            for store in self._all_stores()
            if (status := store.status(node_name)) is not None
        )

    @operation
    def reset_nodes(self, nodes):
        """Reset Pipeline nodes, and every node downstream of them, to ``init``.

        Removes node objects and clears cache entries for the affected nodes.
        Downstream nodes go too: each was fitted on its ancestors' outputs, and
        a rebuilt ancestor need not reproduce them (an unseeded shuffle, a
        cross-fit, a neural net), so keeping them would leave models fitted on
        inputs that no longer exist. :meth:`Trainer.reset_nodes` cascades the
        same way.

        Pipeline nodes only — the artifacts a build produced. A Trial has
        none to remove; :meth:`remove_trial_result` is its counterpart.

        Args:
            nodes (list[str]): Node names to reset.

        Returns:
            list[str]: Every node reset, in topological order where the
            adopted Pipeline knows it.
        """
        affected = set(nodes)
        for name in nodes:
            affected |= self.pipeline.descendants(name)
        order = [n for n in self.pipeline.topo_order() if n in affected]
        reset = order + sorted(affected - set(order))

        for name in reset:
            for store in self._all_stores():
                store.reset_node(name)

        if self.cache is not None:
            self.cache.clear_nodes(reset)
        return reset

    @operation
    def remove_trial_result(self, name):
        """Drop what this Experimenter has of Trial *name* — its results and its history.

        A Trial leaves no artifact, so its result is whatever its Collectors
        kept, held in this Experimenter's own registry;
        :meth:`Collectors.remove_results` clears that along with the matching
        ``CollectHist`` rows. Its ``experiment_hist`` rows go too, which is what
        makes the next ``exp()`` run the Trial again: folds are skipped on the
        strength of a recorded ``'built'`` status and nothing else, so the
        history is the only thing holding one back.

        Only this Experimenter's rows go — another Experimenter's record of the
        same Trial is its own — and the definition stays, since it belongs to
        the project. Removing that too is ``Project.remove_trial``.

        The history half is skipped when there is no :attr:`trial_store`,
        leaving only the collected results to remove.

        Args:
            name (str): Trial name.
        """
        self.collectors.remove_results(name)
        if self.trial_store is not None:
            self.trial_store.remove_hist(trial_name=name, experimenter=self.name)

    def collect_errors(self, collectors=None):
        """Collection failures recorded in this Experimenter's registry.

        The read half of what :meth:`remove_trial_result` writes: a Collector's
        history is this Experimenter's, so asking the project about it means
        coming through here (``Project.collect_errors``).

        Args:
            collectors (str | list[str], optional): Registered Collector names.
                ``None`` reads every row in the history, including any left by a
                Collector that has since been removed from the registry — the
                failure still happened.

        Returns:
            list[dict]: ``collector_name``, ``node_name``, ``outer_idx``,
            ``inner_idx``, ``pipeline_version``, and the failure merged in flat
            — ``phase`` (``'output'``/``'ext'``/``'collect'``/``'push'``, which
            of the four points broke), ``type``, ``message``, ``traceback``.
            Empty when nothing failed. ``collect_date``/``elapsed`` are not
            here — that is ``collectors.hist.get_errors()``.
        """
        hist = self.collectors.hist
        if collectors is None:
            rows = hist.get_errors()
        else:
            rows = [row for c in self._collectors_named(collectors)
                    for row in hist.get_errors(collector_name=c.name)]
        return [{'collector_name': r['collector_name'],
                 'node_name': r['node_name'],
                 'outer_idx': r['outer_idx'],
                 'inner_idx': r['inner_idx'],
                 'pipeline_version': r['pipeline_version'],
                 'data_version': r['data_version'],
                 **(r['info'] or {})}
                for r in rows]

    def _collectors_named(self, collectors):
        """Registered Collectors for a name or a list of them.

        A bare string is wrapped rather than iterated — ``resolve`` takes a
        list, so passing one name straight through would ask for its letters.
        """
        if isinstance(collectors, str):
            collectors = [collectors]
        return self.collectors.resolve(collectors)

    def uncollected_trials(self, collectors=None):
        """Trials a Collector matches but has no result for, per Collector.

        Answers the one question about this Experimenter that no single store
        can: whether a Trial that *ran* here left the Collector anything.
        `experiment_hist` knows what ran (project-wide, so this Experimenter's
        rows are keyed by its name), `collect_hist` knows what was collected
        (registry-local), and which Collectors even apply comes from matching
        their Connectors against the Trial spec. All three meet here because
        ``trial_store`` is injected and the registry is ours.

        Written by hand the join tends to lose two things. A Trial that has no
        history row at all reads as "collected" unless absence is checked for
        separately, and a Trial that never ran reads as a collection failure —
        which then invites ``remove_trial_result`` on history that was fine.
        So only folds recorded ``'built'`` here are considered, and a Trial is
        reported when any of them lacks a ``'collected'`` row: an ``'error'``, an
        ``'empty'`` (usually a misconfigured ``output_var``) and a missing row
        all fall on the same side, since all three mean nothing was kept.

        A Trial that has not run is not a collection problem — that is
        ``Project.pending_trials``.

        Args:
            collectors (str | list[str], optional): Registered Collector names.
                ``None`` asks about every one of them.

        Returns:
            dict: ``{collector_name: [trial_name, ...]}``, one key per asked-for
            Collector, empty list when it has everything.
        """
        trial_store = self._require_trial_store()
        hist = self.collectors.hist

        collected = {(r['collector_name'], r['node_name'], r['outer_idx'], r['inner_idx'])
                     for r in hist.get_hist(status='collected')}
        built = {}
        for r in trial_store.get_hist(experimenter=self.name, status='built'):
            built.setdefault(r['trial_name'], []).append((r['outer_idx'], r['inner_idx']))

        targets = {c.name for c in self._collectors_named(collectors)}
        result = {name: [] for name in targets}
        for trial in trial_store.list_trials():
            folds = built.get(trial.name)
            if not folds:
                continue
            for c in self.collectors.match(trial.get_spec()):
                if c.name in targets and any(
                        (c.name, trial.name, o, i) not in collected for o, i in folds):
                    result[c.name].append(trial.name)
        return result

    def error_nodes(self, nodes=None):
        """Failed folds of this Experimenter's Pipeline nodes, one dict each.

        Pipeline nodes only, as the name says. Error detail does not live on
        the artifact (see ``NodeStore``) — it is in this Experimenter's own
        ``node_hist`` — so this reads history rather than walking fold
        directories. Trial errors are the project's to report, since that is
        where their history lives: ``Project.error_trials(experimenter=)``.

        Args:
            nodes (list[str], optional): Node names to check. ``None`` checks
                every node recorded here.

        Returns:
            list[dict]: ``node_name``, ``outer_idx``, ``inner_idx``,
            ``pipeline_version`` and the flattened failure (``type``,
            ``message``, ``traceback``). Empty when nothing failed. The rest of
            a node's ``info`` (definition, edges, fit_time…) is not here — that
            is ``node_store.get_hist()``.
        """
        node_set = None if nodes is None else set(nodes)
        return [
            {'node_name': r['node_name'],
             'outer_idx': r['outer_idx'],
             'inner_idx': r['inner_idx'],
             'pipeline_version': r['pipeline_version'],
             'data_version': r['data_version'],
             **error_payload(r['info'])}
            for r in self.node_store.get_hist()
            if r['status'] == 'error' and (node_set is None or r['node_name'] in node_set)
        ]

    @operation
    def build(self, nodes=None, rebuild=False, n_jobs=1, gpu_id_list=None, logger=None):
        """Build Pipeline nodes.

        Staleness is settled when a Pipeline is adopted (:meth:`set_pipeline`),
        so anything still on disk when this runs is current — it only builds
        what is missing.

        Args:
            nodes: Node query — ``None`` (all nodes), ``list``, or regex ``str``.
            rebuild (bool): If ``True``, rebuild already-built nodes, together
                with every node downstream of them (:meth:`reset_nodes`).
            n_jobs (int): Number of parallel workers. Default 1 (sequential).
            gpu_id_list (list, optional): GPU IDs to use for GPU-enabled nodes.
            logger: Logger instance. Default: shared ``DefaultLogger.get_instance()``.
        """
        from ._executor import _execute_single, _execute_multi
        from ._tracker import LoggerExecuteTracker, NodeInfoTracker
        logger = resolve_logger(logger)
        pipeline = self.pipeline
        pipeline.check_data_compatibility(self.data)
        node_names = set(pipeline.get_node_names(nodes))
        target_nodes = [i for i in pipeline.topo_order() if i in node_names]
        if rebuild:
            node_names |= set(self.reset_nodes(target_nodes))
            target_nodes = [i for i in pipeline.topo_order() if i in node_names]

        jobs = self._make_node_jobs(pipeline, target_nodes, gpu_id_list)
        if not jobs:
            logger.info("No nodes to build")
            return

        logger.info(f"Building {len(jobs)} job(s)")
        n_jobs = min(n_jobs, len(jobs))
        tracker = NodeInfoTracker(
            LoggerExecuteTracker(len(jobs), n_jobs, logger),
            self.node_store, self.pipeline_version, data_version=self.data_version,
        )

        try:
            if n_jobs > 1:
                log_dir = self.path / '__worker_logs' if self._os_log_state is not None else None
                errors = _execute_multi(jobs, n_jobs, self.node_store, gpu_id_list=gpu_id_list,
                                        tracker=tracker, log_dir=log_dir, chained=True)
            else:
                errors = _execute_single(jobs, self.node_store, gpu_id_list=gpu_id_list,
                                         tracker=tracker, chained=True)
        finally:
            tracker.close()

        error_names = sorted({n for _, _, n in errors})
        n_ok = len(jobs) - len(errors)
        if errors:
            logger.info(f"Build complete: {n_ok}/{len(jobs)} job(s), {len(errors)} error(s): {error_names}")
        else:
            logger.info(f"Build complete: {len(jobs)} job(s)")

    def _make_node_jobs(self, pipeline, node_names, gpu_id_list):
        """Expand Pipeline node names into per-fold Jobs.

        Skip decisions live here, not in the executor (mirrors ``_make_jobs``
        for Trials) — a fold already built for a given node is left out; the
        executor only orders dispatch among what's left, and records what it
        couldn't reach as blocked.
        """
        from ._executor import Job
        from .adapter import resolve_node_adapter
        from .adapter._base import GPU_NO

        gpu_cache = {}
        jobs = []
        for name in node_names:
            node = pipeline.get_node(name)
            spec = node.get_spec()
            if gpu_id_list and name not in gpu_cache:
                adapter = resolve_node_adapter(node.processor, node.adapter)
                gpu_cache[name] = adapter.get_gpu_usage(node.params) != GPU_NO
            need_gpu = gpu_cache.get(name, False)

            for outer_idx, outer_fold in enumerate(self.outer_folds):
                for inner_idx, flow in enumerate(outer_fold.train_data_flows):
                    if flow.status(name) == 'built':
                        continue
                    jobs.append(Job(name, spec, outer_idx, inner_idx, flow, need_gpu=need_gpu))
        return jobs

    @operation
    def exp(self, trials, collectors=None, n_jobs=1, gpu_id_list=None, logger=None):
        """Run *trials* against the node graph and invoke matching Collectors.

        Args:
            trials (list[str]): Trial names, out of :attr:`trial_store`. Each
                runs on every fold here; folds already recorded
                ``'built'`` are dropped, so passing the same names again
                continues an interrupted pass instead of repeating it.
            collectors (list[str], optional): Names to collect with, out of
                this Experimenter's own :attr:`collectors` registry. ``None``
                (default) uses every Collector registered there; ``[]`` collects
                nothing. Outcomes go to that registry's ``hist`` — the history
                belongs to the Experimenter, not to the selection made for one call.
            n_jobs (int): Number of parallel workers. Default 1 (sequential).
            gpu_id_list (list, optional): GPU IDs to use for GPU-enabled trials.
            logger: Logger instance. Default: shared ``DefaultLogger.get_instance()``.

        **Names, not Trials.** A Trial belongs to the project, and this reads
        it out of :attr:`trial_store` rather than taking a definition in.
        Running was previously also how a Trial got registered, which put
        authoring inside execution — you could not add one to the project
        without executing it, and an ``exp()`` call could silently redefine a
        name another Experimenter had already used. Authoring is ``Project.set_trial`` now,
        and this only executes what is already there.

        Every fold that actually runs records its outcome in the store as it
        finishes (see :class:`~mllabs._tracker.TrialHistTracker`). Folds
        skipped as already built produce no new row — their result was
        recorded when they ran.

        Raises:
            RuntimeError: If this Experimenter has no ``trial_store``.
            KeyError: If a name is not registered in it.
        """
        from ._tracker import TrialHistTracker
        logger = resolve_logger(logger)
        pipeline = self.pipeline
        pipeline.check_data_compatibility(self.data)
        trial_store = self._require_trial_store()

        collectors = self._resolve_collectors(collectors)
        jobs = self._make_jobs(trials)
        if not jobs:
            logger.info("No trials to run")
            return

        logger.info(f"Experimenting {len(jobs)} job(s)")
        self._reopen_outers({(j.name, j.outer_idx) for j in jobs})
        errors, uncollected = self._run_trial_jobs(
            jobs, collectors,
            lambda base: TrialHistTracker(
                base, trial_store, self.name, self.pipeline_version,
                collect_hist=self.collectors.hist, data_version=self.data_version),
            n_jobs, gpu_id_list, logger)

        error_names = sorted({n for _, _, n in errors})
        n_ok = len(jobs) - len(errors)
        if errors:
            logger.info(f"Exp complete: {n_ok}/{len(jobs)} job(s), "
                        f"{len(errors)} error(s): {error_names}")
        else:
            logger.info(f"Exp complete: {len(jobs)} job(s)")
        self._warn_uncollected(uncollected, logger)

    @staticmethod
    def _warn_uncollected(uncollected, logger):
        for status, what, hint in (
                ('error', 'Collection failed', 'See collect_errors() for the details.'),
                ('empty', 'Nothing was collected', 'Check that output_var matches a column.')):
            found, folds = {}, set()
            for s, collector, trial, outer_idx, inner_idx in uncollected:
                if s == status:
                    found.setdefault(collector, set()).add(trial)
                    folds.add((collector, trial, outer_idx, inner_idx))
            if found:
                where = '; '.join(f"{c}: {', '.join(sorted(t))}" for c, t in sorted(found.items()))
                logger.warning(f"{what} {len(folds)} time(s) ({where}). {hint}")

    def _reopen_outers(self, outers):
        built = {(r['trial_name'], r['outer_idx'])
                 for r in self.trial_store.get_hist(experimenter=self.name, status='built')}
        for name, outer_idx in outers & built:
            self.trial_store.remove_hist(name, self.name, outer_idx, status='built')
        for c in self.collectors:
            for name, outer_idx in outers:
                c.abort_node(name, outer_idx)

    @operation
    def recollect(self, collectors=None, trials=None, n_jobs=1, gpu_id_list=None,
                  logger=None):
        from ._tracker import RecollectTracker
        logger = resolve_logger(logger)
        self.pipeline.check_data_compatibility(self.data)
        trial_store = self._require_trial_store()
        targets = {c.name: c for c in self._collectors_named(collectors)}

        explicit = trials is not None
        if isinstance(trials, str):
            trials = [trials]
        if explicit:
            found = []
            for name in dict.fromkeys(trials):
                if not isinstance(name, str):
                    raise TypeError(
                        f"recollect(trials=): expected Trial names, got "
                        f"{type(name).__name__}."
                    )
                trial = trial_store.get_by_name(name)
                if trial is None:
                    raise KeyError(f"Trial '{name}' is not registered.")
                found.append(trial)
        else:
            found = trial_store.list_trials()

        gaps, skipped = {}, []
        reproducible = trial_store.reproducible(self.name)
        for trial in found:
            trial_gaps = self._collect_gaps(trial, targets)
            if not trial_gaps:
                continue
            if not reproducible[trial.name]:
                if explicit:
                    raise ValueError(
                        f"Trial '{trial.name}' is not reproducible here: a node or "
                        f"column it reads has changed since it ran, so what a new "
                        f"run collects would not belong with its results. Author "
                        f"it under a new name to run it on the current versions."
                    )
                skipped.append(trial.name)
                continue
            for outer_idx, names in trial_gaps.items():
                by_trial = gaps.setdefault(names, {})
                by_trial.setdefault(trial.name, (trial, []))[1].append(outer_idx)

        if skipped:
            logger.info(f"Skipped {len(skipped)} trial(s) that are not "
                        f"reproducible: {skipped}")
        if not gaps:
            logger.info("Nothing to recollect")
            return

        n_total = 0
        errors, uncollected = {}, []
        for names, by_trial in gaps.items():
            group = [targets[n] for n in names]
            jobs = []
            for trial, outers in by_trial.values():
                folds = [(o, i) for o in outers
                         for i in range(len(self.outer_folds[o].train_data_flows))]
                jobs.extend(self._trial_jobs(trial, folds))
                for c in group:
                    for o in outers:
                        c.abort_node(trial.name, o)
                        self.collectors.hist.remove_hist(c.name, trial.name, o)
            logger.info(f"Recollecting {len(jobs)} job(s) for {list(names)}")
            n_total += len(jobs)
            group_errors, group_uncollected = self._run_trial_jobs(
                jobs, group,
                lambda base: RecollectTracker(
                    base, names, self.pipeline_version,
                    collect_hist=self.collectors.hist, data_version=self.data_version),
                n_jobs, gpu_id_list, logger)
            errors.update(group_errors)
            uncollected.extend(group_uncollected)

        if errors:
            logger.info(f"Recollect complete: {n_total - len(errors)}/{n_total} job(s), "
                        f"{len(errors)} error(s): {sorted({n for _, _, n in errors})}")
        else:
            logger.info(f"Recollect complete: {n_total} job(s)")
        self._warn_uncollected(uncollected, logger)

    def _collect_gaps(self, trial, names):
        matched = [c.name for c in self.collectors.match(trial.get_spec(), list(names))]
        if not matched:
            return {}
        settled = {(r['collector_name'], r['outer_idx'], r['inner_idx'])
                   for r in self.collectors.hist.get_hist(node_name=trial.name)
                   if r['status'] in ('collected', 'empty')}
        unfinished = {o for o, _ in self._pending_folds(trial.name)}
        gaps = {}
        for o, fold in enumerate(self.outer_folds):
            if o in unfinished:
                continue
            missing = tuple(sorted(
                n for n in matched
                if any((n, o, i) not in settled for i in range(len(fold.train_data_flows)))))
            if missing:
                gaps[o] = missing
        return gaps

    def _run_trial_jobs(self, jobs, collectors, make_tracker, n_jobs, gpu_id_list, logger):
        from ._executor import _execute_single, _execute_multi
        from ._tracker import LoggerExecuteTracker

        trial_store = self._require_trial_store()
        for c in collectors:
            c.on_attach(self)
            c._setup(len(self.outer_folds), len(self.outer_folds[0].train_data_flows))
        n_jobs = min(n_jobs, len(jobs))
        tracker = make_tracker(LoggerExecuteTracker(len(jobs), n_jobs, logger))

        try:
            if n_jobs > 1:
                log_dir = self.path / '__worker_logs' if self._os_log_state is not None else None
                errors = _execute_multi(jobs, n_jobs, trial_store, gpu_id_list=gpu_id_list,
                                        collectors=collectors, tracker=tracker,
                                        log_dir=log_dir)
            else:
                errors = _execute_single(jobs, trial_store, gpu_id_list=gpu_id_list,
                                         collectors=collectors, tracker=tracker)
        finally:
            tracker.close()
        return errors, tracker.uncollected

    def _resolve_collectors(self, names):
        """Collector instances for *names*, out of this Experimenter's own registry.

        Names rather than instances, for the same reason ``processor`` and
        ``adapter`` are string refs: a Collector this registry does not know
        has no place here to write to, and would quietly deposit its
        results outside this Experimenter — which is exactly what giving each
        one its own registry prevents. ``Collectors.resolve`` raises on an unknown name,
        so a typo is not a silent "collected nothing" either.
        """
        if names is not None:
            bad = [n for n in names if not isinstance(n, str)]
            if bad:
                raise TypeError(
                    f"exp(collectors=): expected Collector names registered on "
                    f"this Experimenter, got {[type(b).__name__ for b in bad]}. "
                    f"Register with e.collectors.set_collector(name, ...) and "
                    f"pass the name."
                )
        return self.collectors.resolve(names)

    def _pending_folds(self, trial_name):
        status = self._require_trial_store().get_status(trial_name, self.name)
        folds = [(o, i)
                 for o in range(len(self.outer_folds))
                 for i in range(len(self.outer_folds[o].train_data_flows))]
        open_outers = {o for o, i in folds if status.get((o, i)) != 'built'}
        return [f for f in folds if f[0] in open_outers]

    def _refusal(self, trial, pending):
        if trial.pipeline_version != self.pipeline_version:
            return (
                f"Trial '{trial.name}' is defined against pipeline version "
                f"{trial.pipeline_version}, and this Experimenter has "
                f"adopted version {self.pipeline_version}. Its results "
                f"would describe a definition it did not run on. Adopt "
                f"that version here, or author the Trial under a new name "
                f"against this one."
            )
        open_outers = {o for o, _ in pending}
        rows = self.trial_store.get_hist(
            trial_name=trial.name, experimenter=self.name, status='built')
        if any(not r['reproducible'] and r['outer_idx'] not in open_outers for r in rows):
            return (
                f"Trial '{trial.name}' is partly finished, and a node or column it "
                f"reads has changed since. Its remaining folds would mix with "
                f"results from other conditions. Start it over with "
                f"remove_trial_result('{trial.name}'), or author it under a "
                f"new name."
            )
        return None

    def _make_jobs(self, trials):
        """Expand Trial names into one Job per fold that still needs running.

        A name means the whole grid: every ``(outer_idx, inner_idx)`` here.
        Fold selection is not something a caller has to spell out —
        ``'built'`` folds are dropped here, so handing the same names back
        after an interrupted pass continues it rather than repeating it.

        The unit of re-run is the outer fold: if any inner fold of an outer is
        not recorded ``'built'`` in ``TrialStore.experiment_hist`` (``'error'``
        or no row), every inner fold of that outer gets a job. Collectors that
        aggregate over inner folds hold them in memory until the outer is
        complete, so the inner folds that did finish would never be pushed
        again — re-running them all is what lets the outer complete, in this
        session or a later one. Decided from history alone, so nothing has to
        be undone at failure time.

        Whether the definition changed since is not checked, and can no longer
        differ silently: ``Project.set_trial`` refuses to redefine a name that
        has succeeded before. Rerunning one is
        :meth:`remove_trial_result` and nothing else.

        A Trial defined against another Pipeline version is then refused rather
        than run. Its outcome would be filed under a definition it never ran
        on, and collected results are keyed by node name and fold with no
        version in them at all, so two versions of one name would overwrite
        each other's metrics with nothing to say which won. So is one whose
        finished outer folds are no longer reproducible.

        **The version is checked only where a job would be created.** A name
        with every fold already built produces nothing to file, so it passes
        quietly however far the pipeline has moved on — which is what keeps
        "hand back the same names and an interrupted pass continues" true.
        Refusing there would make re-running a finished round an error instead
        of a no-op. A name with *some* folds left is still refused: that is
        exactly where new results would land beside old ones.

        The definition, its spec and its GPU verdict are resolved once per
        name, not once per fold — and not at all for a name with nothing left
        to run.
        """
        trial_store = self._require_trial_store()
        if isinstance(trials, str):
            trials = [trials]
        jobs = []
        seen = set()
        for name in trials:
            if not isinstance(name, str):
                raise TypeError(
                    f"exp(trials=): expected Trial names, got "
                    f"{type(name).__name__}. Register the Trial with "
                    f"project.set_trial(trial) and pass its name."
                )
            if name in seen:
                continue
            seen.add(name)
            trial =trial_store.get_by_name(name)
            if trial is None:
                raise KeyError(
                    f"Trial '{name}' is not registered. Add it with "
                    f"project.set_trial(trial) before running it."
                )
            pending = self._pending_folds(name)
            if not pending:
                continue
            refusal = self._refusal(trial, pending)
            if refusal is not None:
                raise ValueError(refusal)
            jobs.extend(self._trial_jobs(trial, pending))
        return jobs

    def _trial_jobs(self, trial, folds):
        from ._executor import Job
        from .adapter import resolve_node_adapter
        from .adapter._base import GPU_NO

        spec = trial.get_spec()
        adapter = resolve_node_adapter(spec.processor, spec.adapter)
        need_gpu = adapter.get_gpu_usage(spec.params) != GPU_NO
        return [Job(trial.name, spec, o, i, self.outer_folds[o].train_data_flows[i],
                    need_gpu=need_gpu)
                for o, i in folds]

    def get_split(self, o_idx=0, i_idx=0):
        source = self.outer_folds[o_idx].train_data_flows[i_idx].data_source
        return {
            'train': np.array(source.train_idx),
            'valid': None if source.valid_idx is None else np.array(source.valid_idx),
            'test': np.array(source.test_idx),
        }

    def get_train_data(self, edges, o_idx=0, i_idx=0):
        return self.outer_folds[o_idx].train_data_flows[i_idx].get_train(edges)

    def get_valid_data(self, edges, o_idx=0, i_idx=0):
        return self.outer_folds[o_idx].train_data_flows[i_idx].get_valid(edges)

    def get_test_data(self, edges, o_idx=0, i_idx=0):
        return self.outer_folds[o_idx].get_test_data(edges, i_idx)

    def get_node_info(self):
        pipeline = self.pipeline
        lines = [f"# Experiment Pipeline Summary\n"]
        lines.append(f"- **DataSource**\n")

        for name in pipeline.nodes.keys():
            if name is None:
                continue
            spec = pipeline.get_node_spec(name)
            processor = spec.processor
            processor_name = getattr(processor, '__name__', processor) if processor else 'None'
            edges_info = ", ".join(
                f"{key}: {dsl_string}" for key, dsl_string in spec.edges.items()
            )
            lines.append(f"## {name}")
            lines.append(f"- **Processor**: {processor_name}")
            lines.append(f"- **Method**: {spec.method}")
            lines.append(f"- **Edges**: {edges_info}")

            descendants = pipeline.descendants(name)
            if descendants:
                lines.append(f"- **Descendants**: {sorted(descendants)}")
            lines.append("")

        return "\n".join(lines)

    def get_objs(self, node_name, outer_idx = 0, inner_idx = 0):
        """``(obj, result)`` for one built Pipeline node in one fold.

        Nodes only — a Trial's fitted model is never written anywhere, so
        naming one here raises ``FileNotFoundError``. What a Trial produced
        is whatever its Collectors kept.
        """
        return self.outer_folds[outer_idx].train_data_flows[inner_idx].get_objs(node_name)

    def _save(self):
        self._store.save({
            'name': self.name,
            'data_name': self.data_name,
            'data_version': self.data_version,
            'title': self.title,
            'pipeline_version': self.pipeline_version,
        })
        self._store.save_splitters(self.name, self._splitters())

    def _splitters(self):
        dtype = np.int32 if self.data.get_shape()[0] <= np.iinfo(np.int32).max else np.int64
        return {
            'sp': self.sp,
            'sp_v': self.sp_v,
            'splitter_params': self.splitter_params,
            'split_indices': _map_splits(lambda idx: np.asarray(idx, dtype=dtype),
                                         self._current_splits()),
        }

    def desc_spec(self):
        return desc_spec(self)
