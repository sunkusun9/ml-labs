from functools import cached_property
from pathlib import Path

from ._common import error_payload, require_built_pipeline
from ._edge_dsl import referenced_nodes
from ._experimenter_store import ExperimenterStore
from ._pipeline import Pipeline
from ._predictor_store import PredictorStore
from ._store import NodeStore
from ._trainer_store import TrainerStore
from .collector import CollectHist, Collectors, CollectorStore

DONE, FAILED, PARTIAL, NOT_STARTED, MISMATCHED = (
    'done', 'error', 'partial', 'not_started', 'mismatched')
TRIAL_STATES = (DONE, FAILED, PARTIAL, NOT_STARTED, MISMATCHED)
BUILT, NOT_BUILT = 'built', 'not_built'


def node_states(store, names, folds):
    states = {}
    for name in names:
        built = sum(store.status(name, o, i) == 'built' for o, i in folds)
        if built == len(folds):
            state = BUILT
        elif 'error' in store.get_status(name).values():
            state = FAILED
        else:
            state = PARTIAL if built else NOT_BUILT
        states[name] = state, built
    return states


class ExperimenterQueries:

    @property
    def pipeline_version(self):
        """The adopted Pipeline's version — ``None`` only for an in-memory build.

        Read off :attr:`pipeline` rather than kept beside it, so there is no
        second copy to fall out of step with it.
        """
        return self.pipeline.version

    @property
    def _folds(self):
        return [(o, i) for o, n in enumerate(self._fold_counts) for i in range(n)]

    @property
    def _collect_hist(self):
        return self.collectors.hist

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
        hist = self._collect_hist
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

    def _require_trial_store(self):
        if self.trial_store is None:
            raise RuntimeError(
                "No trial_store. An Experimenter made by Project.set_experimenter() / "
                "load_experimenter() gets the project's; a standalone one takes it "
                "as Experimenter(..., trial_store=...)."
            )
        return self.trial_store

    def _pending_folds(self, trial_name):
        return self._unbuilt_outers(
            self._require_trial_store().get_status(trial_name, self.name))

    def _unbuilt_outers(self, status):
        folds = self._folds
        open_outers = {o for o, i in folds if status.get((o, i)) != 'built'}
        return [f for f in folds if f[0] in open_outers]

    def _refusal(self, trial, pending, rows=None):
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
        if rows is None:
            rows = self.trial_store.get_hist(trial_name=trial.name, experimenter=self.name)
        if any(r['status'] == 'built' and not r['reproducible']
               and r['outer_idx'] not in open_outers for r in rows):
            return (
                f"Trial '{trial.name}' is partly finished, and a node or column it "
                f"reads has changed since. Its remaining folds would mix with "
                f"results from other conditions. Start it over with "
                f"remove_trial_result('{trial.name}'), or author it under a "
                f"new name."
            )
        return None

    def _trial_states(self):
        store = self._require_trial_store()
        history = {}
        for row in store.get_hist(experimenter=self.name):
            history.setdefault(row['trial_name'], []).append(row)
        states = {}
        for trial in store.list_trials():
            rows = history.get(trial.name, [])
            status = {(r['outer_idx'], r['inner_idx']): r['status'] for r in rows}
            pending = self._unbuilt_outers(status)
            if not pending:
                states[trial.name] = DONE
            elif self._refusal(trial, pending, rows) is not None:
                states[trial.name] = MISMATCHED
            elif 'error' in status.values():
                states[trial.name] = FAILED
            else:
                states[trial.name] = PARTIAL if rows else NOT_STARTED
        return states

    def _collect_gaps(self, trial, names):
        matched = [c.name for c in self.collectors.match(trial.get_spec(), list(names))]
        if not matched:
            return {}
        settled = {(r['collector_name'], r['outer_idx'], r['inner_idx'])
                   for r in self.collectors.hist.get_hist(node_name=trial.name)
                   if r['status'] in ('collected', 'empty')}
        unfinished = {o for o, _ in self._pending_folds(trial.name)}
        gaps = {}
        for o, n_inner in enumerate(self._fold_counts):
            if o in unfinished:
                continue
            missing = tuple(sorted(
                n for n in matched
                if any((n, o, i) not in settled for i in range(n_inner))))
            if missing:
                gaps[o] = missing
        return gaps


class ExperimenterRecords(ExperimenterQueries):

    def __init__(self, path, trial_store=None, datastore=None):
        self.path = Path(path)
        store = ExperimenterStore(path) if ExperimenterStore.stored_at(path) else None
        meta = store.fetch() if store is not None else None
        splitters = store.load_splitters() if store is not None else None
        if meta is None or splitters is None:
            raise KeyError(f"No experimenter saved at {path}")
        self.name = meta['name']
        self.title = meta['title']
        self.data_name = meta['data_name']
        self.data_version = meta['data_version']
        split_indices = splitters.pop('split_indices', None)
        if split_indices is not None:
            self._fold_counts = [len(inner_folds) for _, inner_folds in split_indices]
        self.splitters = splitters
        self.pipeline = store.load_pipeline() or Pipeline.empty()
        self.node_store = NodeStore(self.path / '__folds')
        self.trial_store = trial_store
        self._datastore = datastore

    @cached_property
    def _fold_counts(self):
        sp, sp_v = self.splitters['sp'], self.splitters['sp_v']
        try:
            return [1 if sp_v is None else sp_v.get_n_splits()] * sp.get_n_splits()
        except Exception as e:
            raise ValueError(
                f"Experimenter {self.name!r} was written by an earlier version of mllabs "
                f"without its folds, and its splitter cannot count them without the data "
                f"({e}). Create it again, or move it to a newer data version."
            ) from e

    @cached_property
    def collectors(self):
        return Collectors(self._collectors_path, datastore=self._datastore)

    @property
    def _collectors_path(self):
        return self.path / 'collectors'

    @cached_property
    def _collect_hist(self):
        return CollectHist(self._collectors_path)

    @cached_property
    def collector_store(self):
        return CollectorStore(self._collectors_path)

    def collector_locations(self):
        return {c.name: c.location(self._collectors_path) for c in self.collector_store.list_entities()}


class TrainerQueries:

    @property
    def pipeline_version(self):
        """The adopted Pipeline's version — always a frozen one, or ``None`` if unset.

        Read off :attr:`pipeline` rather than kept beside it, so there is no
        second copy to fall out of step with it.
        """
        return self.pipeline.version

    def stale_nodes(self, pipeline):
        """Pipeline nodes adopting *pipeline* would reset, sorted.

        The node half of what a version switch costs;
        :meth:`retiring_predictors` is the other. They are different kinds of
        loss and are worth asking for separately — a node comes back on the
        next :meth:`train`, a retired Predictor does not come back at all.

        Same traversal :meth:`set_pipeline` acts on, so this is a preview
        rather than a second opinion about it. The counterpart to
        ``Experimenter.stale_nodes``, which a Trainer had no equivalent of.

        Args:
            pipeline (Pipeline): The version being considered.

        Returns:
            list[str]: Node names, sorted.
        """
        require_built_pipeline(pipeline)
        if self.pipeline.is_empty:
            return []
        stale = pipeline.diff_from(self.pipeline)
        if not stale:
            return []
        affected, predictor_names = self._reach_of(sorted(stale))
        return sorted(affected - predictor_names)

    @property
    def predictors(self):
        """Every Predictor this Trainer has been asked to train.

        Read from ``predictor_defs`` rather than held as state: :meth:`train`
        registers what it is given, so this is what has actually been trained
        (or attempted) here, and it survives a reload for free.
        """
        return self.predictor_defs.list_predictors()

    @property
    def selected_nodes(self):
        """Pipeline nodes the registered Predictors read, topologically ordered."""
        return self._nodes_for(self.predictors)

    def predictor_names(self):
        return [p.name for p in self.predictors]

    def predictor_specs(self):
        """``{name: ProcessorSpec}`` for the registered Predictors."""
        return {p.name: p.get_spec() for p in self.predictors}

    def predictor_status(self, name):
        """Where *name* stands: ``init`` / ``trained`` / ``retired`` /
        ``error``, or ``None`` if it is not registered here."""
        return self.predictor_defs.get_status(name)

    def predictor_statuses(self):
        """``{name: status}`` for every registered Predictor."""
        return self.predictor_defs.list_status()

    def _nodes_for(self, predictors):
        """Pipeline nodes *predictors* need, topologically ordered.

        With no Predictors at all, every node is selected — training the whole
        preprocessing graph is still meaningful on its own.
        """
        if not predictors:
            return list(self.pipeline.topo_order())
        needed = set()
        for predictor in predictors:
            for dsl_string in predictor.edges.values():
                for name in referenced_nodes(dsl_string):
                    if name is not None and name not in needed:
                        needed.add(name)
                        self._collect_upstream(self.pipeline, name, needed)
        return [n for n in self.pipeline.topo_order() if n in needed]

    def _collect_upstream(self, pipeline, node_name, selected):
        spec = pipeline.get_node_spec(node_name)
        for dsl_string in spec.edges.values():
            for source_node in referenced_nodes(dsl_string):
                if source_node is not None and source_node not in selected:
                    selected.add(source_node)
                    self._collect_upstream(pipeline, source_node, selected)

    def _reach_of(self, nodes):
        """Everything dropping *nodes* would take with it.

        Returns ``(affected, predictor_names)``: the node and Predictor names
        the drop reaches, and the set of names among them that are Predictors
        rather than Pipeline nodes.

        Split out from the dropping so that asking and doing run the same
        traversal — :meth:`retiring_predictors` previews with it and
        :meth:`set_pipeline` acts on it, which is what keeps a preview from
        being a second opinion about the real thing.
        """
        pipeline = self.pipeline
        predictor_names = set(self.predictor_names())
        selected_set = set(self.selected_nodes) | predictor_names
        affected = set(n for n in nodes if n in selected_set)

        # Only Pipeline nodes have downstream nodes to cascade into; a
        # Predictor is a leaf and is not part of the pipeline graph at all.
        queue = [n for n in affected if n in pipeline.nodes]
        while queue:
            n = queue.pop(0)
            for downstream in pipeline.nodes[n].output_edges:
                if downstream in selected_set and downstream not in affected:
                    affected.add(downstream)
                    if downstream in pipeline.nodes:
                        queue.append(downstream)

        # A Predictor reading a dropped node cannot keep its own artifact:
        # the inputs that produced it are gone.
        node_reset = affected & set(self.selected_nodes)
        if node_reset:
            for predictor in self.predictors:
                if predictor.name in affected:
                    continue
                if predictor.node_names() & node_reset:
                    affected.add(predictor.name)

        return affected, predictor_names


class TrainerRecords(TrainerQueries):

    def __init__(self, path):
        self.path = Path(path)
        store = TrainerStore(path) if TrainerStore.stored_at(path) else None
        meta = store.fetch() if store is not None else None
        if meta is None:
            raise KeyError(f"No trainer saved at {path}")
        self.name = meta['name']
        self.data_name = meta['data_name']
        self.data_version = meta['data_version']
        split_indices = (store.load_splits() or {}).get('split_indices')
        self._folds = [(i, 0) for i in range(1 if split_indices is None else len(split_indices))]
        self.pipeline = store.load_pipeline() or Pipeline.empty()
        self.node_store = NodeStore(self.path)
        self.predictor_defs = PredictorStore(self.path / '__predictors')
