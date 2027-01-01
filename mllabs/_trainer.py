from pathlib import Path
import numpy as np

from ._code import CodeBundle, pin_definition, used_code
from ._data_wrapper import wrap, unwrap, DataWrapperProvider
from ._flow import TrainDataFlow
from ._store import NodeStore
from ._predictor_store import PredictorStore
from ._directory_store import TrainerStore
from ._trial import Trial
from ._records import BUILT, TrainerQueries, node_states
from ._edge_dsl import parse, eval_expr
from ._logger import resolve_logger
from ._lock import operation
from ._pipeline import Pipeline, data_edges_stale
from ._runner import Runner
from ._serialize import _obj_to_ref, serialize_value
from ._common import (as_names, check_name, note_unused_gpu, require_built_pipeline,
                      require_published_pipeline, resolve_common_status, unchanged_on_error)


class TrainFold:
    """Single split data flow for Trainer.

    Analogous to OuterFold for Experimenter — every split shares the same
    NodeStore (the Trainer's own, at its own base path, so it never collides
    with an Experimenter's even while both use natural split_idx/outer_idx
    values), told apart only by ``split_idx``.
    """

    def __init__(self, split_idx, store, data, train_idx, valid_idx=None, cache=None):
        self.split_idx = split_idx
        provider = DataWrapperProvider(data, train_idx, valid_idx=valid_idx)
        self.train_data_flows = [
            TrainDataFlow(
                store=store,
                data_source=provider,
                cache=cache,
                outer_idx=split_idx,
                inner_idx=0,
            )
        ]


class Trainer(TrainerQueries, Runner):
    """Runs cross-validation training on a subset of Pipeline nodes.

    No ``Project`` dependency, and nothing to inject but a ``datastore`` and a
    ``cache``: like :class:`~mllabs.Experimenter`, a Trainer owns its own store — here a
    :class:`~mllabs._directory_store.TrainerStore`, built from ``path`` — and
    everything needed to reopen it lives in that directory. ``Project``
    supplies the path and records the name in its index.

    Constructing is *creating*: it splits the data and writes fresh state, so
    pointing it at an existing directory starts that Trainer over rather than
    resuming it. :meth:`load_trainer` is how an existing one comes back, on
    exactly the splits it was trained with.

    Adopt a Pipeline with :meth:`set_pipeline` (never a constructor argument),
    and pass the Predictors to :meth:`train`. There is no separate "select"
    step: what you train is what you asked to train, and the Pipeline nodes
    those Predictors read are pulled in with them.

    Two artifact stores, not one. Pipeline nodes keep the Trainer's own base
    path; Predictors get their own directory underneath it. They are the same
    :class:`~mllabs._store.NodeStore` class — a Predictor's fitted model and
    per-split history are stored exactly like a node's — but separating them
    means a Predictor is told apart structurally rather than by which history
    table happened to record it, and it keeps the two ``__node_hist.db`` files
    from colliding. ``__predictors/`` also holds the
    :class:`~mllabs.PredictorStore` with the definitions themselves, so a
    reloaded Trainer comes back with its selection intact.

    The dataset is bound by name in *datastore* and pinned to *data_version*
    (latest at construction when omitted), both persisted, exactly as for
    :class:`~mllabs.Experimenter`.

    Attributes:
        name (str): Trainer name.
        pipeline (Pipeline): The adopted Pipeline, kept as this Trainer's own
            ``pipeline.pkl``. ``pipeline_version`` is persisted too, but only
            as provenance — it names the published version this copy was
            taken from.
        predictors (list[Predictor]): Everything :meth:`train` has been given,
            read from ``predictor_defs``.
        selected_nodes (list[str]): Pipeline nodes those Predictors read,
            topologically ordered. Derived, not stored.
        node_store (NodeStore): Artifacts + history for Pipeline nodes.
        predictor_store (NodeStore): Artifacts + history for Predictors.
        predictor_defs (PredictorStore): The Predictor definitions themselves.
        train_folds (list[TrainFold]): Per-split data flows and artifact stores.
    """

    STORE = TrainerStore

    def __init__(self, path, name, datastore, data, data_version=None, splitter=None,
                 splitter_params=None, cache=None, code=None):
        check_name(name, 'Trainer')
        self._set_up(path, name, datastore, data, data_version, splitter, splitter_params,
                     cache, code)
        self.pipeline = Pipeline.empty()
        self.train_folds = self._make_train_folds(self._make_splits(self.data))
        with self._lock.hold('create', f"Trainer {name!r}"):
            self._save()
            self._mark_changed()

    def _set_up(self, path, name, datastore, data, data_version, splitter, splitter_params,
                cache, code):
        self._bind(path, name, datastore, data, data_version, splitter_params, cache, code)
        self.splitter = splitter
        self.node_store = NodeStore(self.path)
        self.predictor_path = self.path / '__predictors'
        self.predictor_store = NodeStore(self.predictor_path)
        self.predictor_defs = PredictorStore(self.predictor_path)

    def _reopen(self):
        fresh = vars(Trainer.load_trainer(self.path, self.datastore, cache=self.cache,
                                          code=self.code))
        del fresh['_lock']
        self.__dict__.update(fresh)

    @staticmethod
    def load_trainer(path, datastore, cache=None, code=None):
        """Reopen the Trainer rooted at *path*.

        Everything comes out of that directory — meta and splits from its
        ``__trainer.db``, the Pipeline from its ``pipeline.pkl``, the
        Predictors from ``__predictors/``. The splits come back as the stored
        indices rather than being recomputed, so the folds are exactly the
        ones that were trained.

        Args:
            path: The Trainer's base directory.
            datastore (DataStore): Holds the dataset this Trainer is bound to;
                its name and pinned version come from the meta.
            cache (DataCache, optional): Shared LRU cache.
            code (CodeStore, optional): Needed if it uses code kept in its
                project (``project.<name>``).

        Returns:
            Trainer: The reopened Trainer.

        Raises:
            KeyError: If *path* holds no saved Trainer, or *datastore* no
                longer holds its pinned dataset version.
        """
        path = Path(path)
        store, meta = TrainerStore.open(path)
        splits = store.load_splits()

        trainer = object.__new__(Trainer)
        trainer._change_id = meta['change_id']
        trainer._set_up(path, meta['name'], datastore, meta['data_name'], meta['data_version'],
                        splits['splitter'], splits['splitter_params'], cache, code)
        trainer.pipeline = store.load_pipeline() or Pipeline.empty()
        trainer.train_folds = trainer._make_train_folds(splits['split_indices'])
        return trainer

    # ------------------------------------------------------------------
    # split / fold setup
    # ------------------------------------------------------------------

    def _make_splits(self, data):
        if self.splitter is None:
            return None
        split_params = {'X': unwrap(data)}
        for k, v in self.splitter_params.items():
            split_params[k] = unwrap(data.select_columns(v))
        return [
            (train_idx, valid_idx)
            for train_idx, valid_idx in self.splitter.split(**split_params)
        ]

    def _make_train_folds(self, split_indices):
        if split_indices is None:
            n_rows = self.data.get_shape()[0]
            full_idx = np.arange(n_rows)
            return [
                TrainFold(0, self.node_store, self.data, full_idx, valid_idx=None,
                          cache=self.cache)
            ]
        return [
            TrainFold(i, self.node_store, self.data, train_idx, valid_idx=valid_idx,
                      cache=self.cache)
            for i, (train_idx, valid_idx) in enumerate(split_indices)
        ]

    def get_n_splits(self):
        return len(self.train_folds)

    @property
    def _flows(self):
        return [fold.train_data_flows[0] for fold in self.train_folds]

    @property
    def _folds(self):
        return [(flow.outer_idx, 0) for flow in self._flows]

    # ------------------------------------------------------------------
    # node selection
    # ------------------------------------------------------------------

    @operation
    def set_pipeline(self, pipeline):
        """Adopt an already-loaded Pipeline. It must be a published version.

        Takes the Pipeline object directly rather than a version number —
        this class has no way to load one by version itself (see the class
        docstring); ``Project.set_trainer()`` resolves that before calling
        this. ``self.pipeline_version`` is read straight off *pipeline* (its
        ``.version``), never tracked separately.

        A draft is refused, and only a draft. What a Trainer produces is what
        gets deployed, so it has to be able to say what it was trained against,
        and a draft carries no number to say it with. *Which* published version
        is not this call's business: an older one answers that question as well
        as the newest, and training a Predictor evaluated against an older
        definition is exactly what adopting that version is for.

        The Pipeline is written to this Trainer's own ``pipeline.pkl``, which
        :meth:`load_trainer` reads back — reopening needs only this directory,
        never a Project.

        Which nodes are actually selected depends on the Predictors — pass
        them to :meth:`train`.

        Nodes the change reaches are reset (:meth:`stale_nodes`), and the next
        :meth:`train` makes them again. Predictors it reaches are removed —
        definition, models and history (:meth:`stale_predictors`): the inputs
        of their models are gone, so the same model cannot be made again. The
        other Predictors move onto the adopted version.

        The data is not checked here but by :meth:`train`, so that a Pipeline
        can be adopted before the data version it was written for.

        Args:
            pipeline (Pipeline): Already-built, already-published Pipeline.

        Raises:
            ValueError: If *pipeline* is a draft.
        """
        require_built_pipeline(pipeline)
        require_published_pipeline(pipeline)
        nodes, predictors = self._adoption_reach(pipeline)
        self._drop_artifacts(nodes, [])
        for name in predictors:
            self.remove_predictor(name)
        self.pipeline = pipeline
        self._store.save_pipeline(pipeline)
        self.save()
        self._restamp_predictors()
        return pipeline

    def _restamp_predictors(self):
        """Move the Predictors onto the version just adopted.

        What is left reads nodes defined identically in both versions, so it
        would train to the same model under the new one and naming it is
        accurate.

        The gate in :meth:`train` is not weakened by this, because it guards a
        different motion — a Predictor arriving from elsewhere, promoted from a
        Trial evaluated against some other version. That one is still refused,
        which is the case where training would ship something unmeasured.
        """
        for predictor in self.predictors:
            if predictor.pipeline_version != self.pipeline_version:
                predictor.pipeline_version = self.pipeline_version
                self.predictor_defs.register(predictor)

    def _has_pending(self, name):
        """Whether any split of *name* still needs training."""
        return any(self.predictor_store.status(name, i, 0) != 'built'
                   for i in range(len(self.train_folds)))

    def _has_built(self, name):
        return any(self.predictor_store.status(name, i, 0) == 'built'
                   for i in range(len(self.train_folds)))

    # ------------------------------------------------------------------
    # status
    # ------------------------------------------------------------------

    def _store_for(self, name):
        """Which of the two stores holds *name*'s artifacts."""
        return self.predictor_store if name in set(self.predictor_names()) else self.node_store

    def get_status(self, node_name):
        """Return the disk status of a node or Predictor across all splits.

        Returns ``'built'``, ``None`` (init, or errored — ``NodeStore`` only
        knows whether ``obj.pkl`` exists; see :meth:`get_node_error` for the
        error detail), or ``'inconsistent'`` if splits differ.
        """
        store = self._store_for(node_name)
        return resolve_common_status(
            store.status(node_name, fold.split_idx, 0)
            for fold in self.train_folds
        )

    def get_node_error(self, node_name):
        """Return the error dict for a node or Predictor in error state, or ``None``.

        Predictors are covered as well as Pipeline nodes: each store records
        its own history, so a failed Predictor leaves an ``'error'`` row in
        ``predictor_store`` the same way a failed node does in ``node_store``.
        """
        for r in self._store_for(node_name).get_hist(node_name=node_name):
            if r['status'] == 'error':
                return (r['info'] or {}).get('error')
        return None

    def _drop_artifacts(self, nodes, predictors):
        """Delete artifacts and recorded errors, and forget them in every flow."""
        for name in nodes:
            for flow in self._flows:
                flow.reset_node(name)
            self.node_store.remove_hist(node_name=name, status='error')
        for name in predictors:
            for flow in self._flows:
                self.predictor_store.reset_node(name, flow.outer_idx, 0)
                flow.node_objs.pop(name, None)
                flow._node_edges.pop(name, None)
            self.predictor_store.remove_hist(node_name=name, status='error')

        if self.cache is not None:
            self.cache.clear_nodes({*nodes, *predictors})

    @operation
    def reset_nodes(self, nodes):
        """Drop the artifacts of *nodes* so the next :meth:`train` rebuilds them.

        Nodes below them go too, and so does every Predictor that reads one.
        The Pipeline definition is untouched, so those Predictors keep their
        definition and go back to ``init`` — unlike a version switch
        (:meth:`set_pipeline`), which removes them.

        Args:
            nodes (str | list[str]): Node or Predictor names.

        Raises:
            KeyError: If a name is neither.
        """
        names = as_names(nodes)
        unknown = sorted(set(names) - set(self.pipeline.topo_order())
                         - set(self.predictor_names()))
        if unknown:
            raise KeyError(f"No nodes or Predictors named {unknown} on Trainer '{self.name}'")
        self._drop_artifacts(*self._reach_of(names))

    def data_stale(self, version=None):
        """What moving to *version* of the dataset would invalidate, without moving.

        Same rules as ``Experimenter.data_stale`` — splits, then nodes, from
        ``DataStore.since`` alone — with Predictors in place of Trials: a
        Predictor reading a stale node or a changed column is affected, along
        with everything :meth:`reset_nodes` would cascade to. Affected
        Predictors go back to ``init`` and are retrained by the next
        ``train()``: their definition still holds.

        Args:
            version (int, optional): Target version of this Trainer's dataset.
                ``None`` means the latest.

        Returns:
            dict: ``{'splits': bool, 'nodes': [...], 'predictors': [...]}``,
            names sorted. All empty when *version* is the current one.

        Raises:
            KeyError: No such version.
        """
        version = self.datastore.resolve_version(self.data_name, version)
        if version == self.data_version:
            return {'splits': False, 'nodes': [], 'predictors': []}
        splits, nodes, old, new = self._data_change(version)
        readers = {p.name for p in self.predictors
                   if splits or data_edges_stale(p.edges, nodes, old, new)}
        nodes, predictors = self._reach_of(nodes | readers)
        return {'splits': splits, 'nodes': sorted(nodes), 'predictors': sorted(predictors)}

    @operation
    def _move_data(self, version):
        plan = self.data_stale(version)
        if version == self.data_version:
            return plan
        data = wrap(self.datastore.get(self.data_name, version))
        self.pipeline.check_data_compatibility(data)

        split_indices = (self._make_splits(data) if plan['splits']
                         else self._current_split_indices())

        self._drop_artifacts(plan['nodes'], plan['predictors'])
        self.data_version = version
        self.data = data
        self.train_folds = self._make_train_folds(split_indices)
        self.save()
        return plan

    def _current_split_indices(self):
        if self.splitter is None:
            return None
        return [(f.data_source.train_idx, f.data_source.valid_idx) for f in self._flows]

    @operation
    def remove_predictor(self, name):
        """Erase *name* from this Trainer entirely — definition, artifacts,
        history.

        Raises:
            KeyError: If no such Predictor is registered here.
        """
        if self.predictor_defs.get_by_name(name) is None:
            raise KeyError(f"No Predictor named '{name}' on Trainer '{self.name}'")
        self._drop_artifacts([], [name])
        self.predictor_store.remove_hist(node_name=name)
        self.predictor_defs.remove(name)

    # ------------------------------------------------------------------
    # train
    # ------------------------------------------------------------------

    def _make_predictor_jobs(self, predictors):
        """One Job per (Predictor, split) still needing training.

        A Trainer has a single flow per split, so the fold coordinate is
        ``(split_idx, 0)`` — the same shape the Experimenter uses. The flow
        passed to the Job is still the node flow: that is what feeds the
        Predictor its inputs. Only the artifacts land elsewhere, via the
        store the executor is handed.

        A split is skipped only if its artifact is already built — the same
        disk-based test :meth:`_make_node_jobs` uses. :meth:`train` has
        already refused a definition other than the one that built it.
        """
        from ._executor import Job
        from .adapter import needs_gpu

        jobs = []
        for predictor in predictors:
            name = predictor.name
            spec = predictor.get_spec()
            need_gpu = needs_gpu(spec)
            jobs.extend(Job(name, spec, flow.outer_idx, 0, flow, need_gpu=need_gpu)
                        for flow in self._flows
                        if self.predictor_store.status(name, flow.outer_idx, 0) != 'built')
        return jobs

    @operation
    def train(self, predictors=None, n_jobs=1, gpu_id_list=None, logger=None):
        """Train *predictors* and the Pipeline nodes they read, across all splits.

        Nodes go first (topological order), then the Predictors. Only what is
        not already built on disk is run, so calling this again after adding a
        Predictor trains just that one — nothing already trained is discarded.
        Node staleness is settled when a Pipeline is adopted
        (:meth:`set_pipeline`), which does reset what it invalidates.

        The Predictors are registered in ``predictor_defs``, which is what
        :attr:`predictors`, :meth:`process` and :meth:`to_inferencer` read, and
        what a reopened Trainer comes back with. Registering is an upsert: a
        Predictor trained by an earlier call keeps its definition and its
        artifacts.

        **Each one has to be defined against the version this Trainer
        adopted.** One promoted from a Trial carries the version its candidate
        was evaluated on, so training it elsewhere would ship something that
        was never measured; adopt that version instead, since every published
        version is adoptable. One authored here with no version gets this
        Trainer's — the version it is being defined against is the one in
        front of it, and this Trainer knows that without a registry to ask.

        Args:
            predictors (list[Predictor], optional): What to train. A
                :class:`~mllabs.Trial` is rejected — promote it explicitly with
                ``Predictor.from_trial(trial, experimenter=...)`` so where it
                came from is recorded rather than guessed. Omit to train the
                Pipeline nodes alone (or to resume the already-registered
                Predictors, which are used when this is ``None``).
            n_jobs (int): Number of parallel workers. Default 1 (sequential).
            gpu_id_list (list, optional): GPU IDs for GPU-enabled nodes.
            logger: Logger instance. Default: shared ``DefaultLogger.get_instance()``.

        Raises:
            TypeError: If *predictors* holds a :class:`~mllabs.Trial`.
            ValueError: If a Predictor is defined against a different Pipeline
                version than the adopted one, or has a trained split under its
                name from a different definition. Nothing is registered then,
                and the given Predictors stay as they were.
        """
        from ._tracker import LoggerExecuteTracker, NodeInfoTracker

        logger = resolve_logger(logger)
        pipeline = self.pipeline
        pipeline.check_data_compatibility(self.data)

        predictors = self.predictors if predictors is None else list(predictors)
        with unchanged_on_error(predictors):
            predictors = self._checked(predictors)
            nodes = self._nodes_for(predictors)
        self.predictor_defs.register_all(predictors)

        node_jobs = self._make_node_jobs(nodes, gpu_id_list)
        predictor_jobs = self._make_predictor_jobs(predictors)

        if not node_jobs and not predictor_jobs:
            logger.info("No nodes to train")
            return

        note_unused_gpu(node_jobs + predictor_jobs, gpu_id_list, logger)
        total = len(node_jobs) + len(predictor_jobs)
        n_jobs = min(n_jobs, total)
        base_tracker = LoggerExecuteTracker(total, n_jobs, logger)
        # Each store records its own history, so the two kinds of job get a
        # tracker apiece — same class, different store.
        node_tracker = NodeInfoTracker(base_tracker, self.node_store, self.pipeline_version,
                                       data_version=self.data_version)
        predictor_tracker = NodeInfoTracker(base_tracker, self.predictor_store,
                                            self.pipeline_version, data_version=self.data_version)
        error_nodes = set()
        try:
            if node_jobs:
                errors = self._run_jobs(node_jobs, self.node_store, node_tracker, n_jobs,
                                        gpu_id_list=gpu_id_list, chained=True)
                error_nodes.update(n for _, _, n in errors)

            if predictor_jobs:
                # A Predictor is a leaf: it reads the node flow but nothing
                # reads it, so these run unchained — no dependency gate, since
                # a Predictor whose node never built must surface as a prep
                # error rather than vanish. Its artifact goes to
                # predictor_store, which the node flow's lazy load never
                # reaches. No Collectors either, a Trainer isn't an
                # Experimenter.
                errors = self._run_jobs(predictor_jobs, self.predictor_store, predictor_tracker,
                                        n_jobs, log_name='predictor', gpu_id_list=gpu_id_list)
                error_nodes.update(n for _, _, n in errors)
        finally:
            base_tracker.close()

        target_all = sorted({j.name for j in node_jobs}) + sorted({j.name for j in predictor_jobs})
        n_ok = len(target_all) - len(error_nodes)
        if error_nodes:
            logger.info(
                f"Train complete: {n_ok}/{len(target_all)} node(s), "
                f"{len(error_nodes)} error(s): {sorted(error_nodes)}"
            )
        else:
            logger.info(f"Train complete: {len(target_all)} node(s)")

    def _checked(self, predictors):
        by_name = {}
        for p in predictors:
            if isinstance(p, Trial):
                raise TypeError(
                    f"train() got a Trial ({p.name!r}); promote it with "
                    f"Predictor.from_trial(trial, experimenter=...) first"
                )
            pin_definition(p, self.code)
            if by_name.setdefault(p.name, p).get_spec() != p.get_spec():
                raise ValueError(
                    f"train() got two different definitions named "
                    f"'{p.name}'. Give one of them another name."
                )
            stored = self.predictor_defs.get_by_name(p.name)
            if (stored is not None and self._has_built(p.name)
                    and stored.get_spec() != p.get_spec()):
                raise ValueError(
                    f"Predictor '{p.name}' is already trained from a "
                    f"different definition. Give the new one another name, "
                    f"or drop the trained model with "
                    f"reset_nodes(['{p.name}']) first."
                )
            if p.pipeline_version is None:
                p.pipeline_version = self.pipeline_version
            # Only what would actually be trained: with every split built the
            # version is a record of what produced it, not a claim about what
            # is about to run.
            if p.pipeline_version != self.pipeline_version and self._has_pending(p.name):
                raise ValueError(
                    f"Predictor '{p.name}' is defined against pipeline version "
                    f"{p.pipeline_version}, and this Trainer has adopted "
                    f"version {self.pipeline_version}. Training it here would "
                    f"ship a definition that was never evaluated — adopt that "
                    f"version with set_pipeline(project.load_pipeline("
                    f"{p.pipeline_version!r}))."
                )
        return list(by_name.values())

    # ------------------------------------------------------------------
    # process
    # ------------------------------------------------------------------

    def process(self, data, v=None):
        """Apply trained processors to new data, yielding one result per split.

        Args:
            data: Input dataset.
            v: Output column filter applied to Predictor outputs.

        Yields:
            DataFrame: Concatenated Predictor outputs for each split.

        Raises:
            RuntimeError: If a registered Predictor, or a node one reads, is
                not built in every split.
        """
        self._require_trained()
        return self._process(wrap(data), v)

    def _require_trained(self):
        unbuilt = [n for store, names in ((self.node_store, self.selected_nodes),
                                          (self.predictor_store, self.predictor_names()))
                   for n, (state, _) in node_states(store, names, self._folds).items()
                   if state != BUILT]
        if unbuilt:
            raise RuntimeError(
                f"{unbuilt} are not built in every split. Run train() first, or take a "
                f"Predictor out with remove_predictor().")

    def _process(self, data, v):
        predictor_edges = {p.name: p.edges for p in self.predictors}
        for fold in self.train_folds:
            flow = fold.train_data_flows[0]
            outputs = []
            memo = {}
            for name in predictor_edges:
                if name not in flow.node_objs:
                    # A Predictor's model is in a store of its own, so the
                    # flow's own lazy load would never find it — put it in
                    # node_objs directly, which is consulted before the store.
                    flow.node_objs[name] = self.predictor_store.get_obj(
                        name, fold.split_idx, 0)
                # _resolve needs the edges too, and neither the artifact nor
                # this flow's history carries a Predictor's — the definition
                # is the source of truth for them.
                flow._node_edges[name] = predictor_edges[name]
                output = flow._resolve(data, name, memo)
                if output is None:
                    continue
                if v is not None:
                    cols = eval_expr(parse(v), output, processor=flow.node_objs[name])
                    output = output.select_columns(cols)
                outputs.append(output)
            if not outputs:
                continue
            if len(outputs) == 1:
                yield outputs[0]
            else:
                yield type(outputs[0]).concat(outputs, axis=1)

    # ------------------------------------------------------------------
    # to_inferencer
    # ------------------------------------------------------------------

    def _trainer_spec(self):
        return {
            'name': self.name,
            'pipeline_version': self.pipeline_version,
            'data_name': self.data_name,
            'data_version': self.data_version,
            'n_splits': self.get_n_splits(),
            'splitter': None if self.splitter is None else _obj_to_ref(type(self.splitter)),
            'splitter_params': serialize_value(self.splitter_params),
        }

    def to_inferencer(self, v=None):
        """Export trained processors to a standalone :class:`~mllabs.Inferencer`.

        All selected nodes must be in ``built`` state. The Inferencer is stamped
        with :meth:`_trainer_spec` so the deployed pickle can say where it came
        from without holding a Trainer.

        Args:
            v: Output column filter passed to the Inferencer.

        Returns:
            Inferencer: Independent inferencer ready for deployment.

        Raises:
            RuntimeError: If any selected node is not built.
        """
        from ._inferencer import Inferencer
        self._require_trained()
        nodes, predictors = self.selected_nodes, self.predictor_names()
        node_objs = {
            name: [store.get_obj(name, *fold) for fold in self._folds]
            for store, names in ((self.node_store, nodes), (self.predictor_store, predictors))
            for name in names
        }

        node_specs = {n: self.pipeline.get_node_spec(n) for n in nodes}
        node_specs.update(self.predictor_specs())
        return Inferencer(node_specs, nodes, predictors, self.get_n_splits(), node_objs, v=v,
                          trainer_spec=self._trainer_spec(),
                          code=CodeBundle.of(set().union(*(
                              used_code(s.processor, s.adapter, s.params)
                              for s in node_specs.values()))))

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------

    @operation
    def save(self):
        """Persist meta and splits. Artifacts and Predictors save themselves."""
        self._save()

    def _save(self):
        self._store.save({
            'name': self.name,
            'data_name': self.data_name,
            'data_version': self.data_version,
            'pipeline_version': self.pipeline_version,
        }, {
            'splitter': self.splitter,
            'splitter_params': self.splitter_params,
            'split_indices': self._current_split_indices(),
        })
