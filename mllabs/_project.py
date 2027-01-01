"""Project — owns the directory layout and ties the pieces together.

The components (PipelineBuilder, Experimenter, Trainer, Collectors, TrialStore)
each take a path and know nothing about each other. A Project hands out those
paths from one root, holds what is project-wide — the datasets, the pipeline,
the Trial store — and keeps what it manages so the same name gives back the
same object.

Components still work standalone — a Project is a convenience over them, not a
requirement.
"""
import re
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from ._cache import DataCache
from ._code import (CodeStore, pin_definition, pin_params, pin_spec, project_imports,
                    used_code)
from ._data_store import DataStore
from ._data_wrapper import wrap
from ._predictor import Predictor
from ._predictor_store import ERROR, INIT, RETIRED, TRAINED
from ._trial import Trial, TrialGroup, resolve_trial_grp
from ._trial_store import TrialStore
from ._project_store import ProjectStore
from ._common import error_payload
from ._content import Content
from ._artifacts import Artifacts
from ._findings import Findings
from ._issues import LOCK_WAIT, Issues, _format, _parse_head
from ._lock import OperationLock, removing
from ._probes import Probes
from ._refs import ProjectRefs
from ._records import (DONE, FAILED, MISMATCHED, NOT_STARTED, PARTIAL, TRIAL_STATES,
                       ExperimenterRecords, TrainerRecords)
from .analysis import ProjectAnalysis


class Project:
    """Root of a project directory.

    Layout::

        {path}/
          project.db          ProjectStore — what this project manages
          trials.db           TrialStore (definitions + execution history)
          data/               DataStore — named, versioned datasets
          pipeline/           pipeline.db — the working copy, which is the
                               builder itself and never a version — plus
                               v{n}.pkl and v{n}_builder.db per published one
          exp/{name}/         Experimenter — its own store, Pipeline copy,
                               NodeStore and Collectors, all self-contained
          trainers/{name}/    Trainer (same, own NodeStore)
          inferencers/{name}/ saved Inferencers

    Project holds what is project-wide — the datasets, the pipelines, the
    TrialStore, the shared cache — and keeps the components it hands out, so
    asking for the same name twice gives the same object rather than a second
    one over the same directory. Everything about an individual Experimenter or
    Trainer — its splitters, the Pipeline it adopted, the dataset name and
    version it is bound to, its node artifacts and history, its Collectors —
    still belongs to its own directory, so it can be reopened with nothing but
    the :class:`~mllabs.DataStore` holding its data.

    There is no ``save()``. Each component writes through as it changes, and a
    second place to persist from would be a second source of truth.

    Args:
        path (str | Path): Project root. Created if missing.
        cache_maxsize (int): Node-output cache size in bytes, shared by every
            Experimenter/Trainer in the project. Default 4 GB.
    """

    def __init__(self, path, cache_maxsize=4 * 1024 ** 3):
        self.path = Path(path)
        self.cache_maxsize = cache_maxsize
        self.cache = DataCache(maxsize=cache_maxsize)
        self.path.mkdir(parents=True, exist_ok=True)
        self.trials = TrialStore(self.path)
        self.store = ProjectStore(self.path)
        self.datasets = DataStore(self.path / 'data')
        self.code = CodeStore(self.path / 'code')
        self.analysis = ProjectAnalysis(self)
        self.issues = Issues(self)
        self.findings = Findings(self)
        self.content = Content(self)
        self.probes = Probes(self)
        self.artifacts = Artifacts(self)
        self._pipeline = None
        self._experimenters = {}
        self._trainers = {}
        self._seed_base_version()

    def _about(self):
        path = self.path / 'project.md'
        meta, text = _parse_head(path.read_text(encoding='utf-8')) if path.is_file() else ({}, '')
        return str(meta.get('title') or ''), text

    @property
    def title(self):
        return self._about()[0]

    @property
    def description(self):
        return self._about()[1]

    def describe(self, title=None, description=None):
        if title is None and description is None:
            raise ValueError("Nothing to write: give a title or a description")
        if title is not None and (not isinstance(title, str) or not title.strip() or '\n' in title.strip()):
            raise ValueError("The title of a project has to be one line of text")
        if description is not None and not isinstance(description, str):
            raise ValueError("The description of a project has to be a string")
        with OperationLock(self.path).hold('describe', 'project', wait=LOCK_WAIT):
            old_title, old_text = self._about()
            path = self.path / 'project.md'
            tmp = path.with_name('project.md.tmp')
            tmp.write_text(_format({'title': old_title if title is None else title.strip()},
                                   old_text if description is None else description.strip()),
                           encoding='utf-8')
            tmp.replace(path)

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------

    def data_bindings(self):
        """``{(kind, name): (dataset, version)}`` for every managed run and
        every Collector of a managed Experimenter that reads a dataset.

        *kind* is ``'experimenter'``, ``'trainer'`` or ``'collector'``; a
        collector's *name* is ``(experimenter, collector)``. Read from meta and
        definition rows, so nothing is opened and no data is loaded.
        """
        from ._experimenter_store import ExperimenterStore
        from ._trainer_store import TrainerStore
        from .collector import Collectors
        out = {}
        for kind, names, path_of, store_cls in (
                ('experimenter', self.list_experimenters(), self.exp_path, ExperimenterStore),
                ('trainer', self.list_trainers(), self.trainer_path, TrainerStore)):
            for name in names:
                meta = store_cls(path_of(name)).fetch()
                if meta is not None:
                    out[(kind, name)] = (meta['data_name'], meta['data_version'])
        for exp_name in self.list_experimenters():
            bindings = Collectors.stored_data_bindings(self.exp_path(exp_name) / 'collectors')
            for c_name, bound in bindings.items():
                out[('collector', (exp_name, c_name))] = bound
        return out

    def remove_data_version(self, name, version):
        """Delete one version of dataset *name*.

        Refused for the latest (see :meth:`DataStore.remove_version`) and for
        any version an Experimenter/Trainer this project manages is bound to
        — removing it would leave that run unable to reopen.

        Raises:
            ValueError: If the version is the latest, or is bound.
            KeyError: If there is no such version.
        """
        users = [f'{kind} {run!r}'
                 for (kind, run), bound in self.data_bindings().items()
                 if bound == (name, version)]
        if users:
            raise ValueError(
                f"Version {version} of dataset {name!r} is bound by "
                f"{', '.join(users)}"
            )
        self.datasets.remove_version(name, version)

    # ------------------------------------------------------------------
    # code
    # ------------------------------------------------------------------

    def code_uses(self, name=None, version=None):
        if name is not None:
            self.code.get(name, version)
        latest = {c['name']: c['version'] for c in self.code.list()}
        return [{'code': n, 'version': v, 'latest': v == latest[n], 'kind': kind, 'name': user}
                for kind, user, used in self._code_users() for n, v in sorted(used)
                if n in latest and name in (None, n) and version in (None, v)]

    def _code_users(self):
        from ._experimenter_store import ExperimenterStore
        from ._predictor_store import PredictorStore
        from ._trainer_store import TrainerStore
        from .collector import CollectorStore

        def of(d):
            return used_code((d.processor, d.adapter, d.params))

        for kind, held in (('grp', self.pipeline.grps), ('node', self.pipeline.nodes)):
            for name, d in held.items():
                if name is not None:
                    yield kind, name, of(d)
        for row in self.list_pipeline_versions():
            yield 'pipeline', row['version'], used_code(Path(row['path']).read_bytes())
        for grp in self.trials.list_grps():
            yield 'trial_grp', grp.name, of(grp)
        for trial in self.trials.list_trials():
            yield 'trial', trial.name, of(trial)
        for kind, names, sub, store_cls in (
                ('experimenter', self.list_experimenters(), 'exp', ExperimenterStore),
                ('trainer', self.list_trainers(), 'trainers', TrainerStore)):
            for name in names:
                path = self.path / sub / name
                pipeline = path / 'pipeline.pkl'
                yield kind, name, used_code(
                    store_cls(path).splitters_blob(),
                    pipeline.read_bytes() if pipeline.is_file() else None)
        for name in self.list_experimenters():
            store = CollectorStore(self.path / 'exp' / name / 'collectors')
            for e in store.list_entities():
                yield 'collector', (name, e.name), used_code(
                    e.collector, e.connector, store.get_params(e.name))
        for name in self.list_trainers():
            for p in PredictorStore(self.path / 'trainers' / name / '__predictors').list_predictors():
                yield 'predictor', (name, p.name), of(p)
        for probe in self.probes._records():
            yield 'probe', (probe.name, probe.number), project_imports(probe.code)
        for c in self.code.list():
            for v in c['versions']:
                yield 'code', (c['name'], v), project_imports(self.code.get(c['name'], v))

    def update_code(self, names=None, dry_run=False):
        names = self.code.names() if names is None else [names] if isinstance(names, str) else list(names)
        for name in names:
            self.code.latest(name)
        moved = self.pipeline._move_code(names, dry_run)
        moved['trial_grps'] = []
        for g in self.trials.list_grps():
            new = {'processor': pin_spec(g.processor, self.code, names),
                   'adapter': pin_spec(g.adapter, self.code, names),
                   'params': pin_params(g.params, self.code, names)}
            if any(getattr(g, k) != v for k, v in new.items()):
                moved['trial_grps'].append(g.name)
                if not dry_run:
                    self.set_trial_grp(g.name, edges=g.edges, method=g.method, parent=g.parent,
                                       desc=g.desc, **new)
        return moved

    def remove_code_version(self, name, version):
        users = [f"{u['kind']} {u['name']!r}" for u in self.code_uses(name, version)]
        if users:
            raise ValueError(f"Version {version} of code {name!r} is used by {', '.join(users)}")
        self.code.remove_version(name, version)

    # ------------------------------------------------------------------
    # paths
    # ------------------------------------------------------------------

    @property
    def pipeline_path(self):
        p = self.path / 'pipeline'
        p.mkdir(parents=True, exist_ok=True)
        return p

    def exp_path(self, name):
        return self._sub('exp', name)

    def trainer_path(self, name):
        return self._sub('trainers', name)

    def _sub(self, kind, name):
        p = self.path / kind / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------
    # components
    # ------------------------------------------------------------------

    @property
    def pipeline(self):
        """This project's :class:`~mllabs.PipelineBuilder` — the working copy.

        One per project. The builder *is* the ``open`` version: it is the only
        editable state there is, and building it publishes whatever it currently
        says (see :meth:`PipelineBuilder.build`). Asking twice gives the same
        object.
        """
        if self._pipeline is None:
            from ._pipeline import PipelineBuilder
            self._pipeline = PipelineBuilder(path=self.pipeline_path, name='pipeline',
                                             code=self.code)
        return self._pipeline

    @property
    def experimenters(self):
        """This project's Experimenters, by name.

        The objects, opened on demand — each reads its own pinned dataset
        version from :attr:`datasets`. :meth:`list_experimenters` answers the
        cheaper question of which names this project manages.

        Only names not already held are opened, so one added through
        :meth:`set_experimenter` comes back as the very object that call
        returned. Two live Experimenters over one directory would each hold
        their own Collectors and node caches, and a change through one would be
        invisible to the other.
        """
        return self._hold(self._experimenters, self.list_experimenters(),
                          self._open_experimenter)

    @property
    def trainers(self):
        """This project's Trainers, by name. Opened like :attr:`experimenters`."""
        return self._hold(self._trainers, self.list_trainers(), self._open_trainer)

    def _hold(self, held, names, open_one):
        for name in set(held) - set(names):
            del held[name]
        for name in names:
            if name not in held:
                held[name] = open_one(name)
        return held

    def _experimenter_records(self, name):
        if name not in self.list_experimenters():
            raise KeyError(name)
        return ExperimenterRecords(self.exp_path(name), self.trials, self.datasets)

    def _trainer_records(self, name):
        if name not in self.list_trainers():
            raise KeyError(name)
        return TrainerRecords(self.trainer_path(name))

    def _current_experimenter(self, name):
        return self._current(name, self.list_experimenters(), self._experimenters,
                             self._open_experimenter)

    def _current_trainer(self, name):
        return self._current(name, self.list_trainers(), self._trainers, self._open_trainer)

    def _current(self, name, names, held, open_one):
        if name not in names:
            raise KeyError(name)
        run = held.get(name)
        if run is None:
            run = held[name] = open_one(name)
        return run if run._is_current() else open_one(name)

    @contextmanager
    def _operate_on(self, operation, runs):
        with ExitStack() as stack:
            for run in runs:
                stack.enter_context(run._operation(operation))
            yield

    @staticmethod
    def _run(run, operation, os_log, *args, logger=None, **kwargs):
        with run._operation(operation, logger), run.os_log() if os_log else nullcontext():
            return getattr(run, operation)(*args, logger=logger, **kwargs)

    def set_experimenter(self, name, data, data_version=None, pipeline_version=None,
                         exist='error', **kwargs):
        """Get-or-create the Experimenter named *name*, under ``{project}/exp/{name}``.

        Constructing an Experimenter splits the data afresh and resets its
        provenance, which over an existing one is damage rather than a
        reopen — so that only happens when *exist* asks for it.

        Its name is its identity: it is both the directory and the key used in
        :class:`~mllabs.TrialStore` history.

        Args:
            name (str): Experimenter name.
            data (str): Dataset name in :attr:`datasets` it runs on — fixed
                for its life.
            data_version (int, optional): Version to pin. Omitted, the latest.
            pipeline_version (int, optional): Version for it to adopt.
                Omitted, it adopts the published one — version 0, the empty
                Pipeline, until something has been built. Adopting an
                unpublished edit is a separate act: build it first.
            exist (str): What to do if *name* is already taken (managed by
                this project, or the directory is otherwise occupied).
                ``'error'`` (default) raises, matching the old add-only
                behavior. ``'skip'`` returns the existing Experimenter
                unexamined — same as :attr:`experimenters`\\ ``[name]``, just
                inline. ``'replace'`` drops it (:meth:`remove_experimenter`,
                or the bare directory if this project never indexed it) and
                builds fresh, unconditionally — there is no ``'diff'`` mode,
                because splits/provenance are too costly to recompute just to
                find out nothing changed.
            **kwargs: Passed to :class:`~mllabs.Experimenter` (``sp``, ``sp_v``,
                ``splitter_params``, ``title``, ...).

        Raises:
            ValueError: If *exist* is ``'error'`` (the default) and this
                project already manages *name*, or something else already
                occupies its directory; or if *exist* is ``'skip'`` and the
                directory is occupied but not managed by this project
                (there is no "existing" object to hand back); or if *exist*
                is none of ``'error'``/``'skip'``/``'replace'``.
        """
        from ._experimenter import Experimenter
        from ._experimenter_store import ExperimenterStore
        managed = self.list_experimenters()
        path = self.path / 'exp' / name
        if name in managed or ExperimenterStore.stored_at(path):
            if exist == 'error':
                self._require_free('Experimenter', name, managed, 'exp',
                                   ExperimenterStore.stored_at, 'experimenters')
            elif exist == 'skip':
                if name in managed:
                    return self.experimenters[name]
                raise ValueError(
                    f"Experimenter {name!r} is not in this project, but {path} "
                    f"already holds one. Remove it first, or use exist='replace'."
                )
            elif exist == 'replace':
                if name in managed:
                    self.remove_experimenter(name)
                else:
                    with removing(path, f'Experimenter {name!r}'):
                        pass
            else:
                raise ValueError(f'Unknown exist mode: {exist!r}')
        exp = Experimenter(
            self.exp_path(name), name, self.datasets, data, data_version=data_version,
            cache=self.cache, trial_store=self.trials, code=self.code, **kwargs,
        )
        exp.set_pipeline(self.load_pipeline(pipeline_version))
        self.store.register_experimenter(name)
        self._experimenters[name] = exp
        return exp

    def set_trainer(self, name, data, data_version=None, pipeline_version=None,
                    exist='error', **kwargs):
        """Get-or-create the Trainer named *name*, under ``{project}/trainers/{name}``.

        Same shape as :meth:`set_experimenter`, and the same rules for
        *data*/*data_version* and *exist* — *pipeline_version* defaults the
        same way too — the latest published version. Any published version is
        adoptable, and this never hands over a draft, which is the one thing
        ``set_pipeline`` refuses.
        """
        from ._trainer import Trainer
        from ._trainer_store import TrainerStore
        managed = self.list_trainers()
        path = self.path / 'trainers' / name
        if name in managed or TrainerStore.stored_at(path):
            if exist == 'error':
                self._require_free('Trainer', name, managed, 'trainers',
                                   TrainerStore.stored_at, 'trainers')
            elif exist == 'skip':
                if name in managed:
                    return self.trainers[name]
                raise ValueError(
                    f"Trainer {name!r} is not in this project, but {path} "
                    f"already holds one. Remove it first, or use exist='replace'."
                )
            elif exist == 'replace':
                if name in managed:
                    self.remove_trainer(name)
                else:
                    with removing(path, f'Trainer {name!r}'):
                        pass
            else:
                raise ValueError(f'Unknown exist mode: {exist!r}')
        trainer = Trainer(
            self.trainer_path(name), name, self.datasets, data, data_version=data_version,
            cache=self.cache, code=self.code, **kwargs,
        )
        trainer.set_pipeline(self.load_pipeline(pipeline_version))
        self.store.register_trainer(name)
        self._trainers[name] = trainer
        return trainer

    def remove_experimenter(self, name):
        """Delete the Experimenter named *name* — its directory, and its Trial history.

        The history goes because the name is what keys it. Left behind, it would
        attach to whatever is added under that name next, and ``exp()`` would
        skip folds it had never actually run — the silent kind of wrong. Trial
        *definitions* are untouched: those belong to the project.

        Raises:
            KeyError: If this project manages no Experimenter named *name*.
        """
        self._require_managed('Experimenter', name, self.list_experimenters())
        with removing(self.path / 'exp' / name, f'Experimenter {name!r}'):
            self.store.remove_experimenter(name)
            self.trials.remove_hist(experimenter=name)
        self._experimenters.pop(name, None)

    def remove_trainer(self, name):
        """Delete the Trainer named *name* — its directory, Predictors included.

        Nothing outside it to clean up: a Trainer's history lives in its own
        stores rather than in a project-wide one.

        Raises:
            KeyError: If this project manages no Trainer named *name*.
        """
        self._require_managed('Trainer', name, self.list_trainers())
        with removing(self.path / 'trainers' / name, f'Trainer {name!r}'):
            self.store.remove_trainer(name)
        self._trainers.pop(name, None)

    def list_experimenters(self):
        """Names of every Experimenter this project manages."""
        return self.store.list_experimenters()

    def list_trainers(self):
        """Names of every Trainer this project manages."""
        return self.store.list_trainers()

    def set_vars(self, name, columns):
        if isinstance(columns, str):
            raise TypeError(f"set_vars({name!r}) takes a list of column names, not a string")
        columns = list(dict.fromkeys(columns))
        if not columns:
            raise ValueError(f"set_vars({name!r}) got no columns")
        unusable = [c for c in columns if not isinstance(c, str) or not re.fullmatch(r'[^\s,}]+', c)]
        if unusable:
            raise ValueError(
                f"set_vars({name!r}): {unusable} cannot be written in edges. A column name "
                f"is a string without spaces, ',' or '}}'."
            )
        schema = self.pipeline.datasource.schema
        unknown = [c for c in columns if c not in schema] if schema else []
        if unknown:
            raise ValueError(f"set_vars({name!r}): {unknown} not in the DataSource schema")
        self.store.set_vars(name, columns)

    def vars(self, *names):
        if not names:
            raise TypeError("vars() needs at least one name; list_vars() shows them all")
        stored = self.store.list_vars()
        unknown = [n for n in names if n not in stored]
        if unknown:
            raise KeyError(f"No vars named {unknown}. Defined: {list(stored)}")
        return '{' + ', '.join(dict.fromkeys(c for n in names for c in stored[n])) + '}'

    def list_vars(self):
        return self.store.list_vars()

    def remove_vars(self, name):
        self.store.remove_vars(name)

    def _require_free(self, kind, name, managed, sub, stored_at, attr):
        # Two different questions. The index says what this project manages;
        # the directory says whether the spot is physically taken — by something
        # built outside this project, say. Either is a refusal, but they are not
        # the same fact and should not read as if they were.
        if name in managed:
            raise ValueError(
                f'{kind} {name!r} already exists in this project. Reach for it '
                f'through project.{attr}[{name!r}], or remove it first.'
            )
        path = self.path / sub / name
        if stored_at(path):
            raise ValueError(
                f'{kind} {name!r} is not in this project, but {path} already '
                f'holds one. Constructing over it would restart it.'
            )

    def _require_managed(self, kind, name, managed):
        if name not in managed:
            raise KeyError(f'No {kind} named {name!r} in this project')

    def _open_experimenter(self, name):
        from ._experimenter import Experimenter
        return Experimenter.load_experimenter(
            self.exp_path(name), self.datasets,
            cache=self.cache, trial_store=self.trials, code=self.code,
        )

    def _open_trainer(self, name):
        from ._trainer import Trainer
        return Trainer.load_trainer(
            self.trainer_path(name), self.datasets,
            cache=self.cache, code=self.code,
        )

    def set_trial(self, trial):
        """Add or update one Trial definition. Returns its name if anything changed.

        Authoring a Trial is a project-level act, separate from running one.
        Registration used to be a side effect of ``Experimenter.exp()``, which
        meant a Trial could not enter the project without being executed, and
        that one Experimenter could redefine a name another had already used.

        A name that has already succeeded somewhere is frozen. The
        history is keyed by name, and a Trial leaves no artifact, so a
        redefinition would silently attach the old results to a definition
        that never produced them — the rows would look like one Trial's record
        and be two. Changing such a Trial means either a new name, or
        :meth:`remove_trial` to give up the results with it.

        **The version is stamped here.** A Trial with no ``pipeline_version``
        gets the latest published one, this being the only place that both
        knows the registry and owns the definition. Pass one explicitly to
        author against an older version; it has to exist, since a number no
        version answers to would be refused by every Experimenter with nothing
        to say why.

        Stamping interacts with the freeze on purpose: after the pipeline moves
        on, re-registering a name that already succeeded is a changed
        definition, so it raises instead of quietly re-pointing results at a
        version that did not produce them. Give it a new name.

        Args:
            trial (Trial): Definition to store.

        Returns:
            str | None: *trial*'s name if it was added or changed, ``None`` if
            the stored definition already matched — so the return value is the
            work list for the next ``exp()``.

        Raises:
            ValueError: If the name has a ``'built'`` fold in
                ``experiment_hist`` and the definition differs from the
                stored one, or if *trial* names a version this project has
                never published.
        """
        changed = self.set_trials([trial])
        return changed[0] if changed else None

    def set_trials(self, trials):
        """:meth:`set_trial` for many. Returns the names that were added or changed.

        Nothing is written until every Trial has been checked, so a batch
        holding one frozen name changes nothing at all rather than leaving
        half of itself registered. Stamping comes first for the same reason —
        an unstamped Trial and the stored one differ in a field, so comparing
        before stamping would call every Trial changed.
        """
        trials = list(trials)
        for trial in trials:
            self._stamp_version(trial)
            pin_definition(trial, self.code)
        grps = {g.name: g for g in self.trials.list_grps()}
        for trial in trials:
            if trial.name in grps:
                raise ValueError(f"'{trial.name}' is already the name of a Trial group")
            if trial.grp is not None and trial.grp not in grps:
                raise KeyError(f"Trial '{trial.name}': no Trial group named {trial.grp!r}")
            if trial._inherits:
                trial._take_from_grp(resolve_trial_grp(trial.grp, grps))
        by_name = {}
        for trial in trials:
            first = by_name.setdefault(trial.name, trial)
            if (first.get_spec() != trial.get_spec()
                    or first.pipeline_version != trial.pipeline_version
                    or first.grp != trial.grp):
                raise ValueError(
                    f"set_trials() got two different definitions named "
                    f"'{trial.name}'. Give one of them another name."
                )
        trials = list(by_name.values())
        for trial in trials:
            if trial.grp is None:
                stored = self.trials.get_by_name(trial.name)
                trial.grp = None if stored is None else stored.grp
        changed = [t for t in trials if not self.trials.has(t)]
        redefined = any(self.trials.get_by_name(t.name) is not None for t in changed)
        with ExitStack() as stack:
            if redefined:
                for name in self.list_experimenters():
                    stack.enter_context(OperationLock(self.exp_path(name)).hold(
                        'set_trials', f'Experimenter {name!r}'))
            for trial in changed:
                built = self.trials.get_hist(trial_name=trial.name, status='built')
                if built:
                    where = sorted({r['experimenter'] for r in built})
                    raise ValueError(
                        f"Trial '{trial.name}' already ran successfully in {where} and "
                        f"cannot be redefined — its history would then describe a "
                        f"definition that never produced it. Use a new name, or "
                        f"project.remove_trial({trial.name!r}) to drop the results too."
                    )
            self.trials.register_all(changed)
            for trial in trials:
                if trial.grp is not None:
                    self.trials.set_grp_of([trial.name], trial.grp)
        return [t.name for t in changed]

    def set_trial_grp(self, name, processor=None, edges=None, method=None, adapter=None,
                      params=None, parent=None, desc=None):
        grp = TrialGroup(name, processor=processor, edges=edges, method=method,
                         adapter=adapter, params=params, parent=parent, desc=desc)
        pin_definition(grp, self.code)
        if self.trials.get_by_name(name) is not None:
            raise ValueError(f"'{name}' is already the name of a Trial")
        grps = {g.name: g for g in self.trials.list_grps()}
        if grps.get(name) == grp:
            return None
        grps[name] = grp
        for other in grps:
            resolve_trial_grp(other, grps)
        self.trials.register_grp(grp)
        return name

    def add_to_trial_grp(self, name, trials):
        if self.trials.get_grp(name) is None:
            raise KeyError(f"No Trial group named {name!r}")
        self.trials.set_grp_of(self._registered_trials(trials), name)

    def remove_from_trial_grp(self, trials):
        self.trials.set_grp_of(self._registered_trials(trials), None)

    def _registered_trials(self, names):
        names = [names] if isinstance(names, str) else list(names)
        unknown = [n for n in names if self.trials.get_by_name(n) is None]
        if unknown:
            raise KeyError(f"No such Trial(s): {unknown}")
        return names

    def remove_trial_grp(self, name):
        trials = [t.name for t in self.trials.list_trials(grp=name)]
        children = [g.name for g in self.trials.list_grps() if g.parent == name]
        if trials or children:
            raise ValueError(
                f"Trial group '{name}' still has Trials {trials} and child groups "
                f"{children}. Take the Trials out with remove_from_trial_grp() and "
                f"remove the child groups first."
            )
        self.trials.remove_grp(name)

    def _stamp_version(self, trial):
        """Fill in *trial*'s ``pipeline_version``, or check the one it brought.

        Mutates the Trial rather than storing a resolved copy, so the object
        the caller still holds says the same thing the row does — the two would
        otherwise disagree about which version the Trial runs on.
        """
        if trial.pipeline_version is None:
            trial.pipeline_version = self.load_pipeline().version
            return
        known = {r['version'] for r in self.list_pipeline_versions()}
        if trial.pipeline_version not in known:
            raise ValueError(
                f"Trial '{trial.name}' names pipeline version "
                f"{trial.pipeline_version}, which this project has not "
                f"published. Published versions: {sorted(known)}."
            )

    def chain_trial(self, src_name, name=None, pipeline_version=None, **overrides):
        """Author a Trial derived from an already-registered one.

        Looks up *src_name* in :attr:`trials`, derives the successor via
        ``Trial.chain``, and registers it through :meth:`set_trial` — so the
        freeze gate and version stamping apply exactly as they would to any
        other authored Trial.

        Args:
            src_name (str): Name of the registered source Trial.
            name (str, optional): Name for the new Trial. Left unset, one is
                minted from ``self.trials.next_name(src_name)`` — a fresh
                number under *src_name*'s own prefix.
            pipeline_version, **overrides: Passed straight to ``Trial.chain``.

        Returns:
            str | None: The new Trial's name, or ``None`` if nothing
            changed (see :meth:`set_trial`).

        Raises:
            KeyError: If *src_name* is not registered.
        """
        src = self.trials.get_by_name(src_name)
        if src is None:
            raise KeyError(f"No Trial registered under {src_name!r}")
        if name is None:
            name = self.trials.next_name(src_name)
        trial = src.chain(name, pipeline_version=pipeline_version, **overrides)
        return self.set_trial(trial)

    def make_trials(self, name, generator, pipeline_version=None):
        """Author a batch of Trials from *generator*, registering all of them.

        *generator* (e.g. :class:`~mllabs.GridTrials`) enumerates what each
        Trial should *contain* — it exposes ``combos() -> list[dict]`` of
        ``Trial`` constructor kwargs (processor/edges/method/adapter/params/
        tag), nothing about names. This is where each combo becomes an
        identity: a name from ``self.trials.next_name(name)`` — assign, never
        derive, so growing or shrinking the batch never renames a sibling —
        and registration through :meth:`set_trials`, so the freeze gate and
        version stamping apply exactly as they would to any other authored
        Trial.

        Args:
            name (str): Prefix passed to ``next_name`` for every combo.
            generator: Anything exposing ``combos() -> list[dict]``.
            pipeline_version (int, optional): Applied to every Trial in the
                batch before registration. Left unset, ``set_trial`` fills in
                the latest published version per Trial — pass it to author
                the whole batch against an older one.

        Returns:
            list[str]: Names of the Trials added or changed (see
            :meth:`set_trials`) — the work list for the next ``exp()``.
        """
        trials = [
            Trial(name=self.trials.next_name(name), pipeline_version=pipeline_version,
                  **combo)
            for combo in generator.combos()
        ]
        return self.set_trials(trials)

    def error_trials(self, experimenter=None):
        """Failed folds of Trial execution, one dict each.

        The Trial counterpart of ``Experimenter.error_nodes``, and it lives
        here for the same reason that one lives there: a failure is read from
        whoever owns the history it is recorded in. Node history is the
        Experimenter's; Trial history is the project's, keyed by experimenter.

        Args:
            experimenter (str, optional): Only this Experimenter's failures.
                ``None`` reads every one's.

        Returns:
            list[dict]: ``trial_name``, ``experimenter``, ``outer_idx``,
            ``inner_idx``, ``pipeline_version`` and the flattened failure
            (``type``, ``message``, ``traceback``). Empty when clean.
        """
        return [
            {'trial_name': r['trial_name'],
             'experimenter': r['experimenter'],
             'outer_idx': r['outer_idx'],
             'inner_idx': r['inner_idx'],
             'pipeline_version': r['pipeline_version'],
             'data_version': r['data_version'],
             **error_payload(r['info'])}
            for r in self.trials.get_hist(experimenter=experimenter, status='error')
        ]

    def pending_trials(self, experimenter=None):
        """Registered Trials that still have to be executed.

        With *experimenter* given, exactly what its ``exp()`` would run: every
        Trial with a fold not recorded ``'built'`` — errored, never run, or
        interrupted partway. Trials defined against another pipeline version,
        and partly finished ones no longer reproducible, are left out, since
        ``exp()`` refuses them; :meth:`mismatched_trials` names those.

        With ``None``, only Trials that errored somewhere or have no history
        anywhere. A Trial is not meant to run in every Experimenter, so there
        is no one fold grid or adopted version to judge against.

        Args:
            experimenter (str, optional): Judge against this Experimenter's
                folds and adopted pipeline version. ``KeyError`` if the project
                does not manage it.

        Returns:
            list[str]: Trial names.
        """
        if experimenter is not None:
            states = self._experimenter_records(experimenter)._trial_states()
            return [n for n, state in states.items() if state in (FAILED, PARTIAL, NOT_STARTED)]
        pending = []
        for trial in self.trials.list_trials():
            rows = self.trials.get_hist(trial_name=trial.name)
            if not rows or any(r['status'] == 'error' for r in rows):
                pending.append(trial.name)
        return pending

    def mismatched_trials(self, experimenter):
        states = self._experimenter_records(experimenter)._trial_states()
        return [n for n, state in states.items() if state == MISMATCHED]

    def status(self):
        from ._pipeline import _same_definition
        published = self.load_pipeline()
        latest = {name: self.datasets.latest(name) for name in self.datasets.names()}

        def bindings(run):
            return {
                'data': run.data_name,
                'data_version': run.data_version,
                'data_latest': latest.get(run.data_name),
                'pipeline_version': run.pipeline_version,
                'pipeline_latest': published.version,
            }

        experimenters = {}
        for name in self.list_experimenters():
            e = self._experimenter_records(name)
            experimenters[name] = {
                **bindings(e),
                **self._node_counts(e.node_store, e.pipeline.topo_order(), e._folds),
                **self._trial_counts(e),
            }

        trainers = {}
        for name in self.list_trainers():
            t = self._trainer_records(name)
            statuses = t.predictor_statuses()
            nodes = t._nodes_for([p for p in t.predictors if statuses[p.name] != RETIRED])
            counts = dict.fromkeys((TRAINED, INIT, ERROR, RETIRED), 0)
            for status in statuses.values():
                counts[status] += 1
            trainers[name] = {
                **bindings(t),
                **self._node_counts(t.node_store, nodes, t._folds),
                **{f'predictors_{status}': n for status, n in counts.items()},
            }

        return {
            'title': self.title,
            'pipeline': {
                'latest': published.version,
                'unpublished': not _same_definition(self.pipeline.draft(), published),
            },
            'datasets': latest,
            'experimenters': experimenters,
            'trainers': trainers,
        }

    @staticmethod
    def _node_counts(store, names, folds):
        counts = {'nodes_built': 0, 'nodes_error': 0, 'nodes_pending': 0}
        for name in names:
            if all(store.status(name, o, i) == 'built' for o, i in folds):
                counts['nodes_built'] += 1
            elif 'error' in store.get_status(name).values():
                counts['nodes_error'] += 1
            else:
                counts['nodes_pending'] += 1
        return counts

    def _trial_counts(self, e):
        counts = {**{f'trials_{state}': 0 for state in TRIAL_STATES},
                  'trials_not_reproducible': 0, 'trials_uncollected': 0}
        collectors = e.collectors.names()
        reproducible = self.trials.reproducible(e.name)
        states = e._trial_states()
        for trial in self.trials.list_trials():
            state = states.get(trial.name, NOT_STARTED)
            marked = reproducible.get(trial.name) is False
            counts[f'trials_{state}'] += 1
            counts['trials_not_reproducible'] += marked and state == DONE
            if not marked and e._collect_gaps(trial, collectors):
                counts['trials_uncollected'] += 1
        return counts

    def set_collector(self, experimenter, name, collector, connector, path=None,
                      params=None, data_version=None, exist='skip'):
        """Register a Collector on *experimenter*'s own registry.

        A thin proxy, not ownership — Project holds no Collector registry of
        its own (a Collectors registry has to stay per-Experimenter, since
        everything it writes is keyed by node name only; see
        ``Experimenter.collectors``). This just saves the caller from reaching
        through ``project.experimenters[experimenter].collectors`` by hand for
        the common case of registering one by name, the same way
        :meth:`chain_trial` saves a reach through ``self.trials``.

        Args:
            experimenter (str): Name of the Experimenter to register it on.
            name, collector, connector, path, params, data_version, exist: Passed straight
                to ``Collectors.set_collector`` — see there for what each
                means and what gets validated.

        Returns:
            Collector: The registered collector.

        Raises:
            KeyError: If this project manages no Experimenter named
                *experimenter*.
        """
        return self.experimenters[experimenter].collectors.set_collector(
            name, collector, connector, path=path, params=params,
            data_version=data_version, exist=exist)

    def get_collector(self, experimenter, name):
        """Read back a Collector already registered on *experimenter*.

        Same proxy relationship as :meth:`set_collector` — Project holds no
        Collector registry of its own, this just saves the two-hop reach
        through ``project.experimenters[experimenter].collectors`` for the
        common case of fetching one by name.

        Args:
            experimenter (str): Name of the Experimenter whose registry to
                read.
            name (str): Collector name.

        Returns:
            Collector | None: The collector, or ``None`` if no such name is
            registered there.

        Raises:
            KeyError: If this project manages no Experimenter named
                *experimenter*.
        """
        return self._current_experimenter(experimenter).collectors.get_collector(name)

    def get_collect_hist(self, experimenter, collector_name=None, node_name=None,
                         status=None, pipeline_version=None, data_version=None):
        """Collection history rows for *experimenter*, whichever filters are given.

        Same proxy relationship as :meth:`get_collector` — saves the reach
        through ``project.experimenters[experimenter].collectors.hist`` for
        the common case of reading one Experimenter's ``CollectHist``.
        Unlike :meth:`collect_errors`, this does not fan out across every
        Experimenter or add one back in: it hands back exactly what
        ``CollectHist.get_hist`` would, for the one named.

        Args:
            experimenter (str): Name of the Experimenter whose collect
                history to read.
            collector_name, node_name, status, pipeline_version, data_version: Passed
                straight to ``CollectHist.get_hist`` — see there for what
                each filters on.

        Returns:
            list[dict]: Matching rows, in ``CollectHist.get_hist``'s order.

        Raises:
            KeyError: If this project manages no Experimenter named
                *experimenter*.
        """
        return self.experimenters[experimenter].collectors.hist.get_hist(
            collector_name=collector_name, node_name=node_name,
            status=status, pipeline_version=pipeline_version, data_version=data_version)

    def build(self, experimenter, nodes=None, rebuild=False, n_jobs=1,
             gpu_id_list=None, logger=None, os_log=True):
        """Build Pipeline nodes on *experimenter*. A thin proxy to
        ``Experimenter.build`` — see there for what each argument means.

        Saves the reach through ``project.experimenters[experimenter]`` for
        the common case of driving one Experimenter's build from the
        project, the same way :meth:`set_collector` does for its registry.

        Args:
            os_log (bool): Wrap the call in ``Experimenter.os_log()`` so
                native library chatter (TensorFlow, LightGBM, CatBoost,
                cuDNN/XLA — anything writing straight to fd 1/2) is captured
                to ``{exp_path}/__worker_logs/`` instead of interleaving with
                the console. Default ``True`` — a driver call like this one
                is exactly where that noise shows up uninvited; pass
                ``False`` to skip it, or reach ``Experimenter.os_log()``
                directly for a custom ``log_path`` or to span several calls
                under one capture.

        Raises:
            KeyError: If this project manages no Experimenter named
                *experimenter*.
            RuntimeError: If *experimenter* already has OS log capture open
                (e.g. this call is nested inside the caller's own
                ``with e.os_log():``) — the same guard ``open_os_log`` always
                enforces, just surfaced through the proxy.
        """
        return self._run(self.experimenters[experimenter], 'build', os_log,
                         nodes=nodes, rebuild=rebuild, n_jobs=n_jobs,
                         gpu_id_list=gpu_id_list, logger=logger)

    def exp(self, experimenter, trials, collectors=None, n_jobs=1,
           gpu_id_list=None, logger=None, os_log=True):
        """Run *trials* on *experimenter*. A thin proxy to
        ``Experimenter.exp`` — see there for what each argument means.

        Saves the reach through ``project.experimenters[experimenter]`` for
        the common case of driving one Experimenter's run from the project,
        the same way :meth:`set_collector` does for its registry.

        Args:
            os_log (bool): Same as :meth:`build`'s — wraps the call in
                ``Experimenter.os_log()`` so native chatter from a Trial's
                processor goes to a log file instead of the console. Default
                ``True``.

        Raises:
            KeyError: If this project manages no Experimenter named
                *experimenter*, or if a name in *trials* is not registered
                in :attr:`trials`.
            RuntimeError: If *experimenter* has no ``trial_store`` (only
                possible for one opened outside this project's registry), or
                if it already has OS log capture open — see :meth:`build`.
        """
        return self._run(self.experimenters[experimenter], 'exp', os_log, trials,
                         collectors=collectors, n_jobs=n_jobs,
                         gpu_id_list=gpu_id_list, logger=logger)

    def recollect(self, experimenter, collectors=None, trials=None, n_jobs=1,
                  gpu_id_list=None, logger=None, os_log=True):
        return self._run(self.experimenters[experimenter], 'recollect', os_log,
                         collectors=collectors, trials=trials, n_jobs=n_jobs,
                         gpu_id_list=gpu_id_list, logger=logger)

    def promote(self, trainer, trials, experimenter):
        t = self.trainers[trainer]
        e = self._current_experimenter(experimenter)
        names = [trials] if isinstance(trials, str) else list(trials)
        with t._operation('promote'):
            return self._promote(t, names, e)

    def _promote(self, t, names, e):
        trainer, experimenter = t.name, e.name

        predictors = []
        for name in names:
            if not isinstance(name, str):
                raise TypeError(
                    f"promote(trials=): expected Trial names, got "
                    f"{type(name).__name__}."
                )
            trial = self.trials.get_by_name(name)
            if trial is None:
                raise KeyError(f"Trial '{name}' is not registered in this project.")
            if e._pending_folds(name):
                raise ValueError(
                    f"Trial '{name}' has folds not built on Experimenter "
                    f"'{experimenter}', so it was not evaluated there. Finish it "
                    f"with exp() first."
                )
            if trial.pipeline_version != t.pipeline_version:
                raise ValueError(
                    f"Trial '{name}' was evaluated on pipeline version "
                    f"{trial.pipeline_version}, and Trainer '{trainer}' has "
                    f"adopted version {t.pipeline_version}. Use a Trainer on "
                    f"version {trial.pipeline_version}, or evaluate the "
                    f"definition again under a new name."
                )
            predictor = Predictor.from_trial(trial, experimenter=experimenter)
            if t.predictor_status(name) == RETIRED:
                raise ValueError(
                    f"Predictor '{name}' is retired on Trainer '{trainer}'. "
                    f"Clear it with remove_predictor('{name}') first."
                )
            if t._has_built(name) and not t.predictor_defs.has(predictor):
                raise ValueError(
                    f"Predictor '{name}' is already trained on Trainer "
                    f"'{trainer}' from a different definition. Clear it with "
                    f"remove_predictor('{name}') first."
                )
            predictors.append(predictor)

        t.predictor_defs.register_all(predictors)
        return names

    def train(self, trainer, predictors=None, n_jobs=1, gpu_id_list=None,
              logger=None, os_log=True):
        return self._run(self.trainers[trainer], 'train', os_log, predictors,
                         n_jobs=n_jobs, gpu_id_list=gpu_id_list, logger=logger)

    def collect_errors(self, experimenter=None, collectors=None):
        """Collection failures across the project, one dict each.

        The third error read beside :meth:`error_trials` and
        ``Experimenter.error_nodes``, and the only one that has to go through
        an Experimenter: a Collector's history belongs to the registry that owns
        it, and the registry is per-Experimenter. So this asks each one via
        ``Experimenter.collect_errors`` rather than reading a store of its own,
        and adds the ``experimenter`` key that ``collect_hist`` deliberately
        has no column for — which one it was is answered by whose db it is.

        Args:
            experimenter (str, optional): Only this Experimenter's failures.
                ``None`` reads every one's.
            collectors (str | list[str], optional): Registered Collector names.
                ``None`` reads every one of them.

        Returns:
            list[dict]: ``Experimenter.collect_errors`` rows with
            ``experimenter`` added. Empty when clean.
        """
        return [{'experimenter': name, **row}
                for name in self._experimenter_names(experimenter)
                for row in self._experimenter_records(name).collect_errors(collectors)]

    def uncollected_trials(self, experimenter=None, collectors=None):
        """Trials that ran but left a matching Collector nothing.

        A Collector cannot answer this alone — it is keyed by node name and
        knows nothing of the project — so the question is asked here and
        delegated to ``Experimenter.uncollected_trials``, which has the
        project's ``trial_store`` injected and owns the registry.

        Args:
            experimenter (str, optional): Ask only this one. ``None`` asks every
                Experimenter in the project.
            collectors (str | list[str], optional): Registered Collector names.
                ``None`` asks about every one of them.

        Returns:
            dict: ``{experimenter_name: {collector_name: [trial_name, ...]}}`` —
            nested rather than flattened so the answer stays readable when a
            Trial name appears under more than one Experimenter.
        """
        return {name: self._experimenter_records(name).uncollected_trials(collectors)
                for name in self._experimenter_names(experimenter)}

    def stale_nodes(self, pipeline=None, experimenter=None, trainer=None):
        """What adopting a definition would cost, before adopting — both sides.

        Delegates to ``Experimenter.stale_nodes`` and ``Trainer.stale_nodes``,
        the same code each ``set_pipeline`` resets by — a preview of the real
        thing, not a second opinion about it.

        The two are reported under separate keys rather than in one mapping
        because ``exp/{name}`` and ``trainers/{name}`` are separate
        namespaces: one name can exist in both, and a flat dict would drop
        whichever came second without saying so.

        **Nodes only, on both sides — and that understates a Trainer.** A
        node named here comes back on the next ``build()`` / ``train()``,
        whereas adopting also retires every Predictor whose inputs changed,
        which is terminal. For the whole price of a publish, ask
        ``publish_pipeline(dry_run=True, trainers=True)``; this stays about
        nodes, as its name says.

        Defaults to the working copy as a :meth:`PipelineBuilder.draft`, which
        is a snapshot and not a publication. Asking what an edit would cost must
        not be what commits the edit: ``set_experimenter`` / ``set_trainer``
        adopt the latest version by default, so a mere preview would change what
        the next call adopts.

        Pipeline nodes only. A Trial is never reset by adoption — its
        ``experiment_hist`` row records the version it ran against and stays a
        true record of it, so rerunning is a separate, explicit act.

        Args:
            pipeline (Pipeline, optional): The candidate. ``None`` uses the
                working copy as it stands. Pass :meth:`load_pipeline` output
                instead to ask the other direction — how far behind the
                published definition each Experimenter is.
            experimenter (str, optional): Ask only this Experimenter.
            trainer (str, optional): Ask only this Trainer.

        Naming either narrows to exactly what was named: with neither given
        every Experimenter and Trainer answers, with one given the other side
        comes back empty rather than silently answering in full.

        Returns:
            dict: ``{'experimenters': {name: [node...]},
            'trainers': {name: [node...]}}``, an empty list for one the
            change does not touch.
        """
        if pipeline is None:
            pipeline = self.pipeline.draft()
        named = experimenter is not None or trainer is not None
        exp_names = ([experimenter] if experimenter is not None
                     else ([] if named else self.list_experimenters()))
        trainer_names = ([trainer] if trainer is not None
                         else ([] if named else self.list_trainers()))
        return {
            'experimenters': {name: self._experimenter_records(name).stale_nodes(pipeline)
                              for name in exp_names},
            'trainers': {name: self._trainer_records(name).stale_nodes(pipeline)
                         for name in trainer_names},
        }

    def _experimenter_names(self, experimenter=None):
        return self.list_experimenters() if experimenter is None else [experimenter]

    def remove_trial(self, name):
        """Drop *name* from the project — definition, history and collected data.

        A Trial leaves no artifact, so everything it produced is spread across
        stores that deliberately don't know about each other: its definition
        and per-fold history in the project's ``TrialStore``, and — inside
        every Experimenter that ran it — the collected data and the
        ``CollectHist`` rows describing it. Project is the only thing that
        sees all of them, so removing a Trial belongs here.

        Every Experimenter, with no way to ask for a subset. Leaving one out
        would leave results behind for a Trial the project no longer defines,
        and nothing afterwards would say which one still had them.

        The definition and the whole of its history go in one statement each;
        the rest is a pass over :attr:`experimenters`, delegating to
        :meth:`Experimenter.remove_trial_result`. That opens the ones not
        already held, which is what makes the removal reach a Collector's
        in-memory state (inner folds buffered toward an unfinished outer, a
        path-less ``SHAPCollector``'s cache) — a registry reopened from disk
        would not be the instance holding it.

        Args:
            name (str): Trial name. Removing one that was never registered is
                a no-op, not an error.

        Raises:
            ValueError: If this project has no dataset, which opening an
                Experimenter needs.
        """
        self._remove_trials([name])

    def _remove_trials(self, names):
        experimenters = list(self.experimenters.values())
        with self._operate_on('remove_trial', experimenters):
            for name in names:
                self.trials.remove(name)
                self.trials.remove_hist(trial_name=name)
                for exp in experimenters:
                    exp.remove_trial_result(name)

    def remove_error_trials(self, experimenter=None):
        """Find every Trial with an errored fold and remove it entirely.

        Finds names the same way :meth:`error_trials` does — an errored fold
        under *experimenter*, or anywhere if unset — then drops each one
        through :meth:`remove_trial`, which always reaches every Experimenter
        that ran it, not just the one *experimenter* narrowed the search to.
        Only the search is scoped, not the removal: :meth:`remove_trial`
        already refuses a subset (leaving one Experimenter out would leave
        results behind for a Trial the project no longer defines), and this
        does not reopen that decision.

        A Trial with an errored fold under one Experimenter but a successful
        one under another is removed all the same — this asks "did this ever
        error anywhere in scope", not "did this only ever error".

        Args:
            experimenter (str, optional): Only search this Experimenter's
                history for errors. ``None`` searches every one's.

        Returns:
            list[str]: Names removed, alphabetical (the order
            ``TrialStore.get_hist`` returns them in). Empty when nothing
            errored.
        """
        names = dict.fromkeys(
            r['trial_name']
            for r in self.trials.get_hist(experimenter=experimenter, status='error')
        )
        if names:
            self._remove_trials(names)
        return list(names)

    # ------------------------------------------------------------------
    # pipeline versions
    # ------------------------------------------------------------------

    def load_pipeline(self, version=None):
        """A published version by number; without one, the latest.

        A read, and only a read. It used to build :attr:`pipeline` when given
        no version, which publishes — so a call that reads like "load" minted a
        version, and adding an Experimenter did too. Minting now happens in one
        place, :meth:`PipelineBuilder.build`, where it is what you asked for.

        There is always something to return: a project publishes the empty
        Pipeline as version 0 when it is created.
        """
        return self._pipeline_store().load_version(version)

    def publish_pipeline(self, experimenters=True, trainers=False, dry_run=False):
        """Build the working copy, move Experimenters and Trainers onto it, and
        report what that cost.

        The sequence this exists for is: build, propagate, *then* author. It
        has to hold, because the pieces enforcing it are not the ones that
        would notice it broken. :meth:`set_trial` stamps a Trial with the
        latest published version, adopting is what gives an Experimenter a
        version to compare against, and ``exp()`` refuses a stamp that is not
        the adopted one. Build without propagating and the Trials authored
        next carry a version nothing holds — which surfaces as a refusal at
        ``exp()``, some distance from the omission that caused it. One call
        spanning the project is the only place that ordering can live: an
        Experimenter knows nothing of its siblings, and a store knows nothing
        of either.

        **Trainers stay out unless asked for.** The two sides do not pay the
        same price. An Experimenter loses node artifacts, which the next
        ``build()`` makes again. A Trainer loses trained models: adopting
        retires every Predictor whose inputs changed, and retirement is
        terminal. Work usually moves the other way round anyway — experiment,
        read the results, then promote into a Trainer — so a publish during
        experimentation should not reach into what has already been trained.

        Leaving one behind strands nothing. A Trainer keeps its own Pipeline
        copy and its Predictors carry the version they were trained against,
        so it goes on working at the version it holds; ``train()`` refuses a
        mismatch rather than quietly doing the wrong thing. Moving it forward
        stays available as its own decision, here or through
        ``trainer.set_pipeline(project.load_pipeline())``.

        Building an unchanged definition returns the version it already has,
        so calling this out of habit costs nothing and moves nothing.

        What comes back is the cost, not just the number: afterwards there is
        nothing left to ask, the artifacts being gone and the staleness
        consumed in deciding to delete them. The two losses are reported
        apart because they are not the same loss (see
        :meth:`Trainer.retiring_predictors`).

        Every run it moves is locked before anything is built, so a busy one
        refuses the whole call. Propagation itself is sequential: if one
        raises, the ones before it have already adopted. Repeating the call is the repair,
        adoption being idempotent once the version is held.

        Args:
            experimenters (bool): Propagate to this project's Experimenters.
                Default ``True``.
            trainers (bool): Propagate to its Trainers. Default ``False`` —
                see above. Left ``False``, they are neither adopted into nor
                opened, and are absent from the report.
            dry_run (bool): Report the cost and adopt nothing. Uses
                :meth:`PipelineBuilder.draft` rather than building, so asking
                what a publish would cost does not perform one — the same
                reason :meth:`stale_nodes` does. Pair it with
                ``trainers=True`` to price a Trainer before committing to it.

        Returns:
            dict: ``{'version', 'experimenters', 'trainers'}``, where
            ``experimenters`` is ``{name: [node...]}`` and ``trainers`` is
            ``{name: {'nodes': [...], 'retired': [...]}}``. ``version`` is
            ``None`` for a dry run — a draft carries no number.
        """
        exps, chosen_trainers = self._selected(experimenters, trainers, dry_run)
        runs = [*exps.values(), *chosen_trainers.values()]
        with nullcontext() if dry_run else self._operate_on('publish_pipeline', runs):
            pipeline = self.pipeline.draft() if dry_run else self.pipeline.build()
            report = {
                'version': pipeline.version,
                'experimenters': {name: exp.stale_nodes(pipeline)
                                  for name, exp in exps.items()},
                'trainers': {name: {'nodes': t.stale_nodes(pipeline),
                                    'retired': t.retiring_predictors(pipeline)}
                             for name, t in chosen_trainers.items()},
            }
            if not dry_run:
                for run in runs:
                    run.set_pipeline(pipeline)
        return report

    def _selected(self, experimenters, trainers, dry_run):
        if dry_run:
            return (
                {n: self._current_experimenter(n) for n in self.list_experimenters()}
                if experimenters else {},
                {n: self._current_trainer(n) for n in self.list_trainers()}
                if trainers else {})
        return (dict(self.experimenters) if experimenters else {},
                dict(self.trainers) if trainers else {})

    def update_data(self, experimenters=True, trainers=False, dry_run=False):
        """Move managed runs to the latest version of their datasets.

        The data counterpart of :meth:`publish_pipeline`, and the only way a
        run changes data version. Each run moves to the latest version of its
        own dataset; runs already there are skipped. Stale nodes are reset.
        Trial results and history are kept, and the Trials the change reaches
        are marked not reproducible. Every move is checked against its Pipeline before
        any is made, so one incompatible run leaves all of them where they
        were.

        Trainers are off by default for the same reason as in
        :meth:`publish_pipeline`: their Predictors would need retraining, and
        that is a decision of its own.

        Args:
            experimenters (bool): Include managed Experimenters.
            trainers (bool): Include managed Trainers.
            dry_run (bool): Report only; move nothing.

        Returns:
            dict: ``{'experimenters': {name: report}, 'trainers': {name: report}}``
            for the runs that move. Each report is ``from`` / ``to`` versions
            plus that run's ``data_stale`` result.

        Raises:
            ValueError: A run's new data does not fit its Pipeline.
        """
        selected = dict(zip(('experimenters', 'trainers'),
                            self._selected(experimenters, trainers, dry_run)))
        report = {kind: {} for kind in selected}
        moves = []
        with nullcontext() if dry_run else self._operate_on(
                'update_data', [run for runs in selected.values() for run in runs.values()]):
            for kind, runs in selected.items():
                for name, run in runs.items():
                    latest = self.datasets.latest(run.data_name)
                    if latest == run.data_version:
                        continue
                    run.pipeline.check_data_compatibility(
                        wrap(self.datasets.get(run.data_name, latest)))
                    report[kind][name] = {'from': run.data_version, 'to': latest,
                                          **run.data_stale(latest)}
                    moves.append((run, latest))
            if not dry_run:
                for run, latest in moves:
                    run._move_data(latest)
        return report

    def _seed_base_version(self):
        """Publish the empty Pipeline as version 0, once, at creation.

        Version 0 is what "this project has no pipeline yet" *is*, rather than
        an absence every caller has to handle. It is a real published row, so
        :meth:`load_pipeline` never comes up empty and both an Experimenter and
        a Trainer can adopt it — which they must, since only a published
        version can be adopted and this is the one that exists before anything
        is defined.

        Building an untouched working copy returns version 0 rather than
        minting: nothing was defined, so nothing was changed. Version 1 is the
        first real definition.
        """
        from ._pipeline import Pipeline
        store = self._pipeline_store()
        if store.list_versions():
            return
        store.publish(Pipeline.empty(self.pipeline.pipeline_id), version=0)

    def list_pipeline_versions(self):
        """Every published version: ``{version, path, builder_path}`` rows.

        No status among them: being listed here is what published means, and a
        draft never reaches the store.
        """
        return self._pipeline_store().list_versions()

    def remove_pipeline_version(self, version):
        """Delete a published version. Not the latest one.

        The latest is what :meth:`load_pipeline` and ``set_experimenter`` /
        ``set_trainer`` resolve to when given no number, so removing it would
        move that pointer silently. Any older one goes freely: nothing that ran
        against it breaks, since every Experimenter and Trainer holds its own
        Pipeline copy. What is lost is what their provenance points at.
        """
        self._pipeline_store().remove_version(version)

    def resolve(self, ref):
        return ProjectRefs(self).resolve(ref)

    def _pipeline_store(self):
        return self.pipeline._store

    def __repr__(self):
        return f"<Project {self.path}>"
