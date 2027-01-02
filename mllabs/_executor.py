import uuid
import os
import gc
import time
import traceback
import warnings
import multiprocessing
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler as _ForkingPickler

_mp_ctx = multiprocessing.get_context('spawn')

_JOIN_TIMEOUT = 10

from ._common import utc_now
from ._edge_dsl import referenced_nodes
from ._node_processor import ProgressMonitor
from ._pipeline import _definition_of
from ._code import mounted_stores
from ._serialize import (resolve_processor, resolve_instance, resolve_ref_values,
                         serialize_value)
from ._tracker import ExecuteTracker


def _available_cores():
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _failure(edges, type, message, traceback=None):
    """The info of a job that failed, whichever step it failed in."""
    return {
        'build_id': str(uuid.uuid4()),
        'fit_time': 0.0,
        'train_shape': None,
        'edges': edges,
        'status': 'error',
        'error': {'type': type, 'message': message, 'traceback': traceback},
    }


def _failure_of(edges, exc):
    return _failure(edges, type(exc).__name__, str(exc), traceback.format_exc())


def _job_key(job):
    return (job.outer_idx, job.inner_idx, job.name)


class _Readiness:
    """Which jobs can run, answered from memory.

    For *chained* jobs, each one's inputs — ``(outer_idx, inner_idx, node)``
    for every node its edges reference — are worked out once, and whether an
    input is built is a set lookup: what was on disk before the run (checked
    once per input, and only for inputs no job here produces) plus what this
    run has finished. Re-parsing every job's edges and stat-ing every input on
    every dispatch cycle made readiness O(jobs² · inputs) filesystem calls
    under a worker pool.

    Leaf jobs are always ready (see ``_execute_single`` for why).
    """

    def __init__(self, jobs, chained):
        self.chained = chained
        self.deps = {}
        self.built = set()
        if not chained:
            return
        produced = {_job_key(j) for j in jobs}
        checked = set()
        for job in jobs:
            names = {n for dsl in job.spec.edges.values() for n in referenced_nodes(dsl)}
            names.discard(None)
            deps = {(job.outer_idx, job.inner_idx, n) for n in names}
            self.deps[_job_key(job)] = deps
            for dep in deps - produced - checked:
                checked.add(dep)
                if job.flow.status(dep[2]) == 'built':
                    self.built.add(dep)

    def ready(self, job):
        return not self.chained or self.deps[_job_key(job)] <= self.built

    def mark_built(self, job):
        self.built.add(_job_key(job))

    def missing(self, job):
        if not self.chained:
            return []
        return sorted(n for _, _, n in self.deps[_job_key(job)] - self.built)


class _Execution:
    """What one run of jobs has come to: which are done, which failed, which are left.

    Single-process and worker-pool execution differ in how a job gets run, not
    in what follows from its outcome, so that part is here.
    """

    def __init__(self, jobs, collectors, tracker, chained, n_workers=1):
        self.pending = list(jobs)
        self.collectors = list(collectors or [])
        self.tracker = tracker if tracker is not None else ExecuteTracker(len(jobs), n_workers)
        self.readiness = _Readiness(jobs, chained)
        self.done = set()
        self.errors = {}

    def matched(self, job):
        return [c for c in self.collectors if c.connector.match(job.spec)]

    def unfinished(self):
        self.pending = [job for job in self.pending
                        if _job_key(job) not in self.done and _job_key(job) not in self.errors]
        return self.pending

    def ready(self, busy=()):
        in_flight = {_job_key(job) for job in busy}
        return [job for job in self.unfinished()
                if _job_key(job) not in in_flight and self.readiness.ready(job)]

    def succeed(self, job, info, worker_idx=0):
        self.done.add(_job_key(job))
        self.readiness.mark_built(job)
        self.tracker.done(worker_idx, job.name, job.outer_idx, job.inner_idx, info)

    def fail(self, job, info, worker_idx=0):
        self.errors[_job_key(job)] = info
        self.tracker.error(worker_idx, job.name, job.outer_idx, job.inner_idx, info)
        for c in self.matched(job):
            c.abort_node(job.name, job.outer_idx)

    def fail_blocked(self):
        """Record every job the run ended without — neither done nor failed.

        Only a chained job can be left over: its input failed, or was never
        built. Unrecorded, it counted as a success in the caller's
        ``len(jobs) - len(errors)`` and left no history row.
        """
        for job in self.unfinished():
            missing = self.readiness.missing(job)
            self.fail(job, _failure(
                job.spec.edges, 'Blocked',
                f"input node(s) not built in this fold: {', '.join(missing)}" if missing
                else "no available worker could take it"))


def _warn_target_leak(spec, processor, train_data):
    if spec.method != 'transform' or 'X' not in train_data or 'y' not in train_data:
        return
    from sklearn.base import TransformerMixin
    own = getattr(processor, 'fit_transform', None)
    if own is None or own is TransformerMixin.fit_transform:
        return
    warnings.warn(
        f"'{spec.name}' reads y with method='transform', so {processor.__name__}'s own "
        f"fit_transform is skipped and the target may leak into its training output. "
        f"Use method='fit_transform' if it cross-fits.")


def _process(spec, train_data, valid_data, fit_process, monitor, gpu_id_list=None,
             n_threads=None):
    from ._node_processor import TransformProcessor, PredictProcessor
    method = spec.method

    start_time = time.time()
    started_at = utc_now()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            processor = resolve_processor(spec.processor)
            adapter = resolve_instance(spec.adapter)
            params = resolve_ref_values(spec.params)
            _warn_target_leak(spec, processor, train_data)
            if method in ['transform', 'fit_transform']:
                obj = TransformProcessor(spec.name, processor, adapter, params)
            else:
                obj = PredictProcessor(spec.name, processor, method, adapter, params)

            if fit_process:
                result = obj.fit_process(train_data, valid_data, gpu_id_list=gpu_id_list, monitor=monitor, n_threads=n_threads)
            else:
                result = None
                obj.fit(train_data, valid_data, gpu_id_list=gpu_id_list, monitor=monitor, n_threads=n_threads)
        except Exception as e:
            warn_msgs = [f"{w.category.__name__}: {w.message}" for w in caught]
            info = {
                **_failure_of(spec.edges, e),
                'definition': serialize_value(_definition_of(spec)),
                'started_at': started_at,
                'fit_time': time.time() - start_time,
            }
            if warn_msgs:
                info['warnings'] = warn_msgs
            return None, 'error', info

    elapsed_time = time.time() - start_time
    ref_data = train_data.get('X', train_data.get('y'))
    info = {
        'build_id': str(uuid.uuid4()),
        'definition': serialize_value(_definition_of(spec)),
        'started_at': started_at,
        'fit_time': elapsed_time,
        'train_shape': ref_data.get_shape() if ref_data is not None else None,
        'edges': spec.edges,
    }
    warn_msgs = [f"{w.category.__name__}: {w.message}" for w in caught]
    if warn_msgs:
        info['warnings'] = warn_msgs
    return obj, result, info


def _fit(store, spec, outer_idx, inner_idx, train_data, valid_data, monitor, gpu_id_list,
         n_threads=None):
    """Fit one job and persist it, if *store* keeps artifacts. ``obj`` is ``None`` on failure.

    A fit nobody can load is not a build, so a failed write is the job's error.
    Raised from here, it would abort a single-process run and kill a worker.
    """
    obj, result, info = _process(spec, train_data, valid_data,
                                 spec.method in ('fit_transform', 'fit_predict'), monitor,
                                 gpu_id_list, n_threads=n_threads)
    for w in info.get('warnings', []):
        _warn(monitor, spec, outer_idx, inner_idx, w)
    if obj is not None and store.stores_artifacts:
        try:
            store.write_objs(spec.name, outer_idx, inner_idx, obj, result)
        except Exception as e:
            error = _failure(spec.edges, type(e).__name__,
                             f"failed to save the fitted artifact: {e}", traceback.format_exc())
            return None, None, {**error, **info, 'status': 'error'}
    return obj, result, info


def _warn(monitor, spec, outer_idx, inner_idx, text):
    monitor.message(f"[{spec.name}] fold {outer_idx}_{inner_idx}: {text}", typ='warning')


COLLECT_OK = 'collected'
COLLECT_EMPTY = 'empty'
COLLECT_ERROR = 'error'


def _collect_error(collector, phase, exc, node_name, outer_idx, inner_idx, monitor, elapsed=None):
    tb = traceback.format_exc()
    monitor.message(
        f"[Collector:{collector.name}] {phase} failed on {node_name} "
        f"fold {outer_idx}_{inner_idx}: {type(exc).__name__}: {exc}\n{tb}", typ='warning')
    return {
        'collector': collector.name,
        'status': COLLECT_ERROR,
        'elapsed': elapsed,
        'info': {'phase': phase, 'type': type(exc).__name__,
                 'message': str(exc), 'traceback': tb},
    }


def _safe_collect(collector, context, on_collect, node_name, outer_idx, inner_idx,
                  obj, ext_data, monitor):
    if ext_data and collector.name in ext_data:
        try:
            context['output_ext'] = obj.process(ext_data[collector.name])
        except Exception as e:
            return _collect_error(collector, 'ext', e, node_name, outer_idx, inner_idx, monitor)

    started = time.perf_counter()
    try:
        result = collector.collect(context)
    except Exception as e:
        return _collect_error(collector, 'collect', e, node_name, outer_idx, inner_idx,
                              monitor, time.perf_counter() - started)
    elapsed = time.perf_counter() - started

    try:
        on_collect(collector, node_name, outer_idx, inner_idx, result)
    except Exception as e:
        return _collect_error(collector, 'push', e, node_name, outer_idx, inner_idx,
                              monitor, elapsed)

    return {
        'collector': collector.name,
        'status': COLLECT_OK if result is not None else COLLECT_EMPTY,
        'elapsed': elapsed,
        'info': None,
    }


def _default_on_collect(collector, node_name, outer_idx, inner_idx, result):
    collector.push(node_name, outer_idx, inner_idx, result)


def _run_collectors(collectors, spec, obj, result, info, train_data, valid_data, test_data, ext_data,
                    targets, outer_idx, inner_idx, monitor, on_collect=_default_on_collect):
    matched = [c for c in collectors if c.connector.match(spec)]
    if not matched:
        return []
    outcomes = []
    # Capture predict/collect-time warnings (e.g. XGBoost device-mismatch on
    # process()) so they flow through the logger channel like fit warnings,
    # instead of leaking raw to stderr.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        proc_test = False
        proc_train = False
        for c in matched:
            prop = c.get_properties()
            if prop['need_output_train']:
                proc_train = True
            if prop['need_output_test']:
                proc_test = True
        context = {
            'node_spec': spec,
            'processor': obj,
            'info': info,
            'input': (train_data, valid_data, test_data),
            'targets': targets,
            'outer_idx': outer_idx,
            'inner_idx': inner_idx,
        }
        try:
            if proc_test:
                context['output_test'] = obj.process(test_data) if test_data else None
            if proc_train:
                context['output_valid'] = obj.process(valid_data) if valid_data else None
                context['output_train'] = (result if result is not None else obj.process(train_data))
        except Exception as e:
            outcomes = [_collect_error(c, 'output', e, spec.name, outer_idx, inner_idx, monitor)
                        for c in matched]
        else:
            for c in matched:
                outcomes.append(_safe_collect(c, context, on_collect, spec.name,
                                              outer_idx, inner_idx, obj, ext_data, monitor))
    for w in caught:
        _warn(monitor, spec, outer_idx, inner_idx, f"{w.category.__name__}: {w.message}")
    return outcomes


class _PipeRouter(ProgressMonitor):
    def __init__(self, conn):
        self._conn = conn

    def report(self, current, total, metrics=None):
        self._conn.send(('progress', current, total, metrics))

    def message(self, msg, typ='info'):
        self._conn.send((typ, msg))


class ProcessWorker(_mp_ctx.Process):
    """Process-based worker. Receives jobs via Pipe, reports results/progress back.

    Job tuple: ``(spec, outer_idx, inner_idx, train_data, valid_data,
    test_data, ext_data, targets)``. Sentinel ``None`` stops the worker.

    Messages sent to main via conn:
        ('progress', current, total, metrics)
        ('warning', msg)
        ('info', msg)
        ('done', info)
        ('error', error_info)

    Args:
        store (NodeStore): The store owning this job kind's records,
            constructed in the parent and handed to the worker at spawn —
            ``NodeStore`` holds nothing but a path (no open connections on
            ``self``), so it pickles across the process boundary fine. Used to
            write the fitted obj/result once a job finishes, the same call
            single-process execution makes.
    """

    def __init__(self, conn, collectors, store, gpu_id=None, log_path=None, n_threads=None):
        super().__init__(daemon=True)
        self.conn = conn
        self.code = mounted_stores()
        self.collectors = collectors
        self.store = store
        self.gpu_id = gpu_id
        self.log_path = log_path
        self.n_threads = n_threads

    def run(self):
        if self.log_path is not None:
            # Redirect this worker's OS-level stdout/stderr (fd 1/2) so native
            # library chatter (TensorFlow, LightGBM, CatBoost, cuDNN/XLA) is
            # captured here instead of polluting the parent console. Framework
            # results/progress travel over the Pipe and are unaffected. Done
            # before any fit / lazy TF import so their banners are captured too.
            with open(self.log_path, 'w') as _f:
                os.dup2(_f.fileno(), 1)
                os.dup2(_f.fileno(), 2)
        monitor = _PipeRouter(self.conn)
        gpu_id_list = [self.gpu_id] if self.gpu_id is not None else []
        self.conn.send(('ready',))
        while True:
            job = self.conn.recv()
            if job is None:
                break
            (spec, outer_idx, inner_idx, train_data, valid_data, test_data, ext_data,
             targets) = job
            obj = result = info = None
            try:
                obj, result, info = _fit(self.store, spec, outer_idx, inner_idx, train_data,
                                         valid_data, monitor, gpu_id_list, n_threads=self.n_threads)
                if obj is None:
                    self.conn.send(('error', {**info, 'fold': (outer_idx, inner_idx)}))
                    continue

                def _send_collect(collector, node_name, outer_idx, inner_idx, res):
                    self.conn.send(('collect', collector.name, node_name, outer_idx, inner_idx, res))

                outcomes = _run_collectors(
                    self.collectors, spec, obj, result, info, train_data, valid_data, test_data, ext_data,
                    targets, outer_idx, inner_idx, monitor, on_collect=_send_collect,
                )
                if outcomes:
                    self.conn.send(('collect_hist', spec.name, outer_idx, inner_idx, outcomes))
                self.conn.send(('done', info))
            finally:
                # Release this job's inputs and fitted model before blocking on the
                # next recv(). Otherwise the previous fold's data and estimator stay
                # bound (job also holds a second reference) while the next job's data
                # is received, so worker peak = old data + model + new data. Estimators
                # (Keras models, LightGBM callbacks, evals_result_) hold reference
                # cycles, so refcounting alone will not free them here.
                job = spec = train_data = valid_data = test_data = ext_data = targets = None
                obj = result = info = None
                gc.collect()

# ---------------------------------------------------------------------------
# Flow build
# ---------------------------------------------------------------------------

class _TrackerRouter(ProgressMonitor):
    def __init__(self, worker_idx, tracker):
        self.worker_idx = worker_idx
        self._tracker = tracker
    
    def report(self, current, total, metrics=None):
        self._tracker.progress(self.worker_idx, current, total, metrics)

    def message(self, msg, typ='info'):
        self._tracker.message(self.worker_idx, msg, typ)

class Job:
    """One unit of build/experiment work, fully resolved before dispatch.

    A node build, a Trial fit and a Predictor fit dispatch the same way once
    name/spec/fold/flow/need_gpu are known, so all three are this one class.
    The caller builds the list and settles what's already done
    (``_make_node_jobs`` for nodes, ``Experimenter._make_jobs`` for Trials,
    ``Trainer._make_predictor_jobs`` for Predictors); the executor never
    walks ``outer_folds``/``pipeline`` or decides what to skip. Nodes still
    need the executor to order dispatch (via :class:`_Readiness`, since
    nodes can feed each other) — Trials and Predictors are leaves and
    don't, which is what the executor's ``chained`` argument says.

    Attributes:
        name (str): Node/Trial/Predictor name.
        spec (ProcessorSpec): What to build and what to feed it — the same
            shape whichever of the three produced it.
        outer_idx, inner_idx (int): Fold coordinates — also the key under
            which a persisted artifact is stored.
        flow (TrainDataFlow): Supplies train/valid/test inputs. Where the
            outcome goes, if anywhere, is the executor's *store* — not
            necessarily this flow's own.
        need_gpu (bool): Whether this job's adapter wants a GPU.
    """

    __slots__ = ('name', 'spec', 'outer_idx', 'inner_idx', 'flow', 'need_gpu')

    def __init__(self, name, spec, outer_idx, inner_idx, flow, need_gpu=False):
        self.name = name
        self.spec = spec
        self.outer_idx = outer_idx
        self.inner_idx = inner_idx
        self.flow = flow
        self.need_gpu = need_gpu

    def __repr__(self):
        return f"<Job {self.name!r} fold=({self.outer_idx}, {self.inner_idx}) gpu={self.need_gpu}>"


def _job_inputs(job, matched):
    """``(train, valid, test, ext, targets)`` for *job*, given the Collectors that *matched* it.

    The test split is computed only if one of them asks for test output —
    nothing else reads it, and under multi-worker execution it would be
    shipped to a worker for nothing. Ext data is resolved through the flow's
    cache under the Collector's own ``ext_key``.
    """
    edges = job.spec.edges
    train_data = job.flow.get_train(edges)
    valid_data = job.flow.get_valid(edges)
    props = [(c, c.get_properties()) for c in matched]
    need_test = any(prop.get('need_output_test', False) for _, prop in props)
    test_data = job.flow.get_test(edges) if need_test else {}
    ext_data = {c.name: job.flow.get_ext(edges, c.ext_key, c.get_ext_data())
                for c, prop in props if prop.get('need_process_data', False)}
    with_train = {}
    for c, prop in props:
        if prop.get('need_target', False):
            with_train[c.target] = (with_train.get(c.target, False)
                                    or prop.get('need_output_train', False))
    targets = {target: _job_target(job.flow, target, train)
               for target, train in with_train.items()}
    return train_data, valid_data, test_data, ext_data, targets


def _job_target(flow, target, with_train):
    edges = {'y': target}
    train, valid = ((flow.get_train(edges).get('y'), flow.get_valid(edges).get('y'))
                    if with_train else (None, None))
    return train, valid, flow.get_test(edges).get('y')


def _execute_single(jobs, store, gpu_id_list=None, collectors=None, tracker=None,
                    chained=False):
    """Run *jobs* to completion, single-process.

    Every kind of job dispatches identically through ``_process``; what the
    caller varies is where the outcome goes.

    *store* is whichever store owns this kind of job's record — a
    ``NodeStore`` for nodes and Predictors, the ``TrialStore`` for Trials.
    Fitted obj/result are written only if that store keeps artifacts at all
    (``ArtifactStore.stores_artifacts``); a Trial leaves none, so its store
    says so and nothing is persisted.

    *chained* says these jobs feed each other through ``job.flow`` — true
    only for Pipeline nodes. A job then waits until everything its edges
    reference is built (:class:`_Readiness`), and one still waiting when
    nothing else can run — its input failed, or was never built and isn't
    part of this run — is recorded as a ``'Blocked'`` error rather than left
    out. Leaf jobs (Trials, Predictors) aren't gated: a leaf whose node never
    built raises a ``KeyError`` out of the flow, caught and recorded as a prep
    error with the flow's own message.

    Nothing is handed to the flow after a job finishes. The artifact on disk
    is what the next job reads, and the flow loads it when asked. That makes
    ``store.stores_artifacts`` load-bearing wherever *chained* is set — which
    holds, since chained means Pipeline nodes and those go to a ``NodeStore``.

    *collectors* run on the jobs they match. Only Trials have any.

    Returns ``{(outer_idx, inner_idx, name): error_info}`` for every kind of
    job — the key is a job identity, which the ready-loop needs to keep a
    failed job from being redispatched forever.
    """
    gpu_id_list = gpu_id_list or []
    execution = _Execution(jobs, collectors, tracker, chained)
    tracker = execution.tracker
    router = _TrackerRouter(0, tracker)

    while ready := execution.ready():
        for job in ready:
            spec, outer_idx, inner_idx = job.spec, job.outer_idx, job.inner_idx
            matched = execution.matched(job)
            try:
                train_data, valid_data, test_data, ext_data, targets = _job_inputs(job, matched)
            except Exception as e:
                execution.fail(job, _failure_of(spec.edges, e))
                continue

            tracker.start(0, job.name, outer_idx, inner_idx)
            obj, result, info = _fit(store, spec, outer_idx, inner_idx, train_data, valid_data,
                                     router, gpu_id_list)
            if obj is None:
                execution.fail(job, info)
                continue
            execution.succeed(job, info)

            if matched:
                outcomes = _run_collectors(
                    matched, spec, obj, result, info,
                    train_data, valid_data, test_data, ext_data, targets,
                    outer_idx, inner_idx, router,
                )
                tracker.collect(job.name, outer_idx, inner_idx, outcomes)

    execution.fail_blocked()
    return execution.errors


def _execute_multi(jobs, n_jobs, store, gpu_id_list=None, collectors=None, tracker=None,
                   gpu_fallback_cpu=True, cpu_fallback_gpu=True, log_dir=None,
                   chained=False, log_name='worker'):
    """Run *jobs* to completion with a worker pool.

    *store*, *chained* and *collectors* mean exactly what they do in
    ``_execute_single``: the store that owns this kind of job's record
    (written to only if it keeps artifacts), whether these jobs feed each
    other through ``job.flow``, and whether Collectors run. *store* is handed
    to each ``ProcessWorker`` at spawn.

    Readiness is re-collected every dispatch cycle (``_collect_ready``),
    because a node's readiness changes as the nodes it reads complete. The
    check is a set lookup against :class:`_Readiness`, not the disk, and
    applies only when *chained* — for the same reasons as in
    ``_execute_single``, including recording jobs left blocked at the end.

    A finished job's artifact is never read back here. The parent only
    orchestrates; reading each worker's obj/result to hand to the flow made it
    accumulate every fitted model and every intermediate output of the whole
    execution, for the sake of a load the next job can do itself.

    Worker assignment prefers matching type: a free worker of the "wrong"
    type is handed to a ready job only when nothing of its own type is
    waiting. Because readiness is a fresh snapshot per cycle, a job
    dispatched by the GPU pass isn't visible to the CPU pass's "is anything
    of my own type still waiting" check within that same ``_try_dispatch``
    call — at worst an opportunistic cross-type dispatch is delayed one
    cycle, corrected on the next 'done'/'error' event.

    A worker dying is a normal outcome here, not an exception. ``wait()``
    reports a closed pipe as readable, so a worker killed by the OOM killer or
    a segfault in a native library surfaces as ``EOFError`` out of ``recv()``.
    That used to escape the dispatch loop entirely, which meant the shutdown
    below never ran and every *other* worker stayed blocked in its own
    ``recv()`` forever — daemon processes outlive nothing when the parent is a
    notebook kernel that never exits, so they sat there holding their memory
    and, for GPU workers, their CUDA context. The job in flight is recorded as
    a ``WorkerLost`` error instead, the connection leaves ``all_conns`` (EOF is
    a persistent state — polling it again would spin), and execution continues on
    whatever workers are left. If none are, the jobs that never got to run are
    recorded too, so the caller's ``len(jobs) - len(errors)`` still counts.

    Shutdown is in a ``finally`` for the same reason: the loop has several ways
    out that are not the normal one (a history write, a Collector push, a
    tracker call), and any of them reaching the end of the function decided
    whether the pool got cleaned up.

    Returns ``{(outer_idx, inner_idx, name): error_info}``, same shape and
    same reason as ``_execute_single``.
    """
    gpu_id_list = gpu_id_list or []
    n_gpu = min(len(gpu_id_list), n_jobs)
    n_threads = max(1, _available_cores() // n_jobs)
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)

    workers = []  # [(process, parent_conn)]
    for i in range(n_jobs):
        parent_conn, child_conn = _mp_ctx.Pipe()
        w = ProcessWorker(child_conn, collectors or [], store,
                          gpu_id=gpu_id_list[i] if i < n_gpu else None,
                          log_path=os.path.join(log_dir, f'{log_name}_{i}.log') if log_dir else None,
                          n_threads=n_threads)
        w.start()
        child_conn.close()
        workers.append((w, parent_conn))

    free_gpu = list(range(n_gpu))
    free_cpu = list(range(n_gpu, n_jobs))
    busy = {}         # conn -> Job
    push_errors = {}  # {(collector, node, outer_idx, inner_idx): outcome}
    execution = _Execution(jobs, collectors, tracker, chained, n_jobs)
    tracker = execution.tracker
    router = _TrackerRouter(0, tracker)
    all_conns = [conn for _, conn in workers]

    def _teardown():
        for _, conn in workers:
            try:
                conn.send(None)
            except Exception:
                pass
        for w, _ in workers:
            w.join(timeout=_JOIN_TIMEOUT)
            if w.is_alive():
                w.terminate()
                w.join(timeout=_JOIN_TIMEOUT)
        for _, conn in workers:
            try:
                conn.close()
            except Exception:
                pass

    def _worker_died(worker_idx, conn, reason):
        if conn in all_conns:
            all_conns.remove(conn)
        for pool in (free_gpu, free_cpu):
            if worker_idx in pool:
                pool.remove(worker_idx)
        job = busy.pop(conn, None)
        if job is not None:
            execution.fail(job, _failure(job.spec.edges, 'WorkerLost',
                                         f"worker {worker_idx} {reason}"), worker_idx)

    def _release(worker_idx, conn):
        del busy[conn]
        (free_gpu if worker_idx < n_gpu else free_cpu).append(worker_idx)

    def _collect_ready():
        gpu_ready, cpu_ready = [], []
        for job in execution.ready(busy.values()):
            (gpu_ready if job.need_gpu else cpu_ready).append(job)
        return gpu_ready, cpu_ready

    def _dispatch(job, worker_idx):
        try:
            payload = _ForkingPickler.dumps((job.spec, job.outer_idx, job.inner_idx,
                                             *_job_inputs(job, execution.matched(job))))
        except Exception as e:
            execution.fail(job, _failure_of(job.spec.edges, e), worker_idx)
            return
        _, conn = workers[worker_idx]
        busy[conn] = job
        try:
            conn.send_bytes(payload)
        except (EOFError, OSError):
            _worker_died(worker_idx, conn, 'died before its job could be sent')
            return
        del payload
        (free_gpu if worker_idx < n_gpu else free_cpu).remove(worker_idx)
        tracker.start(worker_idx, job.name, job.outer_idx, job.inner_idx)

    def _try_dispatch():
        gpu_ready, cpu_ready = _collect_ready()
        for job in gpu_ready:
            if free_gpu:
                _dispatch(job, free_gpu[0])
            elif free_cpu and not cpu_ready and gpu_fallback_cpu:
                _dispatch(job, free_cpu[0])
            else:
                break
        for job in cpu_ready:
            if free_cpu:
                _dispatch(job, free_cpu[0])
            elif free_gpu and not gpu_ready and cpu_fallback_gpu:
                _dispatch(job, free_gpu[0])
            else:
                break

    try:
        for worker_idx, (_, conn) in enumerate(workers):
            try:
                conn.recv()  # wait for 'ready'
            except (EOFError, OSError):
                _worker_died(worker_idx, conn, 'died before it was ready')

        _try_dispatch()

        while busy and all_conns:
            for conn in wait(all_conns):
                worker_idx = next(i for i, (_, c) in enumerate(workers) if c is conn)
                try:
                    msg_type, *data = conn.recv()
                except (EOFError, OSError):
                    _worker_died(worker_idx, conn, 'died with a job in flight')
                    _try_dispatch()
                    continue
                job = busy.get(conn)

                if msg_type in ('done', 'error'):
                    if job is None:
                        continue
                    _release(worker_idx, conn)
                    record = execution.succeed if msg_type == 'done' else execution.fail
                    record(job, data[0], worker_idx)
                    _try_dispatch()

                elif msg_type == 'collect':
                    coll_name, n, o, i, res = data
                    for c in execution.collectors:
                        if c.name == coll_name:
                            try:
                                c.push(n, o, i, res)
                            except Exception as e:
                                push_errors[(coll_name, n, o, i)] = _collect_error(
                                    c, 'push', e, n, o, i, router)
                            break

                elif msg_type == 'collect_hist':
                    n, o, i, outcomes = data
                    tracker.collect(n, o, i, [
                        push_errors.pop((oc['collector'], n, o, i), oc) for oc in outcomes
                    ])

                elif msg_type == 'progress':
                    tracker.progress(worker_idx, *data)
                elif msg_type in ('warning', 'info'):
                    tracker.message(worker_idx, data[0], typ=msg_type)

        if not all_conns:
            for job in execution.unfinished():
                execution.fail(job, _failure(job.spec.edges, 'WorkerLost',
                                             'no worker left to run it'))
        execution.fail_blocked()
    except KeyboardInterrupt:
        for w, _ in workers:
            w.terminate()
        raise
    finally:
        _teardown()

    return execution.errors


