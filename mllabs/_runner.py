from pathlib import Path

from ._data_wrapper import wrap
from ._lock import OperationLock, OperationMixin
from ._os_log import OsLogMixin
from ._pipeline import split_inputs_changed


class Runner(OperationMixin, OsLogMixin):

    STORE = None

    def _bind(self, path, name, datastore, data, data_version, splitter_params, cache, code):
        self.name = name
        self.code = code
        self.datastore = datastore
        self.data_name = data
        self.data_version = datastore.resolve_version(data, data_version)
        self.data = wrap(datastore.get(data, self.data_version))
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.splitter_params = splitter_params if splitter_params is not None else {}
        self.cache = cache
        self._store = self.STORE(self.path)
        self._lock = OperationLock(self.path)

    @property
    def _flows(self):
        raise NotImplementedError

    @property
    def _worker_log_dir(self):
        return self.path / '__worker_logs'

    def _make_node_jobs(self, node_names, gpu_id_list=None):
        """One Job per fold that still needs each node.

        Skip decisions live here, not in the executor: it only orders dispatch
        among what is left, and records what it could not reach as blocked.
        """
        from ._executor import Job
        from .adapter import needs_gpu

        jobs = []
        for name in node_names:
            spec = self.pipeline.get_node_spec(name)
            need_gpu = bool(gpu_id_list) and needs_gpu(spec)
            jobs.extend(Job(name, spec, flow.outer_idx, flow.inner_idx, flow, need_gpu=need_gpu)
                        for flow in self._flows if flow.status(name) != 'built')
        return jobs

    def _run_jobs(self, jobs, store, tracker, n_jobs, log_name='worker', **options):
        from ._executor import _execute_multi, _execute_single

        if n_jobs > 1:
            return _execute_multi(jobs, n_jobs, store, tracker=tracker,
                                  log_dir=self._worker_log_dir, log_name=log_name, **options)
        return _execute_single(jobs, store, tracker=tracker, **options)

    def _data_change(self, version):
        old = self.datastore.since(self.data_name, self.data_version)
        new = self.datastore.since(self.data_name, version)
        splits = split_inputs_changed(self.splitter_params, old, new)
        nodes = (set(self.pipeline.topo_order()) if splits
                 else self.pipeline.data_stale_nodes(old[1], new[1]))
        return splits, nodes, old[1], new[1]
