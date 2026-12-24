import os
import sys
import contextlib


def _start_native_redirect(log_path):
    """Redirect the calling process's OS-level stdout/stderr (fd 1/2) to
    *log_path*, capturing native library chatter (TensorFlow, LightGBM,
    CatBoost, cuDNN/XLA) written directly to the fd. Split into start/stop so
    ``open_os_log``/``close_os_log`` can hold the state open across multiple
    separate runs, rather than scoping a redirect to a single call.

    The calling process may also write progress/log output the user is meant
    to see over real stdout (e.g. ``DefaultLogger``'s progress bars via
    ``sys.stdout.write``/``print``). So before fd 1/2 are redirected to the
    log file, ``sys.stdout``/``sys.stderr`` are rebound to a duplicate of the
    original fd — Python-level output keeps reaching the real console, while
    only native C-level writes (which bypass those Python objects and hit fd
    1/2 directly) land in the log file.

    Returns:
        dict: Opaque state to pass to :func:`_stop_native_redirect`.
    """
    log_path = str(log_path)
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    saved_out_fd = os.dup(1)
    saved_err_fd = os.dup(2)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = os.fdopen(saved_out_fd, 'w')
    sys.stderr = os.fdopen(saved_err_fd, 'w')
    with  open(log_path, 'w') as log_f:
        os.dup2(log_f.fileno(), 1)
        os.dup2(log_f.fileno(), 2)
    return {
        'saved_out_fd': saved_out_fd, 'saved_err_fd': saved_err_fd,
        'orig_stdout': orig_stdout, 'orig_stderr': orig_stderr, 'log_f': log_f,
    }


def _stop_native_redirect(state):
    """Undo :func:`_start_native_redirect` — restore fd 1/2 and sys.stdout/stderr."""
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(state['saved_out_fd'], 1)
    os.dup2(state['saved_err_fd'], 2)
    sys.stdout.close()  # closes saved_out_fd
    sys.stderr.close()  # closes saved_err_fd
    sys.stdout = state['orig_stdout']
    sys.stderr = state['orig_stderr']
    state['log_f'].close()


class OsLogMixin:
    _os_log_state = None

    def open_os_log(self, log_path=None):
        """Start capturing this process's OS-level stdout/stderr — native
        library chatter (TensorFlow, LightGBM, CatBoost, cuDNN/XLA) written
        directly to fd 1/2, which would otherwise pollute the console.

        This only toggles OS-level log capture, independent of anything else
        on the object. A run with ``n_jobs=1`` happens in this same process,
        so its native chatter is captured directly by this redirect. With
        ``n_jobs>1`` each worker's own chatter goes to
        ``{path}/__worker_logs/worker_{i}.log`` — for an Experimenter only
        while capture is open, for a Trainer always.

        Call :meth:`close_os_log` to stop and restore the console. See also
        :meth:`os_log` for a context-manager form.

        Args:
            log_path: File to write to. Default:
                ``{path}/__worker_logs/master.log``.
        """
        if self._os_log_state is not None:
            raise RuntimeError("OS log capture is already open")
        if log_path is None:
            log_path = self.path / '__worker_logs' / 'master.log'
        self._os_log_state = _start_native_redirect(log_path)

    def close_os_log(self):
        """Stop OS-level stdout/stderr capture started by :meth:`open_os_log`."""
        if self._os_log_state is None:
            return
        _stop_native_redirect(self._os_log_state)
        self._os_log_state = None

    @contextlib.contextmanager
    def os_log(self, log_path=None):
        """Context manager form of :meth:`open_os_log`/:meth:`close_os_log`.

        Usage::

            with e.os_log():
                e.build(n_jobs=1)
                e.exp(n_jobs=4)
        """
        self.open_os_log(log_path)
        try:
            yield
        finally:
            self.close_os_log()

    def get_worker_logs(self, worker=None):
        """Native (OS-level stdout/stderr) output captured from past runs
        (see :meth:`open_os_log`/:meth:`os_log`).

        Each worker of a multi-worker run (``n_jobs > 1``) writes
        ``{path}/__worker_logs/worker_{i}.log``, or ``predictor_{i}.log`` when
        a Trainer runs its Predictors; this process's own (master) output goes
        to ``__worker_logs/master.log``. A later run overwrites the files it
        writes.

        Args:
            worker: ``int`` for a per-worker log, ``'predictor_{i}'`` for a
                Predictor worker's, ``'master'`` for this process's own log,
                or ``None`` for all.

        Returns:
            dict mapping worker index (``int``) / ``'predictor_{i}'`` /
            ``'master'`` to captured text, or a single string if *worker* is
            given. Empty if nothing was captured.
        """
        log_dir = self.path / '__worker_logs'
        if worker is not None:
            f = log_dir / (f'{worker}.log' if isinstance(worker, str) else f'worker_{worker}.log')
            return f.read_text() if f.exists() else ''
        if not log_dir.exists():
            return {}
        logs = {
            int(f.stem.split('_')[1]): f.read_text()
            for f in sorted(log_dir.glob('worker_*.log'))
        }
        logs.update((f.stem, f.read_text()) for f in sorted(log_dir.glob('predictor_*.log')))
        master_f = log_dir / 'master.log'
        if master_f.exists():
            logs['master'] = master_f.read_text()
        return logs
