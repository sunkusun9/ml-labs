import contextlib
import gc
import os
import queue
import signal
import sys
import threading
import time
import traceback

from mllabs import Project
from mllabs._common import utc_now
from mllabs._logger import DefaultLogger

from .records import as_text

SEND_EVERY = 0.2


class JobLogger(DefaultLogger):

    def __init__(self, log, send):
        super().__init__(level=['info', 'warning', 'progress'])
        self._log = log
        self._send = send
        self._sent = (0, None)

    def _write(self, msg):
        self._log.write(f'{msg}\n')

    def warning(self, msg):
        super().warning(f'warning: {msg}')

    def _redraw(self):
        at, total = self._sent
        now, first = time.monotonic(), dict(self._sessions.get(0) or {})
        if first == total and now - at < SEND_EVERY:
            return
        self._sent = (now, first)
        self._send({
            'done': first.get('current'), 'total': first.get('total'),
            'workers': [s['title'] + (f" {s['current']}/{s['total']}" if s['current'] else '')
                        for i, s in sorted(self._sessions.items()) if i and s['title']],
        })


@contextlib.contextmanager
def _output_to(log):
    saved = os.dup(1), os.dup(2)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for to, fd in enumerate(saved, 1):
            os.dup2(fd, to)
            os.close(fd)


def _failed(what, names, experimenter):
    if names:
        raise JobFailed(f"{len(names)} {what} failed: {', '.join(sorted(names))}. "
                        f"See the reasons with: mllabs errors {experimenter}")


class JobFailed(Exception):
    pass


def _build(project, experimenter, nodes, rebuild, n_jobs, gpu):
    started = utc_now()
    project.build(experimenter, nodes=nodes, rebuild=rebuild, n_jobs=n_jobs, gpu_id_list=gpu)
    store = project._experimenter_records(experimenter).node_store
    _failed('node(s)', {r['node_name'] for r in store.get_hist()
                        if r['status'] == 'error' and r['recorded_at'] >= started}, experimenter)


def _exp(project, experimenter, trials, n_jobs, gpu):
    if trials is None:
        trials = project.pending_trials(experimenter)
        if not trials:
            print('No Trial is pending')
            return
    project.exp(experimenter, trials, n_jobs=n_jobs, gpu_id_list=gpu)
    errors = project.trials.get_hist(experimenter=experimenter, status='error')
    _failed('Trial(s)', {r['trial_name'] for r in errors} & set(trials), experimenter)


def _probe(project, name, code, params):
    record = project.probes.run(name, code, **params)
    return {'probe': f'probe:{name}/{record.number}',
            'values': {k: as_text(v) for k, v in record._shown().items()}}


RUNS = {'build': _build, 'exp': _exp, 'probe': _probe}


def _end():
    if os.name == 'posix':
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(1)


def serve(conn, path):
    if os.name == 'posix':
        os.setsid()
    interruptible = False

    def interrupted(*_):
        nonlocal interruptible
        if interruptible:
            interruptible = False
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupted)
    sys.stdout.reconfigure(line_buffering=True, encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    jobs = queue.Queue()

    def receive():
        while True:
            try:
                jobs.put(conn.recv())
            except (EOFError, OSError):
                _end()

    threading.Thread(target=receive, daemon=True).start()
    project = None
    while True:
        number, kind, args, log_path = jobs.get()
        status, error, result = 'done', None, None
        with open(log_path, 'a', encoding='utf-8', errors='replace', buffering=1) as log, _output_to(log):
            DefaultLogger._instance = JobLogger(
                log, lambda progress: conn.send(('progress', number, progress)))
            try:
                interruptible = True
                if project is None:
                    project = Project(path)
                result = RUNS[kind](project, **args)
                interruptible = False
            except KeyboardInterrupt:
                status = 'stopped'
            except BaseException as e:
                interruptible = False
                status, error = 'failed', {'type': type(e).__name__, 'message': str(e)}
                if isinstance(e, KeyError) and e.args:
                    error['message'] = str(e.args[0])
                if not isinstance(e, JobFailed):
                    traceback.print_exc()
            interruptible = False
        DefaultLogger._instance = None
        gc.collect()
        conn.send(('finished', number, {'status': status, 'error': error, 'result': result}))
