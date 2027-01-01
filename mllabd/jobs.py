import contextlib
import json
import multiprocessing
import os
import re
import signal
import threading
from pathlib import Path

from mllabs._common import utc_now

from .process import serve

QUEUED, RUNNING, DONE, FAILED, STOPPED, INTERRUPTED = (
    'queued', 'running', 'done', 'failed', 'stopped', 'interrupted')
STOP_WAIT = 10
CLOSE_WAIT = 3
LOG_CHUNK = 1024 ** 2

_spawn = multiprocessing.get_context('spawn')


class Jobs:

    def __init__(self, project_path):
        self._project_path = str(Path(project_path).resolve())
        self.path = Path(self._project_path) / 'jobs'
        self._changed = threading.Condition(threading.RLock())
        self._queue = []
        self._process = None
        self._conn = None
        self._current = None
        self._ending = None
        self._progress = None
        self._closed = False
        for job in self.list():
            if job['status'] in (QUEUED, RUNNING):
                self._update(job['number'], status=INTERRUPTED, finished_at=utc_now())

    def _numbers(self):
        if not self.path.is_dir():
            return []
        return sorted(int(p.name) for p in self.path.iterdir()
                      if re.fullmatch(r'[1-9][0-9]*', p.name) and (p / 'job.json').is_file())

    def _read(self, number):
        path = self.path / str(number) / 'job.json'
        if not path.is_file():
            raise KeyError(f'No job {number}')
        return json.loads(path.read_text(encoding='utf-8'))

    def _write(self, job):
        path = self.path / str(job['number'])
        tmp = path / 'job.json.tmp'
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding='utf-8')
        tmp.replace(path / 'job.json')

    def _update(self, number, **fields):
        self._write({**self._read(number), **fields})

    def list(self):
        return [self._read(n) for n in self._numbers()]

    def log_path(self, number):
        return self.path / str(number) / 'log.txt'

    def get(self, number, after=0):
        with self._changed:
            job = self._read(number)
            job['progress'] = self._progress if number == self._current else None
        text = b''
        if self.log_path(number).is_file():
            with open(self.log_path(number), 'rb') as f:
                f.seek(after)
                text = f.read(LOG_CHUNK)
        if job['status'] in (QUEUED, RUNNING) or len(text) == LOG_CHUNK:
            text = text[:text.rfind(b'\n') + 1] or (text if len(text) == LOG_CHUNK else b'')
        return {**job, 'log': text.decode('utf-8', 'replace'), 'log_end': after + len(text)}

    def submit(self, kind, title, args):
        with self._changed:
            if self._closed:
                raise RuntimeError('The server is stopping')
            number = max(self._numbers(), default=0) + 1
            (self.path / str(number)).mkdir(parents=True, exist_ok=True)
            self._write({'number': number, 'kind': kind, 'title': title, 'args': args,
                         'status': QUEUED, 'created_at': utc_now(), 'started_at': None,
                         'finished_at': None, 'error': None, 'result': None})
            self._queue.append(number)
            self._advance()
            return number

    def _advance(self):
        if self._closed or self._current is not None or not self._queue:
            return
        if self._process is None:
            self._start()
        number = self._current = self._queue.pop(0)
        self._ending = self._progress = None
        job = self._read(number)
        self._write({**job, 'status': RUNNING, 'started_at': utc_now()})
        with contextlib.suppress(OSError):
            self._conn.send((number, job['kind'], job['args'], str(self.log_path(number))))

    def _start(self):
        self._conn, child = _spawn.Pipe()
        self._process = _spawn.Process(target=serve, args=(child, self._project_path), name='mllabd-jobs')
        self._process.start()
        child.close()
        threading.Thread(target=self._listen, args=(self._process, self._conn), daemon=True).start()

    def _listen(self, process, conn):
        with contextlib.suppress(EOFError, OSError):
            while True:
                kind, number, found = conn.recv()
                with self._changed:
                    if number != self._current:
                        continue
                    if kind == 'progress':
                        self._progress = found
                    else:
                        self._finish(**found)
        process.join()
        conn.close()
        with self._changed:
            if self._process is process:
                self._process = self._conn = None
                if self._current is not None:
                    self._finish(STOPPED if self._ending else FAILED, None if self._ending else {
                        'type': 'ProcessDied',
                        'message': f'The job process died (exit code {process.exitcode})'})
            self._changed.notify_all()

    def _finish(self, status, error=None, result=None):
        if status == STOPPED:
            status = self._ending or STOPPED
        number, self._current = self._current, None
        self._ending = self._progress = None
        self._update(number, status=status, finished_at=utc_now(), error=error, result=result)
        self._changed.notify_all()
        self._advance()

    def _interrupt(self):
        if os.name != 'posix':
            self._kill()
            return
        with contextlib.suppress(ProcessLookupError):
            os.kill(self._process.pid, signal.SIGINT)

    def _kill(self):
        if self._process is None:
            return
        if os.name == 'posix':
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._process.pid, signal.SIGKILL)
        self._process.kill()

    def stop(self, number):
        with self._changed:
            job = self._read(number)
            if number in self._queue:
                self._queue.remove(number)
                self._update(number, status=STOPPED, finished_at=utc_now())
            elif number == self._current:
                if self._ending is None:
                    self._ending = STOPPED
                    self._interrupt()
                    timer = threading.Timer(STOP_WAIT, self._kill_if_running, [number])
                    timer.daemon = True
                    timer.start()
            else:
                raise ValueError(f"Job {number} is not running, it is {job['status']}")

    def _kill_if_running(self, number):
        with self._changed:
            if self._current == number:
                self._kill()

    def restart(self):
        with self._changed:
            if self._current is not None:
                raise RuntimeError(f'Job {self._current} is running. Stop it first with: '
                                   f'mllabs stop {self._current}')
            self._kill()
            self._process = self._conn = None

    def close(self):
        with self._changed:
            self._closed = True
            for number in self._queue:
                self._update(number, status=INTERRUPTED, finished_at=utc_now())
            self._queue.clear()
            if self._current is not None:
                self._ending = INTERRUPTED
                self._interrupt()
                self._changed.wait_for(lambda: self._current is None, CLOSE_WAIT)
            process = self._process
            self._kill()
            if process is not None:
                self._changed.wait_for(lambda: self._process is not process, STOP_WAIT)
