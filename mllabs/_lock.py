import functools
import inspect
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

from ._common import utc_now
from ._logger import resolve_logger

LOCK_FILE = '__lock'
LOCK_WAIT = 10

if os.name == 'nt':
    import msvcrt

    _LOCK_OFFSET = 1 << 30

    def _try_lock(fd):
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(fd):
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fd):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)


class LockedError(RuntimeError):
    """Another operation is changing this Experimenter or Trainer."""


class OperationLock:
    def __init__(self, path):
        self.file = Path(path) / LOCK_FILE
        self._thread = None

    @contextmanager
    def hold(self, operation, owner, wait=0):
        if self._thread == threading.get_ident():
            yield False
            return
        fd = self._acquire(operation, owner, time.monotonic() + wait)
        self._thread = threading.get_ident()
        try:
            yield True
        finally:
            self._thread = None
            _unlock(fd)
            os.close(fd)

    def _acquire(self, operation, owner, deadline):
        while True:
            fd = os.open(self.file, os.O_RDWR | os.O_CREAT, 0o666)
            if not _try_lock(fd):
                os.close(fd)
                if time.monotonic() < deadline:
                    time.sleep(0.02)
                    continue
                raise LockedError(
                    f"{owner} is in use, so {operation!r} cannot start: {self._holder()}")
            if self._is_current_file(fd):
                break
            os.close(fd)
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({'pid': os.getpid(), 'operation': operation,
                                 'started_at': utc_now()}).encode())
        return fd

    def _is_current_file(self, fd):
        try:
            return os.path.samestat(os.fstat(fd), os.stat(self.file))
        except FileNotFoundError:
            return False

    def _holder(self):
        try:
            h = json.loads(self.file.read_text())
            return f"process {h['pid']} is running {h['operation']!r} since {h['started_at']}"
        except (OSError, ValueError):
            return "another process is running an operation"


@contextmanager
def removing(path, owner):
    path = Path(path)
    if not path.is_dir():
        yield
        return
    lock = OperationLock(path)
    with lock.hold('remove', owner):
        for child in path.iterdir():
            if child == lock.file:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        yield
    with suppress(OSError):
        lock.file.unlink()
        path.rmdir()


def operation(method):
    signature = inspect.signature(method)

    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        given = signature.bind(self, *args, **kwargs).arguments
        with self._operation(method.__name__, given.get('logger')):
            return method(self, *args, **kwargs)
    return locked


class OperationMixin:
    @contextmanager
    def _operation(self, name, logger=None):
        owner = f"{type(self).__name__} {self.name!r}"
        meta = self._store.fetch() if self._store.stored_at(self.path) else None
        if meta is None:
            raise RuntimeError(f"{owner} no longer exists at {self.path}")
        with self._lock.hold(name, owner) as outermost:
            if not outermost:
                yield
                return
            if not self._is_current():
                self._reopen()
                resolve_logger(logger).info(f"{owner} was changed elsewhere, reopened")
            self._store.set('change_id', None)
            try:
                yield
            finally:
                self._mark_changed()

    def _is_current(self):
        return (self._change_id is not None and self._store.stored_at(self.path)
                and (self._store.fetch() or {}).get('change_id') == self._change_id)

    def _mark_changed(self):
        self._change_id = uuid.uuid4().hex
        self._store.set('change_id', self._change_id)
