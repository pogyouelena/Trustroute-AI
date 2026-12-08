"""Single-Controller ownership for a file-backed SQLite database.

The SQLite file itself is not used as an ownership primitive here: an OS-level
exclusive lock is held on a sibling lock file for the whole Controller lifespan.
This is deliberately conservative and only proves that another Controller
process is not sharing the supported deployment; it is not a distributed lock.
"""

import os
from pathlib import Path
from threading import Lock as ThreadLock

from backend.database.db import Database


class ControllerOwnershipError(RuntimeError):
    """Another active Controller owns this database."""


_LOCAL_GUARDS: dict[str, "ControllerOwnershipGuard"] = {}
_LOCAL_GUARDS_LOCK = ThreadLock()


def _lock_path_for(database: Database) -> str | None:
    if database.is_memory:
        return None
    database_path = Path(database.path)
    return str(database_path.with_name(database_path.name + ".controller.lock"))


def _ownership_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


class ControllerOwnershipGuard:
    """Hold an exclusive Controller ownership lock for one database location.

    The guard must be acquired before recovery mutations and released only after
    the database connection is closed. A lock-file path is not evidence of
    ownership by itself; the OS lock and the attached file handle are.
    """

    def __init__(self, database: Database):
        if not isinstance(database, Database):
            raise TypeError("database must be a Database")
        self._database = database
        self._lock_path = _lock_path_for(database)
        self._file = None
        self._active = False
        self._key: str | None = None

    @property
    def lock_path(self) -> str | None:
        return self._lock_path

    @property
    def active(self) -> bool:
        return self._active

    def acquire(self) -> "ControllerOwnershipGuard":
        if self._active:
            return self
        if self._lock_path is None:
            # In-memory databases cannot be shared across processes. The
            # application-level lifecycle guard still serializes this process.
            self._active = True
            return self

        lock_path = Path(self._lock_path)
        key = _ownership_key(str(lock_path))

        with _LOCAL_GUARDS_LOCK:
            if key in _LOCAL_GUARDS:
                raise ControllerOwnershipError(
                    "A Controller already owns this database"
                )
            _LOCAL_GUARDS[key] = self

        file = None
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            file = lock_path.open("a+b")
            file.seek(0)
            if file.read(1) == b"":
                file.seek(0)
                file.write(b"\0")
                file.flush()
            file.seek(0)
            self._acquire_os_lock(file)
        except ControllerOwnershipError:
            self._release_local(key)
            if file is not None:
                file.close()
            raise
        except OSError:
            self._release_local(key)
            if file is not None:
                file.close()
            raise ControllerOwnershipError(
                "Unable to acquire Controller database ownership"
            ) from None

        self._file = file
        self._key = key
        self._active = True
        return self

    def release(self) -> None:
        if not self._active:
            return
        file = self._file
        self._file = None
        self._active = False
        try:
            if file is not None:
                try:
                    self._release_os_lock(file)
                finally:
                    file.close()
        finally:
            if self._key is not None:
                self._release_local(self._key)
                self._key = None

    @staticmethod
    def _acquire_os_lock(file) -> None:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ControllerOwnershipError(
                    "A Controller already owns this database"
                ) from None
            return

        import fcntl

        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ControllerOwnershipError(
                "A Controller already owns this database"
            ) from None

    @staticmethod
    def _release_os_lock(file) -> None:
        if os.name == "nt":
            import msvcrt

            try:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return

        import fcntl

        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def _release_local(self, key: str) -> None:
        with _LOCAL_GUARDS_LOCK:
            if _LOCAL_GUARDS.get(key) is self:
                del _LOCAL_GUARDS[key]

    def __enter__(self) -> "ControllerOwnershipGuard":
        return self.acquire()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
