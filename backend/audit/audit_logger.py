import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values
from pydantic import ValidationError

from backend.audit.audit_models import AuditEvent
from backend.core.config import ADMIN_TOKEN_CONFIG_KEY, BASE_DIR, ENV_FILE, load_node_secrets
from backend.database.repository import (
    RepositoryAuditEventConflict,
    SQLiteRepository,
)


DEFAULT_AUDIT_LOG_PATH = BASE_DIR / "logs" / "security-audit.jsonl"
_SENSITIVE_KEYS = (ADMIN_TOKEN_CONFIG_KEY, "WORKER_NODE_SECRET", "LLM_API_KEY", "OPENAI_API_KEY")
_APPEND_LOCK = Lock()


class AuditWriteError(RuntimeError):
    """Durable persistence is unconfirmed, so some bytes may already exist."""


class AuditLogger(ABC):
    @abstractmethod
    def write(self, event: AuditEvent) -> None:
        """Persist a validated event or raise AuditWriteError."""


def _configured_sensitive_values(env_file: Path) -> set[str]:
    try:
        settings = dotenv_values(env_file, interpolate=False)
        worker_settings = dotenv_values(env_file.with_name(".env.worker"), interpolate=False)
        active_node_secrets = load_node_secrets(env_file=env_file)
        file_node_secrets = load_node_secrets(env_file=env_file, environ={})
    except (OSError, ValueError):
        raise AuditWriteError("Unable to load audit credential protection settings") from None

    values = set(active_node_secrets.values()) | set(file_node_secrets.values())
    for source in (settings, worker_settings, os.environ):
        for key in _SENSITIVE_KEYS:
            value = source.get(key)
            if value:
                values.add(value)
    return values


def _protected_values(
    env_file: Path,
    sensitive_values: Iterable[str],
) -> frozenset[str]:
    protected = _configured_sensitive_values(env_file)
    if isinstance(sensitive_values, str):
        raise TypeError("Pass an iterable of protected credential strings")
    for value in sensitive_values:
        if not isinstance(value, str):
            raise TypeError("Protected credentials must be strings")
        if value:
            protected.add(value)
    return frozenset(protected)


def _validated_event(
    event: AuditEvent,
    protected_values: frozenset[str],
) -> AuditEvent:
    if not isinstance(event, AuditEvent):
        raise AuditWriteError("Expected an AuditEvent")
    try:
        event = AuditEvent.model_validate(event)
    except ValidationError:
        raise AuditWriteError("Invalid audit event") from None

    payload = event.model_dump_json()
    request_hex = event.request_id.hex if event.request_id is not None else ""
    if any(
        value in payload or value in event.event_id.hex or value in request_hex
        for value in protected_values
    ):
        raise AuditWriteError("Audit event contains a protected credential")
    return event


class JSONLAuditLogger(AuditLogger):
    """Append security events independently of business state changes.

    Recreate the writer when protected credentials change. Callers should surface
    write failures and reconcile by event ID before retrying an uncertain append.
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_AUDIT_LOG_PATH,
        *,
        fsync: bool = True,
        env_file: Path = ENV_FILE,
        sensitive_values: Iterable[str] = (),
    ):
        self._path = Path(path)
        self._fsync = fsync
        self._sensitive_values = _protected_values(env_file, sensitive_values)

    def write(self, event: AuditEvent) -> None:
        event = _validated_event(event, self._sensitive_values)

        payload = event.model_dump_json()
        record = (payload + "\n").encode("utf-8")

        with _APPEND_LOCK:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a+b") as stream:
                    if stream.seek(0, os.SEEK_END):
                        stream.seek(-1, os.SEEK_END)
                        if stream.read(1) != b"\n":
                            raise AuditWriteError("Audit log has an unterminated final line")
                    if stream.write(record) != len(record):
                        raise AuditWriteError("Incomplete audit event write")
                    stream.flush()
                    if self._fsync:
                        os.fsync(stream.fileno())
            except OSError:
                raise AuditWriteError("Unable to append audit event") from None


class SQLiteAuditLogger(AuditLogger):
    """Append validated events to the lifecycle-owned SQLite repository.

    SQLite is the primary durable audit store. The logger does not open a second
    connection and does not mirror to JSONL automatically. An explicit JSONL
    logger injected into ``create_app`` remains a deliberate override for tests
    and embedding.
    """

    def __init__(
        self,
        repository: SQLiteRepository,
        *,
        env_file: Path = ENV_FILE,
        sensitive_values: Iterable[str] = (),
    ):
        if not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")
        self._repository = repository
        self._sensitive_values = _protected_values(env_file, sensitive_values)
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def activate(self) -> None:
        self._active = True

    def invalidate(self) -> None:
        self._active = False

    def write(self, event: AuditEvent) -> None:
        event = _validated_event(event, self._sensitive_values)
        if not self._active:
            raise AuditWriteError("Audit storage is not active")
        if not self._repository.database.connected:
            raise AuditWriteError("Audit storage is unavailable")
        try:
            self._repository.save_audit_event(event)
        except RepositoryAuditEventConflict:
            raise AuditWriteError(
                "Audit event conflicts with durable history"
            ) from None
        except Exception:
            raise AuditWriteError("Unable to persist audit event") from None
