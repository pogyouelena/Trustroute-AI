import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values
from pydantic import ValidationError

from backend.audit.audit_models import AuditEvent
from backend.core.config import ADMIN_TOKEN_CONFIG_KEY, BASE_DIR, ENV_FILE, load_node_secrets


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
        if isinstance(sensitive_values, str):
            raise TypeError("Pass an iterable of protected credential strings")
        protected = _configured_sensitive_values(env_file)
        for value in sensitive_values:
            if not isinstance(value, str):
                raise TypeError("Protected credentials must be strings")
            if value:
                protected.add(value)
        self._sensitive_values = frozenset(protected)

    def write(self, event: AuditEvent) -> None:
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
            for value in self._sensitive_values
        ):
            raise AuditWriteError("Audit event contains a protected credential")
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
