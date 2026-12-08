"""SQLite database foundation for TrustRoute AI.

This module is intentionally limited to infrastructure:

* parse a supported ``DATABASE_URL`` into a resolved SQLite location;
* manage one explicit, thread-safe SQLite connection;
* create and verify the versioned base schema (``PRAGMA user_version``);
* expose transaction commit/rollback primitives.

Business-state persistence (Trust, Tasks, Attempts, ...) is implemented in a
later stage. Importing this module has no side effects and never opens or
creates a database file.
"""

import re
import sqlite3

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import urlsplit

from backend.core.config import BASE_DIR


SCHEMA_VERSION = 1
MEMORY_PATH = ":memory:"

_SQLITE_URL_PREFIX = "sqlite:///"
_SYNCHRONOUS_MODES = frozenset({"FULL", "NORMAL"})


class DatabaseError(RuntimeError):
    """Base class for database infrastructure failures."""


class DatabaseConfigurationError(DatabaseError, ValueError):
    """The configured database URL/location is unsupported or malformed."""


class DatabaseInitializationError(DatabaseError):
    """Opening or initializing the configured database failed."""


class DatabaseSchemaError(DatabaseError):
    """The database schema is unsupported, corrupt, or incomplete."""


class DatabaseConnectionError(DatabaseError):
    """An operation requires an open database connection."""


class DatabaseTransactionError(DatabaseError):
    """A transaction could not be started, committed, or nested safely."""


@dataclass(frozen=True)
class DatabaseLocation:
    """Resolved, side-effect-free description of a SQLite database location."""

    url: str
    path: str
    is_memory: bool


_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def parse_database_url(
    url: object,
    *,
    base_dir: Path | None = None,
) -> DatabaseLocation:
    """Parse one supported SQLite DATABASE_URL into a resolved location.

    Supported forms::

        sqlite:///./trustroute.db      (relative to the project root)
        sqlite:///data/trustroute.db   (relative to the project root)
        sqlite:///C:/data/trustroute.db (absolute Windows path)
        sqlite:////opt/trustroute.db   (absolute POSIX path)
        sqlite:///:memory:             (in-memory database)

    The returned location does not open or create anything.
    """

    if not isinstance(url, str):
        raise DatabaseConfigurationError("Database URL must be a string")

    raw = url.strip()

    if not raw or any(character in raw for character in "\r\n\t"):
        raise DatabaseConfigurationError("Database URL is malformed")

    if not raw.lower().startswith(_SQLITE_URL_PREFIX):
        raise DatabaseConfigurationError("Only SQLite database URLs are supported")

    try:
        parsed = urlsplit(raw)
    except ValueError:
        raise DatabaseConfigurationError("Database URL is malformed") from None

    if parsed.scheme.lower() != "sqlite":
        raise DatabaseConfigurationError("Only SQLite database URLs are supported")
    if parsed.netloc:
        raise DatabaseConfigurationError("SQLite database URLs cannot have an authority")
    if parsed.query or parsed.fragment:
        raise DatabaseConfigurationError(
            "SQLite database URL query parameters and fragments are unsupported"
        )
    if not parsed.path.startswith("/"):
        raise DatabaseConfigurationError("Database URL is malformed")

    value = parsed.path[1:]

    if value == MEMORY_PATH:
        return DatabaseLocation(url=raw, path=MEMORY_PATH, is_memory=True)

    if not value or value in {":", "file:"} or value.startswith("file:"):
        raise DatabaseConfigurationError("Database URL is malformed")

    # sqlite:////absolute/path and sqlite:///C:/absolute/path are absolute.
    if value.startswith("/"):
        candidate = Path(value)
    elif value.startswith("\\\\") or _DRIVE_PATH.match(value):
        candidate = Path(value)
    else:
        candidate = (Path(base_dir) if base_dir is not None else BASE_DIR) / value

    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        raise DatabaseConfigurationError("Database path cannot be resolved") from None

    if not resolved.name:
        raise DatabaseConfigurationError("Database URL is malformed")

    return DatabaseLocation(
        url=raw,
        path=str(resolved),
        is_memory=False,
    )


# Initial schema version 1. Column names follow the existing Pydantic models;
# serialized payloads are stored as JSON TEXT (see the Stage 4.6 design).
_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS controller_state (
        id              INTEGER PRIMARY KEY CHECK (id = 1),
        epoch           TEXT NOT NULL,
        started_at      TEXT NOT NULL,
        previous_epoch  TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nodes (
        node_id           TEXT PRIMARY KEY,
        identity_json     TEXT NOT NULL,
        trust_json        TEXT NOT NULL,
        runtime_json      TEXT NOT NULL,
        runtime_status    TEXT NOT NULL,
        trust_version     INTEGER NOT NULL CHECK (trust_version >= 0),
        registered_at     TEXT NOT NULL,
        updated_at        TEXT NOT NULL,
        last_heartbeat_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tasks (
        task_id                   TEXT PRIMARY KEY,
        request_json              TEXT NOT NULL,
        status                    TEXT NOT NULL CHECK (status IN (
            'queued', 'filtering', 'scheduled', 'running',
            'completed', 'failed', 'rejected', 'cancelled'
        )),
        task_version              INTEGER NOT NULL CHECK (task_version >= 0),
        priority                  INTEGER NOT NULL CHECK (priority BETWEEN 1 AND 10),
        created_at                TEXT NOT NULL,
        updated_at                TEXT NOT NULL,
        started_at                TEXT,
        finished_at               TEXT,
        selected_node_id          TEXT REFERENCES nodes(node_id),
        selected_trust_version    INTEGER CHECK (selected_trust_version >= 0),
        result_json               TEXT,
        error_code                TEXT,
        CHECK (
            (selected_node_id IS NULL) = (selected_trust_version IS NULL)
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS queue_entries (
        task_id      TEXT PRIMARY KEY REFERENCES tasks(task_id) ON DELETE CASCADE,
        priority     INTEGER NOT NULL CHECK (priority BETWEEN 1 AND 10),
        sequence     INTEGER NOT NULL UNIQUE CHECK (sequence >= 0),
        enqueued_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS attempts (
        attempt_id              TEXT PRIMARY KEY,
        task_id                 TEXT NOT NULL REFERENCES tasks(task_id),
        worker_id               TEXT NOT NULL REFERENCES nodes(node_id),
        controller_epoch        TEXT NOT NULL,
        selected_trust_version  INTEGER NOT NULL CHECK (selected_trust_version >= 0),
        status                  TEXT NOT NULL CHECK (status IN (
            'offered', 'running', 'completed', 'failed', 'cancelled', 'expired'
        )),
        created_at              TEXT NOT NULL,
        started_at              TEXT,
        finished_at             TEXT,
        expires_at              TEXT NOT NULL,
        result_digest           TEXT CHECK (
            result_digest IS NULL OR length(result_digest) = 64
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS receipts (
        attempt_id        TEXT PRIMARY KEY REFERENCES attempts(attempt_id),
        task_id           TEXT NOT NULL REFERENCES tasks(task_id),
        worker_id         TEXT NOT NULL REFERENCES nodes(node_id),
        controller_epoch  TEXT NOT NULL,
        status            TEXT NOT NULL CHECK (status IN ('completed', 'failed')),
        task_version      INTEGER NOT NULL CHECK (task_version >= 0),
        result_digest     TEXT NOT NULL CHECK (length(result_digest) = 64),
        accepted_at       TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        event_id          TEXT PRIMARY KEY,
        timestamp         TEXT NOT NULL,
        actor_id          TEXT,
        actor_type        TEXT NOT NULL,
        action            TEXT NOT NULL,
        attempted_action  TEXT,
        node_id           TEXT,
        previous_status   TEXT,
        new_status        TEXT,
        previous_version  INTEGER CHECK (previous_version >= 0),
        new_version       INTEGER CHECK (new_version >= 0),
        reason            TEXT,
        outcome           TEXT NOT NULL CHECK (outcome IN ('SUCCESS', 'FAILURE')),
        error_code        TEXT,
        request_id        TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_tasks_status
        ON tasks(status)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_tasks_created
        ON tasks(created_at, task_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_queue_order
        ON queue_entries(priority DESC, sequence ASC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_attempts_task
        ON attempts(task_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_attempts_status
        ON attempts(status)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_attempts_epoch
        ON attempts(controller_epoch)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_receipts_task
        ON receipts(task_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_timestamp
        ON audit_events(timestamp)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_action
        ON audit_events(action)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_node
        ON audit_events(node_id)
    """,
)

_SCHEMA_COLUMNS: Mapping[str, frozenset[str]] = {
    "controller_state": frozenset({
        "id", "epoch", "started_at", "previous_epoch",
    }),
    "nodes": frozenset({
        "node_id", "identity_json", "trust_json", "runtime_json",
        "runtime_status", "trust_version", "registered_at", "updated_at",
        "last_heartbeat_at",
    }),
    "tasks": frozenset({
        "task_id", "request_json", "status", "task_version", "priority",
        "created_at", "updated_at", "started_at", "finished_at",
        "selected_node_id", "selected_trust_version", "result_json",
        "error_code",
    }),
    "queue_entries": frozenset({
        "task_id", "priority", "sequence", "enqueued_at",
    }),
    "attempts": frozenset({
        "attempt_id", "task_id", "worker_id", "controller_epoch",
        "selected_trust_version", "status", "created_at", "started_at",
        "finished_at", "expires_at", "result_digest",
    }),
    "receipts": frozenset({
        "attempt_id", "task_id", "worker_id", "controller_epoch", "status",
        "task_version", "result_digest", "accepted_at",
    }),
    "audit_events": frozenset({
        "event_id", "timestamp", "actor_id", "actor_type", "action",
        "attempted_action", "node_id", "previous_status", "new_status",
        "previous_version", "new_version", "reason", "outcome",
        "error_code", "request_id",
    }),
}


class Database:
    """One explicit, thread-safe SQLite connection with transaction support."""

    def __init__(
        self,
        location: DatabaseLocation,
        *,
        busy_timeout_ms: int = 5000,
        synchronous: str = "FULL",
    ):
        if not isinstance(location, DatabaseLocation):
            raise DatabaseConfigurationError("Invalid database location")
        if (
            type(busy_timeout_ms) is not int
            or busy_timeout_ms < 0
        ):
            raise DatabaseConfigurationError("Invalid database busy timeout")
        if synchronous not in _SYNCHRONOUS_MODES:
            raise DatabaseConfigurationError("Invalid database durability mode")

        self._location = location
        self._busy_timeout_ms = busy_timeout_ms
        self._synchronous = synchronous
        self._connection: sqlite3.Connection | None = None
        self._lock = RLock()
        self._transaction_active = False

    @classmethod
    def from_url(
        cls,
        url: object,
        *,
        base_dir: Path | None = None,
        busy_timeout_ms: int = 5000,
        synchronous: str = "FULL",
    ) -> "Database":
        return cls(
            parse_database_url(url, base_dir=base_dir),
            busy_timeout_ms=busy_timeout_ms,
            synchronous=synchronous,
        )

    @property
    def location(self) -> DatabaseLocation:
        return self._location

    @property
    def url(self) -> str:
        return self._location.url

    @property
    def path(self) -> str:
        return self._location.path

    @property
    def is_memory(self) -> bool:
        return self._location.is_memory

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connection is not None

    @property
    def in_transaction(self) -> bool:
        with self._lock:
            return self._transaction_active

    @property
    def schema_version(self) -> int:
        with self._lock:
            return self._read_user_version()

    def connect(self) -> "Database":
        """Open and configure the connection. Does not create the schema."""

        with self._lock:
            if self._connection is not None:
                return self

            path = self._location.path

            if not self._location.is_memory:
                try:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                except OSError:
                    raise DatabaseInitializationError(
                        "Unable to prepare the database location"
                    ) from None

            connection: sqlite3.Connection | None = None
            try:
                connection = sqlite3.connect(
                    path,
                    timeout=self._busy_timeout_ms / 1000,
                    isolation_level=None,
                    check_same_thread=False,
                )
                connection.execute(
                    f"PRAGMA busy_timeout = {self._busy_timeout_ms}"
                )
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute(
                    f"PRAGMA synchronous = {self._synchronous}"
                )

                if not self._location.is_memory:
                    journal = connection.execute(
                        "PRAGMA journal_mode = WAL"
                    ).fetchone()
                    if journal is None or str(journal[0]).lower() != "wal":
                        raise sqlite3.OperationalError("WAL unavailable")
            except sqlite3.Error:
                if connection is not None:
                    try:
                        connection.close()
                    except sqlite3.Error:
                        pass
                raise DatabaseInitializationError(
                    "Unable to initialize the database"
                ) from None

            self._connection = connection
            return self

    def initialize(self) -> "Database":
        """Open the connection and create/verify the versioned schema."""

        with self._lock:
            self.connect()
            version = self._read_user_version()

            if version == SCHEMA_VERSION:
                self._verify_schema()
                return self

            if version != 0:
                raise DatabaseSchemaError("Unsupported database schema version")

            with self.transaction():
                for statement in _SCHEMA_STATEMENTS:
                    self.execute(statement)
                self.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

            self._verify_schema()
            return self

    def close(self) -> None:
        """Close the connection explicitly. Repeated calls are harmless."""

        with self._lock:
            if self._transaction_active:
                raise DatabaseTransactionError(
                    "Cannot close a database during an active transaction"
                )
            connection = self._connection
            self._connection = None
            if connection is not None:
                try:
                    connection.close()
                except sqlite3.Error:
                    raise DatabaseInitializationError(
                        "Unable to close the database"
                    ) from None

    @contextmanager
    def transaction(self) -> Iterator["Database"]:
        """Run one serialized write transaction with commit/rollback.

        Nested transactions are rejected rather than emulated with ambiguous
        semantics. The connection lock is held for the whole transaction, so
        connection use from other threads cannot interleave.
        """

        with self._lock:
            connection = self._require_connection()

            if self._transaction_active:
                raise DatabaseTransactionError(
                    "Nested database transactions are not supported"
                )

            try:
                connection.execute("BEGIN IMMEDIATE")
            except sqlite3.Error:
                raise DatabaseTransactionError(
                    "Unable to begin a database transaction"
                ) from None

            self._transaction_active = True

            try:
                yield self
            except BaseException:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            else:
                try:
                    connection.execute("COMMIT")
                except sqlite3.Error:
                    try:
                        connection.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise DatabaseTransactionError(
                        "Unable to commit a database transaction"
                    ) from None
            finally:
                self._transaction_active = False

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> sqlite3.Cursor:
        """Execute one statement under the connection lock."""

        if not isinstance(sql, str) or not sql.strip():
            raise DatabaseError("Invalid database statement")

        with self._lock:
            connection = self._require_connection()
            return connection.execute(sql, parameters)

    def executemany(
        self,
        sql: str,
        parameters: Sequence[Sequence[Any]],
    ) -> sqlite3.Cursor:
        if not isinstance(sql, str) or not sql.strip():
            raise DatabaseError("Invalid database statement")

        with self._lock:
            connection = self._require_connection()
            return connection.executemany(sql, parameters)

    def fetchone(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> tuple[Any, ...] | None:
        return self.execute(sql, parameters).fetchone()

    def fetchall(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[tuple[Any, ...]]:
        return self.execute(sql, parameters).fetchall()

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise DatabaseConnectionError("Database connection is not open")
        return self._connection

    def _read_user_version(self) -> int:
        connection = self._require_connection()
        try:
            row = connection.execute("PRAGMA user_version").fetchone()
        except sqlite3.Error:
            raise DatabaseSchemaError(
                "Unable to read the database schema version"
            ) from None

        if row is None or type(row[0]) is not int or row[0] < 0:
            raise DatabaseSchemaError("Invalid database schema version")

        return row[0]

    def _verify_schema(self) -> None:
        connection = self._require_connection()

        try:
            rows = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        except sqlite3.Error:
            raise DatabaseSchemaError("Unable to inspect the database schema") from None

        tables = {row[0] for row in rows}

        for table, expected_columns in _SCHEMA_COLUMNS.items():
            if table not in tables:
                raise DatabaseSchemaError("Database schema is incomplete")

            columns = {
                row[1]
                for row in connection.execute(
                    f"PRAGMA table_info({table})"
                ).fetchall()
            }

            if columns != expected_columns:
                raise DatabaseSchemaError("Database schema is incompatible")

    def __enter__(self) -> "Database":
        return self.initialize()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
