"""Typed SQLite repository foundation for TrustRoute AI.

Stage 4.6.2 adds Node, Trust, and Runtime persistence. Task, Attempt, Receipt,
and Audit persistence are intentionally out of scope.

The repository never accepts or stores Worker secrets, HMAC material, API
keys, or administrator tokens. It serializes only the canonical Pydantic
models already used by the in-memory registries.
"""

import sqlite3

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.core.config import load_database_url
from backend.database.db import (
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
    DatabaseError,
)
from backend.models.identity import NodeIdentity
from backend.models.node import ComputeNode
from backend.models.result import TaskResult
from backend.models.runtime_state import NodeRuntime
from backend.models.task import TaskRequest, TaskStatus
from backend.models.task_record import TaskRecord
from backend.models.trust_state import NodeTrust
from backend.security.task_encryption import (
    TaskCipher,
    TaskDecryptionError,
    TaskEncryptionError,
)


class RepositoryError(DatabaseError):
    """Base class for typed repository failures."""


class RepositoryDataError(RepositoryError):
    """A persisted record is corrupt or incompatible with current models."""


class RepositoryNodeNotFound(RepositoryError):
    """The requested node is not persisted."""

    def __init__(self, node_id: str):
        super().__init__(f"Persisted node not found: {node_id}")
        self.node_id = node_id


class RepositoryDuplicateNode(RepositoryError):
    """A node with this ID already has a persisted record."""

    def __init__(self, node_id: str):
        super().__init__(f"Persisted node already exists: {node_id}")
        self.node_id = node_id


class RepositoryVersionConflict(RepositoryError):
    """An optimistic Trust-version update lost a race or observed stale data."""

    def __init__(self, node_id: str, expected_version: int, actual_version: int):
        super().__init__(
            f"Persisted trust version conflict for {node_id}: "
            f"expected {expected_version}, current {actual_version}"
        )
        self.node_id = node_id
        self.expected_version = expected_version
        self.actual_version = actual_version


class RepositoryTaskNotFound(RepositoryError):
    """The requested task is not persisted."""

    def __init__(self, task_id: str):
        super().__init__(f"Persisted task not found: {task_id}")
        self.task_id = task_id


class RepositoryDuplicateTask(RepositoryError):
    """A task with this ID already has a persisted record."""

    def __init__(self, task_id: str):
        super().__init__(f"Persisted task already exists: {task_id}")
        self.task_id = task_id


class RepositoryTaskVersionConflict(RepositoryError):
    """An optimistic task-version update lost a race or observed stale data."""

    def __init__(self, task_id: str, expected_version: int, actual_version: int):
        super().__init__(
            f"Persisted task version conflict for {task_id}: "
            f"expected {expected_version}, current {actual_version}"
        )
        self.task_id = task_id
        self.expected_version = expected_version
        self.actual_version = actual_version


class RepositoryQueueConflict(RepositoryError):
    """A queue entry violates a uniqueness or relationship constraint."""


class RepositoryTaskEncryptionRequired(RepositoryError):
    """Task persistence is enabled without configured payload encryption."""


@dataclass(frozen=True, slots=True)
class PersistedQueueEntry:
    task_id: str
    priority: int
    sequence: int
    enqueued_at: datetime


def _utc_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise RepositoryDataError("Timestamp must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat()


def _validate_model_instance(value: object, expected_type, label: str):
    if not isinstance(value, expected_type):
        raise RepositoryDataError(f"Invalid {label} model")
    return value


class SQLiteRepository:
    """Minimal repository facade over one ``Database`` instance."""

    def __init__(
        self,
        database: Database,
        *,
        task_cipher: TaskCipher | None = None,
    ):
        if not isinstance(database, Database):
            raise TypeError("A Database instance is required")
        if task_cipher is not None and not isinstance(task_cipher, TaskCipher):
            raise TypeError("task_cipher must be a TaskCipher")
        self._database = database
        self._task_cipher = task_cipher

    @classmethod
    def from_url(
        cls,
        url: object,
        *,
        base_dir: Path | None = None,
        busy_timeout_ms: int = 5000,
        synchronous: str = "FULL",
        task_cipher: TaskCipher | None = None,
    ) -> "SQLiteRepository":
        return cls(
            Database.from_url(
                url,
                base_dir=base_dir,
                busy_timeout_ms=busy_timeout_ms,
                synchronous=synchronous,
            ),
            task_cipher=task_cipher,
        )

    @classmethod
    def from_config(
        cls,
        *,
        base_dir: Path | None = None,
        busy_timeout_ms: int = 5000,
        synchronous: str = "FULL",
        task_cipher: TaskCipher | None = None,
    ) -> "SQLiteRepository":
        """Create a repository only when DATABASE_URL is explicitly configured."""

        url = load_database_url()
        if url is None:
            raise DatabaseConfigurationError("Database persistence is not configured")
        return cls.from_url(
            url,
            base_dir=base_dir,
            busy_timeout_ms=busy_timeout_ms,
            synchronous=synchronous,
            task_cipher=task_cipher,
        )

    @property
    def database(self) -> Database:
        return self._database

    @property
    def task_cipher(self) -> TaskCipher | None:
        return self._task_cipher

    def configure_task_cipher(self, cipher: TaskCipher) -> None:
        if not isinstance(cipher, TaskCipher):
            raise TypeError("cipher must be a TaskCipher")
        self._task_cipher = cipher

    def _require_task_cipher(self) -> TaskCipher:
        if self._task_cipher is None:
            raise RepositoryTaskEncryptionRequired(
                "Task persistence requires configured payload encryption"
            )
        return self._task_cipher

    @property
    def schema_version(self) -> int:
        return self._database.schema_version

    @property
    def is_initialized(self) -> bool:
        try:
            return (
                self._database.connected
                and self._database.schema_version == SCHEMA_VERSION
            )
        except Exception:
            return False

    def initialize(self) -> "SQLiteRepository":
        self._database.initialize()
        return self

    def close(self) -> None:
        self._database.close()

    @contextmanager
    def transaction(self) -> Iterator["SQLiteRepository"]:
        """Expose one safe database transaction to typed methods."""

        with self._database.transaction():
            yield self

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> sqlite3.Cursor:
        return self._database.execute(sql, parameters)

    def executemany(
        self,
        sql: str,
        parameters: Sequence[Sequence[Any]],
    ) -> sqlite3.Cursor:
        return self._database.executemany(sql, parameters)

    def fetchone(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> tuple[Any, ...] | None:
        return self._database.fetchone(sql, parameters)

    def fetchall(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[tuple[Any, ...]]:
        return self._database.fetchall(sql, parameters)

    # ==================================
    # Node persistence (Stage 4.6.2)
    # ==================================

    def save_node(
        self,
        node: ComputeNode,
        *,
        last_heartbeat_at: datetime | None = None,
    ) -> ComputeNode:
        """Insert one complete non-secret node snapshot.

        The initial Runtime is normally OFFLINE. Duplicate node IDs raise
        ``RepositoryDuplicateNode`` rather than overwriting existing state.
        """

        node = _validate_model_instance(node, ComputeNode, "node")
        node_id = node.identity.node_id
        now = datetime.now(timezone.utc)

        try:
            with self.transaction():
                self.execute(
                    """
                    INSERT INTO nodes (
                        node_id, identity_json, trust_json, runtime_json,
                        runtime_status, trust_version, registered_at,
                        updated_at, last_heartbeat_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node_id,
                        node.identity.model_dump_json(),
                        node.trust.model_dump_json(),
                        node.runtime.model_dump_json(),
                        node.runtime.status.value,
                        node.trust.version,
                        _utc_timestamp(node.identity.created_at),
                        _utc_timestamp(now),
                        _utc_timestamp(last_heartbeat_at),
                    ),
                )
        except sqlite3.IntegrityError:
            raise RepositoryDuplicateNode(node_id) from None

        return node.model_copy(deep=True)

    def get_node(self, node_id: str) -> ComputeNode | None:
        row = self.fetchone(
            """
            SELECT node_id, identity_json, trust_json, runtime_json,
                   runtime_status, trust_version
            FROM nodes
            WHERE node_id = ?
            """,
            (node_id,),
        )
        if row is None:
            return None
        return self._node_from_row(row)

    def list_nodes(self) -> list[ComputeNode]:
        rows = self.fetchall(
            """
            SELECT node_id, identity_json, trust_json, runtime_json,
                   runtime_status, trust_version
            FROM nodes
            ORDER BY node_id ASC
            """
        )
        return [self._node_from_row(row) for row in rows]

    def load_nodes(self) -> list[ComputeNode]:
        """Alias for the startup hydration path."""

        return self.list_nodes()

    def save_trust(
        self,
        node_id: str,
        trust: NodeTrust,
        *,
        expected_version: int,
    ) -> NodeTrust:
        """Persist Trust conditionally on the expected optimistic version."""

        _validate_model_instance(trust, NodeTrust, "trust")
        if type(expected_version) is not int or expected_version < 0:
            raise RepositoryDataError("Invalid expected trust version")

        now = datetime.now(timezone.utc)

        with self.transaction():
            row = self.fetchone(
                "SELECT trust_version FROM nodes WHERE node_id = ?",
                (node_id,),
            )
            if row is None:
                raise RepositoryNodeNotFound(node_id)

            actual_version = row[0]
            if type(actual_version) is not int or actual_version < 0:
                raise RepositoryDataError("Invalid persisted trust version")

            if actual_version != expected_version:
                raise RepositoryVersionConflict(
                    node_id, expected_version, actual_version,
                )

            cursor = self.execute(
                """
                UPDATE nodes
                SET trust_json = ?, trust_version = ?, updated_at = ?
                WHERE node_id = ? AND trust_version = ?
                """,
                (
                    trust.model_dump_json(),
                    trust.version,
                    _utc_timestamp(now),
                    node_id,
                    expected_version,
                ),
            )

            if cursor.rowcount != 1:
                row = self.fetchone(
                    "SELECT trust_version FROM nodes WHERE node_id = ?",
                    (node_id,),
                )
                if row is None:
                    raise RepositoryNodeNotFound(node_id)
                raise RepositoryVersionConflict(
                    node_id, expected_version, row[0],
                )

        return trust.model_copy(deep=True)

    def save_runtime(
        self,
        node_id: str,
        runtime: NodeRuntime,
        *,
        last_heartbeat_at: datetime | None = None,
    ) -> NodeRuntime:
        """Persist a Runtime snapshot without touching Trust state or version."""

        _validate_model_instance(runtime, NodeRuntime, "runtime")
        now = datetime.now(timezone.utc)

        with self.transaction():
            cursor = self.execute(
                """
                UPDATE nodes
                SET runtime_json = ?, runtime_status = ?, updated_at = ?,
                    last_heartbeat_at = ?
                WHERE node_id = ?
                """,
                (
                    runtime.model_dump_json(),
                    runtime.status.value,
                    _utc_timestamp(now),
                    _utc_timestamp(last_heartbeat_at),
                    node_id,
                ),
            )

            if cursor.rowcount != 1:
                raise RepositoryNodeNotFound(node_id)

        return runtime.model_copy(deep=True)

    @staticmethod
    def _node_from_row(row) -> ComputeNode:
        node_id, identity_json, trust_json, runtime_json, runtime_status, trust_version = row

        try:
            identity = NodeIdentity.model_validate_json(identity_json)
            trust = NodeTrust.model_validate_json(trust_json)
            runtime = NodeRuntime.model_validate_json(runtime_json)
        except (ValueError, TypeError):
            raise RepositoryDataError("Persisted node record is invalid") from None

        if identity.node_id != node_id:
            raise RepositoryDataError("Persisted node identity does not match its key")
        if type(trust_version) is not int or trust.version != trust_version:
            raise RepositoryDataError("Persisted trust version is inconsistent")
        if trust.version < 0:
            raise RepositoryDataError("Persisted trust version is invalid")
        if (
            not isinstance(runtime_status, str)
            or runtime.status.value != runtime_status
        ):
            raise RepositoryDataError("Persisted runtime status is inconsistent")

        try:
            return ComputeNode(
                identity=identity,
                trust=trust,
                runtime=runtime,
            )
        except ValueError:
            raise RepositoryDataError("Persisted node record is incompatible") from None

    # ==================================
    # Task and Queue persistence (Stage 4.6.3)
    # ==================================

    _TASK_SELECT = """
        SELECT task_id, request_json, status, task_version, priority,
               created_at, updated_at, started_at, finished_at,
               selected_node_id, selected_trust_version, result_json,
               error_code
        FROM tasks
    """

    def _serialize_task_request(self, record: TaskRecord) -> str:
        cipher = self._require_task_cipher()
        return cipher.encrypt_json(
            record.request.model_dump(mode="json"),
            task_id=record.task_id,
            task_type=record.request.task_type.value,
            purpose="request",
        )

    def _serialize_task_result(self, record: TaskRecord) -> str | None:
        if record.result is None:
            return None

        cipher = self._require_task_cipher()
        return cipher.encrypt_json(
            record.result.model_dump(mode="json"),
            task_id=record.task_id,
            task_type=record.request.task_type.value,
            purpose="result",
        )

    def _task_insert_values(self, record: TaskRecord) -> tuple:
        return (
            record.task_id,
            self._serialize_task_request(record),
            record.status.value,
            record.task_version,
            record.request.priority,
            _utc_timestamp(record.created_at),
            _utc_timestamp(record.updated_at),
            _utc_timestamp(record.started_at),
            _utc_timestamp(record.finished_at),
            record.selected_node_id,
            record.selected_trust_version,
            self._serialize_task_result(record),
            record.error_code,
        )

    def save_task(self, record: TaskRecord) -> TaskRecord:
        """Insert one task row without a queue entry.

        Queued submissions must use ``save_task_with_queue_entry`` so the task
        and its queue entry commit atomically.
        """

        _validate_model_instance(record, TaskRecord, "task")
        values = self._task_insert_values(record)

        with self.transaction():
            existing = self.fetchone(
                "SELECT 1 FROM tasks WHERE task_id = ?",
                (record.task_id,),
            )
            if existing is not None:
                raise RepositoryDuplicateTask(record.task_id)
            try:
                self.execute(
                    """
                    INSERT INTO tasks (
                        task_id, request_json, status, task_version, priority,
                        created_at, updated_at, started_at, finished_at,
                        selected_node_id, selected_trust_version, result_json,
                        error_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
            except sqlite3.IntegrityError:
                raise RepositoryDataError(
                    "Persisted task violates persistence constraints"
                ) from None

        return record.model_copy(deep=True)

    def save_task_with_queue_entry(
        self,
        record: TaskRecord,
        sequence: int,
        *,
        enqueued_at: datetime | None = None,
    ) -> TaskRecord:
        """Atomically insert a queued task and its queue entry."""

        _validate_model_instance(record, TaskRecord, "task")
        if record.status is not TaskStatus.QUEUED:
            raise RepositoryDataError("New persisted task must be queued")
        if type(sequence) is not int or sequence < 0:
            raise RepositoryDataError("Invalid queue sequence")
        if enqueued_at is not None and (
            not isinstance(enqueued_at, datetime)
            or enqueued_at.utcoffset() is None
        ):
            raise RepositoryDataError("Invalid enqueue timestamp")

        values = self._task_insert_values(record)

        with self.transaction():
            existing = self.fetchone(
                "SELECT 1 FROM tasks WHERE task_id = ?",
                (record.task_id,),
            )
            if existing is not None:
                raise RepositoryDuplicateTask(record.task_id)

            try:
                self.execute(
                    """
                    INSERT INTO tasks (
                        task_id, request_json, status, task_version, priority,
                        created_at, updated_at, started_at, finished_at,
                        selected_node_id, selected_trust_version, result_json,
                        error_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
                self._insert_queue_entry(
                    task_id=record.task_id,
                    priority=record.request.priority,
                    sequence=sequence,
                    enqueued_at=enqueued_at,
                )
            except sqlite3.IntegrityError:
                raise RepositoryQueueConflict(
                    "Task or queue entry violates persistence constraints"
                ) from None

        return record.model_copy(deep=True)

    def get_task(self, task_id: str) -> TaskRecord | None:
        row = self.fetchone(
            f"{self._TASK_SELECT} WHERE task_id = ?",
            (task_id,),
        )
        if row is None:
            return None
        return self._task_from_row(row)

    def list_tasks(self, status: TaskStatus | None = None) -> list[TaskRecord]:
        if status is not None and not isinstance(status, TaskStatus):
            raise RepositoryDataError("Invalid task status filter")

        if status is None:
            rows = self.fetchall(
                f"{self._TASK_SELECT} ORDER BY created_at ASC, task_id ASC"
            )
        else:
            rows = self.fetchall(
                f"{self._TASK_SELECT} WHERE status = ? "
                "ORDER BY created_at ASC, task_id ASC",
                (status.value,),
            )
        return [self._task_from_row(row) for row in rows]

    def load_tasks(self) -> list[TaskRecord]:
        """Alias for the startup task hydration path."""

        return self.list_tasks()

    def update_task(
        self,
        record: TaskRecord,
        expected_version: int,
        *,
        remove_queue_entry: bool | None = None,
    ) -> TaskRecord:
        """Conditionally update a task and optionally remove its queue entry."""

        _validate_model_instance(record, TaskRecord, "task")
        if type(expected_version) is not int or expected_version < 0:
            raise RepositoryDataError("Invalid expected task version")
        if (
            remove_queue_entry is not None
            and type(remove_queue_entry) is not bool
        ):
            raise RepositoryDataError("Invalid queue removal flag")

        values = self._task_insert_values(record)

        with self.transaction():
            row = self.fetchone(
                "SELECT task_version FROM tasks WHERE task_id = ?",
                (record.task_id,),
            )
            if row is None:
                raise RepositoryTaskNotFound(record.task_id)

            actual_version = row[0]
            if type(actual_version) is not int or actual_version < 0:
                raise RepositoryDataError("Invalid persisted task version")
            if actual_version != expected_version:
                raise RepositoryTaskVersionConflict(
                    record.task_id, expected_version, actual_version,
                )

            cursor = self.execute(
                """
                UPDATE tasks
                SET request_json = ?, status = ?, task_version = ?,
                    priority = ?, created_at = ?, updated_at = ?,
                    started_at = ?, finished_at = ?, selected_node_id = ?,
                    selected_trust_version = ?, result_json = ?, error_code = ?
                WHERE task_id = ? AND task_version = ?
                """,
                values[1:] + (record.task_id, expected_version),
            )

            if cursor.rowcount != 1:
                row = self.fetchone(
                    "SELECT task_version FROM tasks WHERE task_id = ?",
                    (record.task_id,),
                )
                if row is None:
                    raise RepositoryTaskNotFound(record.task_id)
                raise RepositoryTaskVersionConflict(
                    record.task_id, expected_version, row[0],
                )

            should_remove = (
                record.status is not TaskStatus.QUEUED
                if remove_queue_entry is None
                else remove_queue_entry
            )
            if should_remove:
                self.execute(
                    "DELETE FROM queue_entries WHERE task_id = ?",
                    (record.task_id,),
                )

        return record.model_copy(deep=True)

    def update_task_and_queue(
        self,
        record: TaskRecord,
        *,
        expected_version: int,
        remove_queue_entry: bool | None = None,
    ) -> TaskRecord:
        """Named alias for coordinated task-status/queue updates."""

        return self.update_task(
            record,
            expected_version=expected_version,
            remove_queue_entry=remove_queue_entry,
        )

    def claim_task_and_remove_queue_entry(
        self,
        record: TaskRecord,
        expected_version: int,
    ) -> TaskRecord:
        """Atomically persist a claim transition and remove its queue entry."""
        return self.update_task(
            record,
            expected_version,
            remove_queue_entry=True,
        )

    def delete_task_queue_entry(self, task_id: str) -> bool:
        with self.transaction():
            cursor = self.execute(
                "DELETE FROM queue_entries WHERE task_id = ?",
                (task_id,),
            )
        return cursor.rowcount > 0

    def delete_task(self, task_id: str) -> bool:
        """Delete a task and its queue entry (for a failed in-memory publish)."""
        with self.transaction():
            cursor = self.execute(
                "DELETE FROM tasks WHERE task_id = ?",
                (task_id,),
            )
        return cursor.rowcount > 0

    def has_attempt_evidence(self, task_id: str) -> bool:
        """Return whether any persisted attempt references the task.

        Attempt persistence is a later Stage 4.6 step, but recovery must not
        requeue a task if an existing database row proves prior execution
        activity.
        """
        row = self.fetchone(
            "SELECT 1 FROM attempts WHERE task_id = ? LIMIT 1",
            (task_id,),
        )
        return row is not None

    def _insert_queue_entry(
        self,
        *,
        task_id: str,
        priority: int,
        sequence: int,
        enqueued_at: datetime | None = None,
    ) -> None:
        if not isinstance(task_id, str) or not task_id:
            raise RepositoryDataError("Invalid queue task ID")
        if type(priority) is not int or not 1 <= priority <= 10:
            raise RepositoryDataError("Invalid queue priority")
        if type(sequence) is not int or sequence < 0:
            raise RepositoryDataError("Invalid queue sequence")
        if enqueued_at is not None and (
            not isinstance(enqueued_at, datetime)
            or enqueued_at.utcoffset() is None
        ):
            raise RepositoryDataError("Invalid enqueue timestamp")

        now = enqueued_at or datetime.now(timezone.utc)
        self.execute(
            """
            INSERT INTO queue_entries (task_id, priority, sequence, enqueued_at)
            VALUES (?, ?, ?, ?)
            """,
            (task_id, priority, sequence, _utc_timestamp(now)),
        )

    def enqueue_task(
        self,
        task_id: str,
        priority: int,
        sequence: int,
        *,
        enqueued_at: datetime | None = None,
    ) -> PersistedQueueEntry:
        """Insert one queue entry; the referenced task must already exist."""

        with self.transaction():
            try:
                self._insert_queue_entry(
                    task_id=task_id,
                    priority=priority,
                    sequence=sequence,
                    enqueued_at=enqueued_at,
                )
            except sqlite3.IntegrityError:
                raise RepositoryQueueConflict(
                    "Queue entry violates persistence constraints"
                ) from None
            row = self.fetchone(
                """
                SELECT task_id, priority, sequence, enqueued_at
                FROM queue_entries WHERE task_id = ?
                """,
                (task_id,),
            )

        return self._queue_from_row(row)

    def dequeue_task(self) -> PersistedQueueEntry | None:
        """Remove and return the next queue entry in persisted order."""

        with self.transaction():
            row = self.fetchone(
                """
                SELECT task_id, priority, sequence, enqueued_at
                FROM queue_entries
                ORDER BY priority DESC, sequence ASC
                LIMIT 1
                """
            )
            if row is None:
                return None
            self.execute(
                "DELETE FROM queue_entries WHERE task_id = ?",
                (row[0],),
            )

        return self._queue_from_row(row)

    def list_queue_entries(self) -> list[PersistedQueueEntry]:
        rows = self.fetchall(
            """
            SELECT task_id, priority, sequence, enqueued_at
            FROM queue_entries
            ORDER BY priority DESC, sequence ASC
            """
        )
        return [self._queue_from_row(row) for row in rows]

    def load_pending_queue(self) -> list[PersistedQueueEntry]:
        """Alias for the startup queue hydration path."""

        return self.list_queue_entries()

    def restore_queue(
        self,
        entries: Iterable[PersistedQueueEntry],
    ) -> None:
        """Replace persisted queue entries with validated entries.

        This is an explicit recovery/repair operation; startup hydration itself
        only reads the existing entries.
        """

        prepared = []
        task_ids: set[str] = set()
        sequences: set[int] = set()
        for entry in entries:
            if not isinstance(entry, PersistedQueueEntry):
                raise RepositoryDataError("Invalid queue entry")
            if entry.task_id in task_ids or entry.sequence in sequences:
                raise RepositoryDataError("Duplicate queue entry")
            if (
                type(entry.priority) is not int
                or not 1 <= entry.priority <= 10
                or type(entry.sequence) is not int
                or entry.sequence < 0
            ):
                raise RepositoryDataError("Invalid queue entry")
            task_ids.add(entry.task_id)
            sequences.add(entry.sequence)
            prepared.append(entry)

        with self.transaction():
            self.execute("DELETE FROM queue_entries")
            for entry in prepared:
                try:
                    self._insert_queue_entry(
                        task_id=entry.task_id,
                        priority=entry.priority,
                        sequence=entry.sequence,
                        enqueued_at=entry.enqueued_at,
                    )
                except sqlite3.IntegrityError:
                    raise RepositoryDataError(
                        "Queue entry violates persistence constraints"
                    ) from None

    @staticmethod
    def _parse_timestamp(value, *, label: str, optional: bool = False):
        if value is None:
            if optional:
                return None
            raise RepositoryDataError(f"Persisted {label} is missing")
        if not isinstance(value, str):
            raise RepositoryDataError(f"Persisted {label} is invalid")
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise RepositoryDataError(f"Persisted {label} is invalid") from None
        if parsed.utcoffset() is None:
            raise RepositoryDataError(f"Persisted {label} is not UTC-aware")
        return parsed.astimezone(timezone.utc)

    @classmethod
    def _queue_from_row(cls, row) -> PersistedQueueEntry:
        if row is None:
            raise RepositoryDataError("Persisted queue entry is missing")
        task_id, priority, sequence, enqueued_at = row
        if not isinstance(task_id, str) or not task_id:
            raise RepositoryDataError("Persisted queue entry is invalid")
        if type(priority) is not int or not 1 <= priority <= 10:
            raise RepositoryDataError("Persisted queue priority is invalid")
        if type(sequence) is not int or sequence < 0:
            raise RepositoryDataError("Persisted queue sequence is invalid")
        return PersistedQueueEntry(
            task_id=task_id,
            priority=priority,
            sequence=sequence,
            enqueued_at=cls._parse_timestamp(
                enqueued_at, label="queue enqueue timestamp",
            ),
        )

    def _task_from_row(self, row) -> TaskRecord:
        cipher = self._require_task_cipher()

        (
            task_id,
            request_json,
            status_value,
            task_version,
            priority,
            created_at,
            updated_at,
            started_at,
            finished_at,
            selected_node_id,
            selected_trust_version,
            result_json,
            error_code,
        ) = row

        try:
            envelope = cipher.parse_envelope(request_json)
            if envelope.purpose != "request" or envelope.task_id != task_id:
                raise RepositoryDataError("Persisted task envelope is inconsistent")
            request_data = cipher.decrypt_json(
                request_json,
                task_id=task_id,
                task_type=envelope.task_type,
                purpose="request",
            )
            request = TaskRequest.model_validate(request_data)
        except RepositoryDataError:
            raise
        except (TaskDecryptionError, TaskEncryptionError, ValueError, TypeError):
            raise RepositoryDataError("Persisted task request is invalid") from None

        if request.task_id != task_id:
            raise RepositoryDataError("Persisted task identity does not match its key")
        if request.task_type.value != envelope.task_type:
            raise RepositoryDataError("Persisted task type is inconsistent")
        if type(priority) is not int or request.priority != priority:
            raise RepositoryDataError("Persisted task priority is inconsistent")

        try:
            status = TaskStatus(status_value)
        except (ValueError, TypeError):
            raise RepositoryDataError("Persisted task status is invalid") from None
        if type(task_version) is not int or task_version < 0:
            raise RepositoryDataError("Persisted task version is invalid")

        result = None
        if result_json is not None:
            try:
                result_envelope = cipher.parse_envelope(result_json)
                if (
                    result_envelope.purpose != "result"
                    or result_envelope.task_id != task_id
                    or result_envelope.task_type != request.task_type.value
                ):
                    raise RepositoryDataError(
                        "Persisted task result envelope is inconsistent"
                    )
                result_data = cipher.decrypt_json(
                    result_json,
                    task_id=task_id,
                    task_type=request.task_type.value,
                    purpose="result",
                )
                result = TaskResult.model_validate(result_data)
            except RepositoryDataError:
                raise
            except (TaskDecryptionError, TaskEncryptionError, ValueError, TypeError):
                raise RepositoryDataError("Persisted task result is invalid") from None
            if result.task_id != task_id:
                raise RepositoryDataError("Persisted task result identity is inconsistent")

        try:
            return TaskRecord(
                request=request,
                status=status,
                created_at=self._parse_timestamp(created_at, label="task created_at"),
                updated_at=self._parse_timestamp(updated_at, label="task updated_at"),
                started_at=self._parse_timestamp(
                    started_at, label="task started_at", optional=True,
                ),
                finished_at=self._parse_timestamp(
                    finished_at, label="task finished_at", optional=True,
                ),
                selected_node_id=selected_node_id,
                selected_trust_version=selected_trust_version,
                result=result,
                error_code=error_code,
                task_version=task_version,
            )
        except (ValueError, TypeError):
            raise RepositoryDataError("Persisted task record is incompatible") from None

    def __enter__(self) -> "SQLiteRepository":
        return self.initialize()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
