"""Typed SQLite repository foundation for TrustRoute AI.

Stage 4.6.2 adds Node, Trust, and Runtime persistence. Later stages add Task,
Attempt, Receipt and append-only security Audit persistence. Audit rows use the
canonical ``AuditEvent`` model and the existing schema-v1 ``audit_events`` table.

The repository never accepts or stores Worker secrets, HMAC material, API
keys, or administrator tokens. It serializes only the canonical Pydantic
models already used by the in-memory registries.
"""

import sqlite3

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from backend.core.config import load_database_url
from backend.audit.audit_models import (
    AuditAction,
    AuditActorType,
    AuditEvent,
    AuditOutcome,
)
from backend.database.db import (
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
    DatabaseError,
    DatabaseTransactionError,
)
from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ResultReceipt,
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


class RepositoryControllerStateConflict(RepositoryError):
    """The requested Controller epoch operation conflicts with stored state."""


class ControllerRecoveryError(RepositoryError):
    """Base class for atomic Controller recovery failures."""


class ControllerRecoveryCommitUncertain(
    ControllerRecoveryError,
    DatabaseTransactionError,
):
    """The recovery commit outcome cannot be proven from this connection.

    The Controller must remain unavailable and reopen/validate the database
    before any execution services are published.
    """

    commit_uncertain = True
    requires_database_reopen = True
    requires_reopen = True
    rollback_confirmed = False

    def __init__(self) -> None:
        super().__init__(
            "Controller recovery commit outcome is uncertain; "
            "reopen and validate the database before serving"
        )


CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN = (
    "controller_restart_execution_state_unknown"
)

_RECOVERY_TERMINAL_TASK_STATUSES = frozenset({
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.REJECTED,
})
_RECOVERY_INTERRUPTED_TASK_STATUSES = frozenset({
    TaskStatus.FILTERING,
    TaskStatus.SCHEDULED,
    TaskStatus.RUNNING,
})
_RECOVERY_ACTIVE_ATTEMPT_STATUSES = frozenset({
    AttemptStatus.OFFERED,
    AttemptStatus.RUNNING,
})
_RECOVERY_RESULT_ATTEMPT_STATUSES = frozenset({
    AttemptStatus.COMPLETED,
    AttemptStatus.FAILED,
})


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


class RepositoryAttemptNotFound(RepositoryError):
    """The requested attempt is not persisted."""

    def __init__(self, attempt_id: UUID):
        super().__init__(f"Persisted attempt not found: {attempt_id}")
        self.attempt_id = attempt_id


class RepositoryDuplicateAttempt(RepositoryError):
    """An attempt with this ID already has a persisted record."""

    def __init__(self, attempt_id: UUID):
        super().__init__(f"Persisted attempt already exists: {attempt_id}")
        self.attempt_id = attempt_id


class RepositoryAttemptStateConflict(RepositoryError):
    """An attempt lifecycle update observed an incompatible state."""


class RepositoryReceiptNotFound(RepositoryError):
    """The requested receipt is not persisted."""

    def __init__(self, attempt_id: UUID):
        super().__init__(f"Persisted receipt not found: {attempt_id}")
        self.attempt_id = attempt_id


class RepositoryDuplicateReceipt(RepositoryError):
    """The attempt already has an independently accepted receipt."""

    def __init__(self, attempt_id: UUID):
        super().__init__(f"Persisted receipt already exists: {attempt_id}")
        self.attempt_id = attempt_id


class RepositoryResultConflict(RepositoryError):
    """A different digest has already been accepted for this attempt."""


class RepositoryAuditEventConflict(RepositoryError):
    """An audit event ID already exists with different durable content."""

    def __init__(self, event_id: UUID):
        super().__init__(
            "Persisted audit event conflicts with an existing event"
        )
        self.event_id = event_id


@dataclass(frozen=True, slots=True)
class PersistedControllerState:
    id: int
    epoch: UUID
    started_at: datetime
    previous_epoch: UUID | None

    def __post_init__(self) -> None:
        if type(self.id) is not int or self.id != 1:
            raise RepositoryDataError("Invalid Controller state ID")
        if not isinstance(self.epoch, UUID):
            raise RepositoryDataError("Invalid Controller epoch")
        if self.previous_epoch is not None and not isinstance(
            self.previous_epoch, UUID,
        ):
            raise RepositoryDataError("Invalid previous Controller epoch")
        if self.epoch == self.previous_epoch:
            raise RepositoryDataError("Current and previous Controller epochs must differ")
        if (
            not isinstance(self.started_at, datetime)
            or self.started_at.utcoffset() != timedelta(0)
        ):
            raise RepositoryDataError("Controller start timestamp must be UTC-aware")


@dataclass(frozen=True, slots=True)
class ControllerRecoverySnapshot:
    """Detached, validated result of one atomic Controller recovery.

    The snapshot may contain internal task payload models, so its repr is
    deliberately limited to counts and identities. Do not serialize the entire
    snapshot into diagnostics or logs.
    """

    controller_epoch: UUID
    previous_controller_epoch: UUID | None
    recovered_at: datetime
    tasks: tuple[TaskRecord, ...] = field(repr=False)
    queue_entries: tuple["PersistedQueueEntry", ...] = field(repr=False)
    attempts: tuple[ExecutionAttempt, ...] = field(repr=False)
    receipts: tuple[ResultReceipt, ...] = field(repr=False)
    recovered_queued_task_count: int
    failed_interrupted_task_count: int
    closed_active_attempt_count: int
    preserved_terminal_task_count: int
    preserved_receipt_count: int
    interrupted_worker_ids: tuple[str, ...] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.controller_epoch, UUID):
            raise RepositoryDataError("Invalid recovery Controller epoch")
        if self.previous_controller_epoch is not None:
            if not isinstance(self.previous_controller_epoch, UUID):
                raise RepositoryDataError("Invalid previous recovery epoch")
            if self.previous_controller_epoch == self.controller_epoch:
                raise RepositoryDataError(
                    "Recovery epochs must differ"
                )
        if (
            not isinstance(self.recovered_at, datetime)
            or self.recovered_at.utcoffset() != timedelta(0)
        ):
            raise RepositoryDataError("Recovery timestamp must be UTC-aware")

        for label, values in (
            ("tasks", self.tasks),
            ("queue entries", self.queue_entries),
            ("attempts", self.attempts),
            ("receipts", self.receipts),
        ):
            if not isinstance(values, tuple):
                raise RepositoryDataError(f"Recovery {label} must be a tuple")

        counts = (
            self.recovered_queued_task_count,
            self.failed_interrupted_task_count,
            self.closed_active_attempt_count,
            self.preserved_terminal_task_count,
            self.preserved_receipt_count,
        )
        if any(type(count) is not int or count < 0 for count in counts):
            raise RepositoryDataError("Invalid recovery counts")

        task_ids = [task.task_id for task in self.tasks]
        if len(set(task_ids)) != len(task_ids):
            raise RepositoryDataError("Duplicate recovered task")
        attempt_ids = [attempt.attempt_id for attempt in self.attempts]
        if len(set(attempt_ids)) != len(attempt_ids):
            raise RepositoryDataError("Duplicate recovered attempt")
        if self.recovered_queued_task_count != len(self.queue_entries):
            raise RepositoryDataError("Recovery queued count is inconsistent")
        if self.preserved_receipt_count != len(self.receipts):
            raise RepositoryDataError("Recovery receipt count is inconsistent")
        if self.failed_interrupted_task_count > len(self.tasks):
            raise RepositoryDataError("Recovery failed-task count is inconsistent")
        if self.closed_active_attempt_count > len(self.attempts):
            raise RepositoryDataError("Recovery attempt count is inconsistent")
        if self.preserved_terminal_task_count > len(self.tasks):
            raise RepositoryDataError("Recovery task count is inconsistent")

        task_id_set = set(task_ids)
        queue_ids = [entry.task_id for entry in self.queue_entries]
        if (
            len(set(queue_ids)) != len(queue_ids)
            or any(task_id not in task_id_set for task_id in queue_ids)
        ):
            raise RepositoryDataError("Recovery queue entries are invalid")

        if not isinstance(self.interrupted_worker_ids, tuple):
            raise RepositoryDataError("Invalid interrupted Worker identities")
        if self.interrupted_worker_ids != tuple(sorted(set(
            self.interrupted_worker_ids
        ))):
            raise RepositoryDataError("Invalid interrupted Worker ordering")
        if any(
            not isinstance(worker_id, str) or not worker_id
            for worker_id in self.interrupted_worker_ids
        ):
            raise RepositoryDataError("Invalid interrupted Worker identity")

    @property
    def recovered_tasks(self) -> tuple[TaskRecord, ...]:
        return self.tasks

    @property
    def valid_queue_entries(self) -> tuple["PersistedQueueEntry", ...]:
        return self.queue_entries

    @property
    def historical_attempts(self) -> tuple[ExecutionAttempt, ...]:
        return self.attempts

    @property
    def historical_receipts(self) -> tuple[ResultReceipt, ...]:
        return self.receipts

    @property
    def current_epoch(self) -> UUID:
        return self.controller_epoch

    @property
    def interrupted_workers(self) -> tuple[str, ...]:
        return self.interrupted_worker_ids

    @property
    def workers_to_drain(self) -> tuple[str, ...]:
        return self.interrupted_worker_ids

    def __repr__(self) -> str:
        return (
            "ControllerRecoverySnapshot("
            f"epoch={self.controller_epoch}, "
            f"previous_epoch={self.previous_controller_epoch}, "
            f"recovered_at={self.recovered_at.isoformat()}, "
            f"tasks={len(self.tasks)}, "
            f"queued={len(self.queue_entries)}, "
            f"attempts={len(self.attempts)}, "
            f"receipts={len(self.receipts)}, "
            f"workers={len(self.interrupted_worker_ids)})"
        )


@dataclass(frozen=True, slots=True)
class _RecoveryPlan:
    tasks_to_fail: tuple[TaskRecord, ...]
    attempts_to_close: tuple[ExecutionAttempt, ...]
    safe_queue_entries: tuple["PersistedQueueEntry", ...]
    interrupted_worker_ids: tuple[str, ...]
    preserved_terminal_task_count: int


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


_AUDIT_EVENT_COLUMNS = (
    "event_id, timestamp, actor_id, actor_type, action, attempted_action, "
    "node_id, previous_status, new_status, previous_version, new_version, "
    "reason, outcome, error_code, request_id"
)
_AUDIT_EVENT_SELECT = f"SELECT {_AUDIT_EVENT_COLUMNS} FROM audit_events"
_AUDIT_EVENT_INSERT = (
    "INSERT INTO audit_events ("
    + _AUDIT_EVENT_COLUMNS
    + ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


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

    # =========================================
    # Controller epoch persistence (Stage 4.6.5.1)
    # =========================================

    def get_controller_state(self) -> PersistedControllerState | None:
        """Read the validated singleton, or None before the first epoch."""
        try:
            column_info = self.fetchall("PRAGMA table_info(controller_state)")
            columns = {
                name: (declared_type.upper(), not_null, primary_key)
                for _, name, declared_type, not_null, _, primary_key in column_info
            }
            if (
                columns.get("id") not in {("INTEGER", 0, 1), ("INTEGER", 1, 1)}
                or columns.get("epoch") != ("TEXT", 1, 0)
                or columns.get("started_at") != ("TEXT", 1, 0)
                or columns.get("previous_epoch") != ("TEXT", 0, 0)
            ):
                raise RepositoryDataError("Incompatible Controller state schema")
            # Do not filter by ID. An invalid singleton must not look like an empty table.
            rows = self.fetchall(
                "SELECT id, epoch, started_at, previous_epoch FROM controller_state LIMIT 2"
            )
        except sqlite3.Error:
            raise RepositoryError("Unable to read Controller state") from None

        if not rows:
            return None
        if len(rows) != 1:
            raise RepositoryDataError("Multiple persisted Controller state records")
        state_id, epoch, started_at, previous_epoch = rows[0]
        if not isinstance(epoch, str) or (
            previous_epoch is not None and not isinstance(previous_epoch, str)
        ):
            raise RepositoryDataError("Invalid persisted Controller epoch")
        try:
            current_uuid = UUID(epoch)
            previous_uuid = UUID(previous_epoch) if previous_epoch is not None else None
            timestamp = datetime.fromisoformat(started_at)
        except (TypeError, ValueError):
            raise RepositoryDataError("Invalid persisted Controller state") from None
        return PersistedControllerState(state_id, current_uuid, timestamp, previous_uuid)

    def get_controller_epoch(self) -> UUID | None:
        state = self.get_controller_state()
        return state.epoch if state is not None else None

    def get_previous_controller_epoch(self) -> UUID | None:
        state = self.get_controller_state()
        return state.previous_epoch if state is not None else None

    def initialize_controller_epoch(self) -> PersistedControllerState:
        """Persist the first epoch. An existing state is a conflict."""
        with self.transaction():
            return self._advance_controller_epoch(initialize=True)

    def rotate_controller_epoch(self) -> PersistedControllerState:
        """Replace the current epoch, retaining it as the previous epoch."""
        with self.transaction():
            return self._advance_controller_epoch(initialize=False)

    def _advance_controller_epoch(
        self,
        *,
        initialize: bool,
        started_at: datetime | None = None,
    ) -> PersistedControllerState:
        """Write an epoch inside the caller's transaction without committing it."""
        if not self._database.in_transaction:
            raise DatabaseTransactionError("Controller epoch writes require an active transaction")
        if started_at is None:
            epoch_started_at = datetime.now(timezone.utc)
        else:
            if (
                not isinstance(started_at, datetime)
                or started_at.utcoffset() is None
            ):
                raise RepositoryDataError(
                    "Controller epoch timestamp must be timezone-aware"
                )
            epoch_started_at = started_at.astimezone(timezone.utc)
        current = self.get_controller_state()
        if initialize and current is not None:
            raise RepositoryControllerStateConflict("Controller epoch is already initialized")
        if not initialize and current is None:
            raise RepositoryControllerStateConflict("Controller epoch is not initialized")

        epoch = uuid4()
        if current is not None and epoch in {current.epoch, current.previous_epoch}:
            raise RepositoryControllerStateConflict("Generated Controller epoch already exists")
        state = PersistedControllerState(
            id=1,
            epoch=epoch,
            started_at=epoch_started_at,
            previous_epoch=current.epoch if current is not None else None,
        )
        try:
            if current is None:
                cursor = self.execute(
                    "INSERT INTO controller_state (id, epoch, started_at, previous_epoch) "
                    "VALUES (1, ?, ?, NULL)",
                    (str(state.epoch), _utc_timestamp(state.started_at)),
                )
            else:
                cursor = self.execute(
                    "UPDATE controller_state SET epoch = ?, started_at = ?, previous_epoch = ? "
                    "WHERE id = 1",
                    (str(state.epoch), _utc_timestamp(state.started_at), str(current.epoch)),
                )
        except sqlite3.Error:
            raise RepositoryError("Unable to persist Controller state") from None
        if cursor.rowcount != 1:
            raise RepositoryControllerStateConflict("Controller epoch write did not affect one row")
        return state

    # =========================================
    # Atomic Controller recovery (Stage 4.6.5.2)
    # =========================================

    def recover_controller_state(self) -> ControllerRecoverySnapshot:
        """Run one atomic Controller recovery and return a detached snapshot.

        The whole read/validate/reconcile/epoch-rotate sequence is one SQLite
        transaction. Nothing is published to in-memory registries here. A
        commit failure is reported as ``ControllerRecoveryCommitUncertain``
        rather than being treated as a confirmed rollback.
        """

        if self._database.in_transaction:
            raise DatabaseTransactionError(
                "Controller recovery requires a top-level transaction"
            )
        body_completed = False
        try:
            with self.transaction():
                snapshot = self._recover_controller_state_in_transaction()
                body_completed = True
        except DatabaseTransactionError:
            if body_completed:
                raise ControllerRecoveryCommitUncertain() from None
            raise
        return snapshot

    def _recovery_checkpoint(self, stage: str) -> None:
        """Fault-injection seam inside the recovery transaction."""
        return None

    def _recover_controller_state_in_transaction(
        self,
    ) -> ControllerRecoverySnapshot:
        if not self._database.in_transaction:
            raise DatabaseTransactionError(
                "Controller recovery must run inside a transaction"
            )

        controller_state = self.get_controller_state()
        tasks = self.load_tasks()
        queue_entries = self.load_pending_queue()
        attempts = self.load_attempts()
        receipts = self.list_receipts()
        try:
            node_ids = {
                row[0] for row in self.fetchall("SELECT node_id FROM nodes")
            }
        except sqlite3.Error:
            raise RepositoryError("Unable to read persisted Workers") from None

        self._recovery_checkpoint("after_read")

        plan = self._plan_controller_recovery(
            tasks=tasks,
            queue_entries=queue_entries,
            attempts=attempts,
            receipts=receipts,
            node_ids=node_ids,
        )
        recovery_at = self._recovery_timestamp(
            controller_state=controller_state,
            tasks=tasks,
            attempts=attempts,
        )

        mutated_tasks = {
            task.task_id: task for task in tasks
        }
        mutated_attempts = {
            attempt.attempt_id: attempt for attempt in attempts
        }
        closed_attempt_count = 0
        first_attempt_closed = False

        for active_attempt in plan.attempts_to_close:
            try:
                cancelled = active_attempt.with_updates(
                    status=AttemptStatus.CANCELLED,
                    finished_at=recovery_at,
                )
            except ValueError:
                raise RepositoryDataError(
                    "Interrupted attempt cannot be closed safely"
                ) from None
            self._update_attempt_row(
                cancelled, expected_status=active_attempt.status,
            )
            mutated_attempts[cancelled.attempt_id] = cancelled
            closed_attempt_count += 1
            if not first_attempt_closed:
                self._recovery_checkpoint("after_first_attempt_close")
                first_attempt_closed = True

        failed_task_count = 0
        first_task_failed = False
        for interrupted_task in plan.tasks_to_fail:
            try:
                failed = interrupted_task.with_updates(
                    status=TaskStatus.FAILED,
                    error_code=CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
                    finished_at=recovery_at,
                    updated_at=recovery_at,
                    task_version=interrupted_task.task_version + 1,
                )
            except ValueError:
                raise RepositoryDataError(
                    "Interrupted task cannot be transitioned to FAILED"
                ) from None
            self._write_task_update(
                failed,
                expected_version=interrupted_task.task_version,
                remove_queue_entry=True,
            )
            mutated_tasks[failed.task_id] = failed
            failed_task_count += 1
            if not first_task_failed:
                self._recovery_checkpoint("after_first_task_update")
                first_task_failed = True

        self._recovery_checkpoint("after_queue_removal")
        self._recovery_checkpoint("before_epoch_rotation")

        controller_state = self._advance_controller_epoch(
            initialize=controller_state is None,
            started_at=recovery_at,
        )
        self._recovery_checkpoint("after_epoch_rotation")

        snapshot = ControllerRecoverySnapshot(
            controller_epoch=controller_state.epoch,
            previous_controller_epoch=controller_state.previous_epoch,
            recovered_at=recovery_at,
            tasks=tuple(
                mutated_tasks[task.task_id].model_copy(deep=True)
                for task in tasks
            ),
            queue_entries=plan.safe_queue_entries,
            attempts=tuple(
                mutated_attempts[attempt.attempt_id].model_copy(deep=True)
                for attempt in attempts
            ),
            receipts=tuple(
                receipt.model_copy(deep=True) for receipt in receipts
            ),
            recovered_queued_task_count=len(plan.safe_queue_entries),
            failed_interrupted_task_count=failed_task_count,
            closed_active_attempt_count=closed_attempt_count,
            preserved_terminal_task_count=(
                plan.preserved_terminal_task_count
            ),
            preserved_receipt_count=len(receipts),
            interrupted_worker_ids=plan.interrupted_worker_ids,
        )
        return snapshot

    def _plan_controller_recovery(
        self,
        *,
        tasks: Sequence[TaskRecord],
        queue_entries: Sequence[PersistedQueueEntry],
        attempts: Sequence[ExecutionAttempt],
        receipts: Sequence[ResultReceipt],
        node_ids: set[str],
    ) -> _RecoveryPlan:
        task_by_id: dict[str, TaskRecord] = {}
        for task in tasks:
            if task.task_id in task_by_id:
                raise RepositoryDataError("Duplicate persisted task")
            task_by_id[task.task_id] = task
            self._validate_recovery_task(task, node_ids)

        attempt_by_id: dict[UUID, ExecutionAttempt] = {}
        attempts_by_task: dict[str, list[ExecutionAttempt]] = {}
        for attempt in attempts:
            if attempt.attempt_id in attempt_by_id:
                raise RepositoryDataError("Duplicate persisted attempt")
            task = task_by_id.get(attempt.task_id)
            if task is None:
                raise RepositoryDataError(
                    "Persisted attempt references a missing task"
                )
            if attempt.worker_id not in node_ids:
                raise RepositoryDataError(
                    "Persisted attempt references an unknown Worker"
                )
            attempt_by_id[attempt.attempt_id] = attempt
            attempts_by_task.setdefault(attempt.task_id, []).append(attempt)

        receipt_by_attempt: dict[UUID, ResultReceipt] = {}
        for receipt in receipts:
            if receipt.attempt_id in receipt_by_attempt:
                raise RepositoryDataError("Duplicate persisted receipt")
            attempt = attempt_by_id.get(receipt.attempt_id)
            if attempt is None:
                raise RepositoryDataError(
                    "Persisted receipt references a missing attempt"
                )
            task = task_by_id.get(attempt.task_id)
            if task is None:
                raise RepositoryDataError(
                    "Persisted receipt references a missing task"
                )
            self._validate_receipt_attempt_binding(receipt, attempt)
            self._validate_receipt_task_binding(receipt, attempt, task)
            receipt_by_attempt[receipt.attempt_id] = receipt

        for attempt in attempts:
            if (
                attempt.status in _RECOVERY_RESULT_ATTEMPT_STATUSES
                and attempt.attempt_id not in receipt_by_attempt
            ):
                raise RepositoryDataError(
                    "Result-bearing attempt has no accepted receipt"
                )

        queue_by_task: dict[str, PersistedQueueEntry] = {}
        queue_sequences: set[int] = set()
        for entry in queue_entries:
            if entry.task_id in queue_by_task:
                raise RepositoryDataError("Duplicate persisted queue task")
            if entry.sequence in queue_sequences:
                raise RepositoryDataError("Duplicate persisted queue sequence")
            task = task_by_id.get(entry.task_id)
            if task is None:
                raise RepositoryDataError(
                    "Persisted queue entry references a missing task"
                )
            if entry.priority != task.request.priority:
                raise RepositoryDataError(
                    "Persisted queue priority disagrees with task priority"
                )
            queue_by_task[entry.task_id] = entry
            queue_sequences.add(entry.sequence)

        tasks_to_fail: list[TaskRecord] = []
        attempts_to_close: list[ExecutionAttempt] = []
        safe_queued_ids: set[str] = set()
        interrupted_workers: set[str] = set()
        preserved_terminal_task_count = 0

        for task in tasks:
            task_attempts = tuple(
                attempts_by_task.get(task.task_id, ())
            )
            active_attempts = tuple(
                attempt for attempt in task_attempts
                if attempt.status in _RECOVERY_ACTIVE_ATTEMPT_STATUSES
            )
            terminal_attempts = tuple(
                attempt for attempt in task_attempts
                if attempt.status not in _RECOVERY_ACTIVE_ATTEMPT_STATUSES
            )
            if len(active_attempts) > 1:
                raise RepositoryDataError(
                    "Task has multiple active attempts"
                )
            for attempt in task_attempts:
                if task.selected_node_id is not None:
                    self._validate_attempt_task_binding(attempt, task)
                elif task.status not in {TaskStatus.QUEUED, TaskStatus.FILTERING}:
                    raise RepositoryDataError(
                        "Attempt relationship is inconsistent with the task"
                    )

            if task.status in _RECOVERY_TERMINAL_TASK_STATUSES:
                preserved_terminal_task_count += 1
                if active_attempts:
                    if not (
                        task.status is TaskStatus.FAILED
                        and task.error_code
                        == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
                    ):
                        raise RepositoryDataError(
                            "Terminal task has an unexplained active attempt"
                        )
                    if terminal_attempts:
                        raise RepositoryDataError(
                            "Terminal task mixes active and terminal attempts"
                        )
                    attempt = active_attempts[0]
                    attempts_to_close.append(attempt)
                    if attempt.status is AttemptStatus.RUNNING:
                        interrupted_workers.add(attempt.worker_id)
                for attempt in terminal_attempts:
                    self._validate_recovery_terminal_attempt_pair(
                        attempt, task,
                    )
                continue

            if terminal_attempts:
                raise RepositoryDataError(
                    "Active task has an unexplained terminal attempt"
                )

            if task.status is TaskStatus.QUEUED:
                if self._task_has_recovery_evidence(task, task_attempts):
                    tasks_to_fail.append(task)
                    if active_attempts:
                        attempts_to_close.append(active_attempts[0])
                        if active_attempts[0].status is AttemptStatus.RUNNING:
                            interrupted_workers.add(
                                active_attempts[0].worker_id
                            )
                else:
                    if task.task_id not in queue_by_task:
                        raise RepositoryDataError(
                            "Queued task is missing its persisted queue entry"
                        )
                    safe_queued_ids.add(task.task_id)
                continue

            if task.status in {TaskStatus.SCHEDULED, TaskStatus.RUNNING}:
                if task.selected_node_id is None:
                    raise RepositoryDataError(
                        "Scheduled/running task is missing its selection"
                    )
                if (
                    task.status is TaskStatus.SCHEDULED
                    and active_attempts
                    and active_attempts[0].status is not AttemptStatus.OFFERED
                ):
                    raise RepositoryDataError(
                        "Scheduled task has a non-OFFERED active attempt"
                    )
                if (
                    task.status is TaskStatus.RUNNING
                    and active_attempts
                    and active_attempts[0].status is not AttemptStatus.RUNNING
                ):
                    raise RepositoryDataError(
                        "Running task has a non-RUNNING active attempt"
                    )

            if active_attempts:
                attempts_to_close.append(active_attempts[0])
                if active_attempts[0].status is AttemptStatus.RUNNING:
                    interrupted_workers.add(
                        active_attempts[0].worker_id
                    )
            tasks_to_fail.append(task)

        for entry in queue_entries:
            task = task_by_id[entry.task_id]
            if task.status in _RECOVERY_TERMINAL_TASK_STATUSES:
                raise RepositoryDataError(
                    "Terminal task has an active queue entry"
                )

        safe_queue_entries = tuple(
            entry for entry in queue_entries
            if entry.task_id in safe_queued_ids
        )
        if len(safe_queue_entries) != len(safe_queued_ids):
            raise RepositoryDataError(
                "Recovered queued task count is inconsistent"
            )

        return _RecoveryPlan(
            tasks_to_fail=tuple(tasks_to_fail),
            attempts_to_close=tuple(attempts_to_close),
            safe_queue_entries=safe_queue_entries,
            interrupted_worker_ids=tuple(sorted(interrupted_workers)),
            preserved_terminal_task_count=preserved_terminal_task_count,
        )

    def _validate_recovery_task(
        self,
        task: TaskRecord,
        node_ids: set[str],
    ) -> None:
        if task.updated_at < task.created_at:
            raise RepositoryDataError("Task updated_at precedes created_at")
        if task.started_at is not None and task.started_at < task.created_at:
            raise RepositoryDataError("Task started_at precedes created_at")
        if task.finished_at is not None:
            lower_bound = task.started_at or task.created_at
            if task.finished_at < lower_bound:
                raise RepositoryDataError(
                    "Task finished_at precedes its lifecycle start"
                )
        if (
            task.selected_node_id is not None
            and task.selected_node_id not in node_ids
        ):
            raise RepositoryDataError(
                "Task references an unknown selected Worker"
            )
        if (
            task.status in _RECOVERY_TERMINAL_TASK_STATUSES
            and task.finished_at is None
        ):
            raise RepositoryDataError(
                "Terminal task is missing its finish timestamp"
            )
        if task.status is TaskStatus.RUNNING and task.started_at is None:
            raise RepositoryDataError(
                "Running task is missing its start timestamp"
            )

        if task.result is not None:
            if task.result.status not in {
                TaskStatus.COMPLETED, TaskStatus.FAILED,
            }:
                raise RepositoryDataError(
                    "Task result has an invalid terminal status"
                )
            if task.status is TaskStatus.COMPLETED and (
                task.result.status is not TaskStatus.COMPLETED
                or task.result.success is not True
            ):
                raise RepositoryDataError(
                    "Completed task result is inconsistent"
                )
            if task.status is TaskStatus.FAILED and (
                task.result.status is not TaskStatus.FAILED
                or task.result.success is not False
            ):
                raise RepositoryDataError(
                    "Failed task result is inconsistent"
                )
            if task.status in {
                TaskStatus.CANCELLED, TaskStatus.REJECTED,
            }:
                raise RepositoryDataError(
                    "Cancelled/rejected task cannot retain a result"
                )

    def _validate_recovery_terminal_attempt_pair(
        self,
        attempt: ExecutionAttempt,
        task: TaskRecord,
    ) -> None:
        self._validate_attempt_task_binding(attempt, task)
        if attempt.status in _RECOVERY_RESULT_ATTEMPT_STATUSES:
            if task.status.value != attempt.status.value:
                raise RepositoryDataError(
                    "Terminal attempt and task status disagree"
                )
            return
        if attempt.status is AttemptStatus.CANCELLED:
            if task.status is TaskStatus.CANCELLED:
                return
            if (
                task.status is TaskStatus.FAILED
                and task.error_code
                == CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN
            ):
                return
            raise RepositoryDataError(
                "Cancelled attempt and task status disagree"
            )
        if attempt.status is AttemptStatus.EXPIRED:
            if task.status is not TaskStatus.FAILED:
                raise RepositoryDataError(
                    "Expired attempt and task status disagree"
                )
            return
        raise RepositoryDataError(
            "Unknown terminal attempt lifecycle state"
        )

    @staticmethod
    def _task_has_recovery_evidence(
        task: TaskRecord,
        attempts: Sequence[ExecutionAttempt],
    ) -> bool:
        return bool(attempts) or any((
            task.selected_node_id is not None,
            task.started_at is not None,
            task.finished_at is not None,
            task.result is not None,
            task.error_code is not None,
        ))

    @staticmethod
    def _recovery_timestamp(
        *,
        controller_state: PersistedControllerState | None,
        tasks: Sequence[TaskRecord],
        attempts: Sequence[ExecutionAttempt],
    ) -> datetime:
        candidates = [datetime.now(timezone.utc)]
        if controller_state is not None:
            candidates.append(controller_state.started_at)
        for task in tasks:
            candidates.extend((
                task.created_at, task.updated_at,
                *([task.started_at] if task.started_at is not None else []),
                *([task.finished_at] if task.finished_at is not None else []),
            ))
        for attempt in attempts:
            candidates.extend((
                attempt.created_at,
                *([attempt.started_at] if attempt.started_at is not None else []),
                *([attempt.finished_at] if attempt.finished_at is not None else []),
            ))
        return max(candidates).astimezone(timezone.utc)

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

        with self.transaction():
            self._write_task_update(
                record, expected_version, remove_queue_entry,
            )

        return record.model_copy(deep=True)

    def _write_task_update(
        self,
        record: TaskRecord,
        expected_version: int,
        remove_queue_entry: bool | None = None,
    ) -> None:
        """Write one conditional task update inside an existing transaction."""

        values = self._task_insert_values(record)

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

        Attempt/Receipt persistence is implemented in Stage 4.6.4. Recovery
        still reads this evidence only; full active-attempt restoration is
        deferred to Stage 4.6.5.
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

    # ==================================
    # Attempt and Receipt persistence (Stage 4.6.4)
    # ==================================

    _ATTEMPT_SELECT = """
        SELECT attempt_id, task_id, worker_id, controller_epoch,
               selected_trust_version, status, created_at, started_at,
               finished_at, expires_at, result_digest
        FROM attempts
    """

    _RECEIPT_SELECT = """
        SELECT attempt_id, task_id, worker_id, controller_epoch, status,
               task_version, result_digest, accepted_at
        FROM receipts
    """

    _ATTEMPT_TERMINAL = frozenset({
        AttemptStatus.COMPLETED,
        AttemptStatus.FAILED,
        AttemptStatus.CANCELLED,
        AttemptStatus.EXPIRED,
    })
    _ATTEMPT_NEXT = {
        AttemptStatus.OFFERED: frozenset({
            AttemptStatus.RUNNING,
            AttemptStatus.CANCELLED,
            AttemptStatus.EXPIRED,
        }),
        AttemptStatus.RUNNING: frozenset({
            AttemptStatus.COMPLETED,
            AttemptStatus.FAILED,
            AttemptStatus.CANCELLED,
            AttemptStatus.EXPIRED,
        }),
        AttemptStatus.COMPLETED: frozenset(),
        AttemptStatus.FAILED: frozenset(),
        AttemptStatus.CANCELLED: frozenset(),
        AttemptStatus.EXPIRED: frozenset(),
    }

    def save_attempt(self, attempt: ExecutionAttempt) -> ExecutionAttempt:
        """Insert one canonical execution attempt."""

        attempt = _validate_model_instance(
            attempt, ExecutionAttempt, "attempt",
        )

        with self.transaction():
            self._insert_attempt_row(attempt)

        return attempt.model_copy(deep=True)

    def get_attempt(self, attempt_id: UUID) -> ExecutionAttempt | None:
        row = self.fetchone(
            f"{self._ATTEMPT_SELECT} WHERE attempt_id = ?",
            (str(attempt_id),),
        )
        if row is None:
            return None
        return self._attempt_from_row(row)

    def list_attempts(
        self,
        *,
        status: AttemptStatus | None = None,
        task_id: str | None = None,
    ) -> list[ExecutionAttempt]:
        clauses: list[str] = []
        parameters: list[object] = []
        if status is not None:
            if not isinstance(status, AttemptStatus):
                raise RepositoryDataError("Invalid attempt status filter")
            clauses.append("status = ?")
            parameters.append(status.value)
        if task_id is not None:
            if not isinstance(task_id, str) or not task_id:
                raise RepositoryDataError("Invalid attempt task filter")
            clauses.append("task_id = ?")
            parameters.append(task_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.fetchall(
            f"{self._ATTEMPT_SELECT}{where} "
            "ORDER BY created_at ASC, attempt_id ASC",
            tuple(parameters),
        )
        return [self._attempt_from_row(row) for row in rows]

    def load_attempts(self) -> list[ExecutionAttempt]:
        """Alias for the Stage 4.6.5 recovery hydration path."""

        return self.list_attempts()

    def update_attempt(
        self,
        attempt: ExecutionAttempt,
        *,
        expected_status: AttemptStatus | None = None,
    ) -> ExecutionAttempt:
        """Conditionally update an attempt using an allowed lifecycle move."""

        attempt = _validate_model_instance(
            attempt, ExecutionAttempt, "attempt",
        )

        with self.transaction():
            current = self._attempt_current_status(attempt.attempt_id)
            if current is None:
                raise RepositoryAttemptNotFound(attempt.attempt_id)
            if (
                expected_status is not None
                and current is not expected_status
            ):
                raise RepositoryAttemptStateConflict(
                    "Attempt status differs from the expected state"
                )
            if current is attempt.status:
                if current in self._ATTEMPT_TERMINAL:
                    return self._attempt_from_row(
                        self.fetchone(
                            f"{self._ATTEMPT_SELECT} WHERE attempt_id = ?",
                            (str(attempt.attempt_id),),
                        )
                    )
                # Active → same status is not a lifecycle transition.
                raise RepositoryAttemptStateConflict(
                    "Attempt is already in the requested state"
                )
            if attempt.status not in self._ATTEMPT_NEXT[current]:
                raise RepositoryAttemptStateConflict(
                    "Illegal attempt lifecycle transition"
                )
            self._update_attempt_row(attempt, expected_status=current)

        return attempt.model_copy(deep=True)

    def _attempt_current_status(
        self, attempt_id: UUID,
    ) -> AttemptStatus | None:
        row = self.fetchone(
            "SELECT status FROM attempts WHERE attempt_id = ?",
            (str(attempt_id),),
        )
        if row is None:
            return None
        try:
            return AttemptStatus(row[0])
        except (ValueError, TypeError):
            raise RepositoryDataError(
                "Persisted attempt status is invalid"
            ) from None

    def _insert_attempt_row(self, attempt: ExecutionAttempt) -> None:
        existing = self.fetchone(
            "SELECT 1 FROM attempts WHERE attempt_id = ?",
            (str(attempt.attempt_id),),
        )
        if existing is not None:
            raise RepositoryDuplicateAttempt(attempt.attempt_id)

        try:
            self.execute(
                """
                INSERT INTO attempts (
                    attempt_id, task_id, worker_id, controller_epoch,
                    selected_trust_version, status, created_at, started_at,
                    finished_at, expires_at, result_digest
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._attempt_insert_values(attempt),
            )
        except sqlite3.IntegrityError:
            raise RepositoryDataError(
                "Persisted attempt violates persistence constraints"
            ) from None

    @staticmethod
    def _attempt_insert_values(attempt: ExecutionAttempt) -> tuple:
        return (
            str(attempt.attempt_id),
            attempt.task_id,
            attempt.worker_id,
            str(attempt.controller_epoch),
            attempt.selected_trust_version,
            attempt.status.value,
            _utc_timestamp(attempt.created_at),
            _utc_timestamp(attempt.started_at),
            _utc_timestamp(attempt.finished_at),
            _utc_timestamp(attempt.expires_at),
            attempt.result_digest,
        )

    def _update_attempt_row(
        self,
        attempt: ExecutionAttempt,
        *,
        expected_status: AttemptStatus,
    ) -> None:
        cursor = self.execute(
            """
            UPDATE attempts
            SET status = ?, started_at = ?, finished_at = ?, result_digest = ?
            WHERE attempt_id = ? AND status = ?
            """,
            (
                attempt.status.value,
                _utc_timestamp(attempt.started_at),
                _utc_timestamp(attempt.finished_at),
                attempt.result_digest,
                str(attempt.attempt_id),
                expected_status.value,
            ),
        )
        if cursor.rowcount != 1:
            current = self._attempt_current_status(attempt.attempt_id)
            if current is None:
                raise RepositoryAttemptNotFound(attempt.attempt_id)
            raise RepositoryAttemptStateConflict(
                "Attempt status changed concurrently"
            )

    @classmethod
    def _attempt_from_row(cls, row) -> ExecutionAttempt:
        if row is None:
            raise RepositoryDataError("Persisted attempt is missing")

        (
            attempt_id,
            task_id,
            worker_id,
            controller_epoch,
            selected_trust_version,
            status_value,
            created_at,
            started_at,
            finished_at,
            expires_at,
            result_digest,
        ) = row

        try:
            data = {
                "attempt_id": UUID(str(attempt_id)),
                "task_id": task_id,
                "worker_id": worker_id,
                "controller_epoch": UUID(str(controller_epoch)),
                "selected_trust_version": selected_trust_version,
                "status": AttemptStatus(status_value),
                "created_at": cls._parse_timestamp(
                    created_at, label="attempt created_at",
                ),
                "started_at": cls._parse_timestamp(
                    started_at, label="attempt started_at", optional=True,
                ),
                "finished_at": cls._parse_timestamp(
                    finished_at, label="attempt finished_at", optional=True,
                ),
                "expires_at": cls._parse_timestamp(
                    expires_at, label="attempt expires_at",
                ),
                "result_digest": result_digest,
            }
        except (ValueError, TypeError):
            raise RepositoryDataError(
                "Persisted attempt record is invalid"
            ) from None

        try:
            return ExecutionAttempt.model_validate(data)
        except (ValueError, TypeError):
            raise RepositoryDataError(
                "Persisted attempt record is incompatible"
            ) from None

    def save_receipt(self, receipt: ResultReceipt) -> ResultReceipt:
        """Insert a Receipt for an already persisted, consistent terminal result."""

        receipt = _validate_model_instance(receipt, ResultReceipt, "receipt")

        with self.transaction():
            self._load_receipt_result(receipt)
            existing = self.fetchone(
                "SELECT 1 FROM receipts WHERE attempt_id = ?",
                (str(receipt.attempt_id),),
            )
            if existing is not None:
                raise RepositoryDuplicateReceipt(receipt.attempt_id)
            self._insert_receipt_row(receipt)

        return receipt.model_copy(deep=True)

    def _insert_receipt_row(self, receipt: ResultReceipt) -> None:
        try:
            self.execute(
                """
                INSERT INTO receipts (
                    attempt_id, task_id, worker_id, controller_epoch, status,
                    task_version, result_digest, accepted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(receipt.attempt_id),
                    receipt.task_id,
                    receipt.worker_id,
                    str(receipt.controller_epoch),
                    receipt.status.value,
                    receipt.task_version,
                    receipt.result_digest,
                    _utc_timestamp(receipt.accepted_at),
                ),
            )
        except sqlite3.IntegrityError:
            raise RepositoryDataError(
                "Persisted receipt violates persistence constraints"
            ) from None

    def _validate_receipt_attempt_binding(
        self,
        receipt: ResultReceipt,
        attempt: ExecutionAttempt,
    ) -> None:
        if (
            receipt.attempt_id != attempt.attempt_id
            or receipt.task_id != attempt.task_id
            or receipt.worker_id != attempt.worker_id
            or receipt.controller_epoch != attempt.controller_epoch
        ):
            raise RepositoryDataError(
                "Receipt does not match its execution attempt"
            )
        if (
            attempt.status.value != receipt.status.value
            or attempt.result_digest != receipt.result_digest
            or attempt.finished_at != receipt.accepted_at
        ):
            raise RepositoryDataError(
                "Receipt does not match the terminal attempt result"
            )

    def _validate_receipt_task_binding(
        self,
        receipt: ResultReceipt,
        attempt: ExecutionAttempt,
        task: TaskRecord,
    ) -> None:
        self._validate_attempt_task_binding(attempt, task)
        if task.task_version != receipt.task_version or task.status is not receipt.status:
            raise RepositoryDataError(
                "Receipt does not match the terminal task version and status"
            )
        result = task.result
        if (
            result is None
            or result.task_id != receipt.task_id
            or result.node_id != receipt.worker_id
            or result.status is not receipt.status
            or result.success != (receipt.status is TaskStatus.COMPLETED)
        ):
            raise RepositoryDataError(
                "Receipt does not match the persisted task result"
            )

    def _load_receipt_result(
        self, receipt: ResultReceipt,
    ) -> tuple[ExecutionAttempt, TaskRecord]:
        """Verify the complete terminal result within the caller's transaction."""
        attempt = self.get_attempt(receipt.attempt_id)
        if attempt is None:
            raise RepositoryAttemptNotFound(receipt.attempt_id)
        self._validate_receipt_attempt_binding(receipt, attempt)
        task = self.get_task(receipt.task_id)
        if task is None:
            raise RepositoryTaskNotFound(receipt.task_id)
        self._validate_receipt_task_binding(receipt, attempt, task)
        return attempt, task

    def get_committed_result(
        self, attempt_id: UUID,
    ) -> tuple[ResultReceipt, ExecutionAttempt, TaskRecord] | None:
        """Read a receipt and its validated terminal snapshots atomically."""
        with self.transaction():
            receipt = self.get_receipt(attempt_id)
            if receipt is None:
                return None
            attempt, task = self._load_receipt_result(receipt)
            return receipt, attempt, task

    def get_receipt(self, attempt_id: UUID) -> ResultReceipt | None:
        row = self.fetchone(
            f"{self._RECEIPT_SELECT} WHERE attempt_id = ?",
            (str(attempt_id),),
        )
        if row is None:
            return None
        return self._receipt_from_row(row)

    def get_receipt_by_attempt(
        self, attempt_id: UUID,
    ) -> ResultReceipt | None:
        return self.get_receipt(attempt_id)

    def list_receipts(
        self, *, task_id: str | None = None,
    ) -> list[ResultReceipt]:
        if task_id is None:
            rows = self.fetchall(
                f"{self._RECEIPT_SELECT} "
                "ORDER BY accepted_at ASC, attempt_id ASC"
            )
        else:
            if not isinstance(task_id, str) or not task_id:
                raise RepositoryDataError("Invalid receipt task filter")
            rows = self.fetchall(
                f"{self._RECEIPT_SELECT} WHERE task_id = ? "
                "ORDER BY accepted_at ASC, attempt_id ASC",
                (task_id,),
            )
        return [self._receipt_from_row(row) for row in rows]

    @classmethod
    def _receipt_from_row(cls, row) -> ResultReceipt:
        if row is None:
            raise RepositoryDataError("Persisted receipt is missing")

        (
            attempt_id,
            task_id,
            worker_id,
            controller_epoch,
            status_value,
            task_version,
            result_digest,
            accepted_at,
        ) = row

        try:
            return ResultReceipt(
                attempt_id=UUID(str(attempt_id)),
                task_id=task_id,
                worker_id=worker_id,
                controller_epoch=UUID(str(controller_epoch)),
                status=TaskStatus(status_value),
                task_version=task_version,
                result_digest=result_digest,
                accepted_at=cls._parse_timestamp(
                    accepted_at, label="receipt accepted_at",
                ),
            )
        except (ValueError, TypeError):
            raise RepositoryDataError(
                "Persisted receipt record is invalid"
            ) from None

    @classmethod
    def _validate_attempt_task_binding(
        cls,
        attempt: ExecutionAttempt,
        task: TaskRecord,
    ) -> None:
        if attempt.task_id != task.task_id:
            raise RepositoryDataError(
                "Attempt does not reference the persisted task"
            )
        if (
            task.selected_node_id != attempt.worker_id
            or task.selected_trust_version != attempt.selected_trust_version
        ):
            raise RepositoryDataError(
                "Attempt does not match the task selection"
            )

    def save_attempt_with_task(
        self,
        attempt: ExecutionAttempt,
        task: TaskRecord,
        *,
        expected_task_version: int,
    ) -> ExecutionAttempt:
        """Atomically insert an OFFERED attempt and persist SCHEDULED task."""

        attempt = _validate_model_instance(
            attempt, ExecutionAttempt, "attempt",
        )
        task = _validate_model_instance(task, TaskRecord, "task")
        if attempt.status is not AttemptStatus.OFFERED:
            raise RepositoryDataError("Scheduling requires an OFFERED attempt")
        if task.status is not TaskStatus.SCHEDULED:
            raise RepositoryDataError(
                "Scheduling requires a SCHEDULED task snapshot"
            )
        self._validate_attempt_task_binding(attempt, task)

        with self.transaction():
            self._insert_attempt_row(attempt)
            self._write_task_update(
                task, expected_task_version, remove_queue_entry=True,
            )

        return attempt.model_copy(deep=True)

    def start_attempt_with_task(
        self,
        attempt: ExecutionAttempt,
        task: TaskRecord,
        *,
        expected_task_version: int,
        expected_attempt_status: AttemptStatus = AttemptStatus.OFFERED,
    ) -> ExecutionAttempt:
        """Atomically persist OFFERED → RUNNING and Task RUNNING."""

        attempt = _validate_model_instance(
            attempt, ExecutionAttempt, "attempt",
        )
        task = _validate_model_instance(task, TaskRecord, "task")
        if attempt.status is not AttemptStatus.RUNNING:
            raise RepositoryDataError("Start requires a RUNNING attempt snapshot")
        if task.status is not TaskStatus.RUNNING:
            raise RepositoryDataError("Start requires a RUNNING task snapshot")
        self._validate_attempt_task_binding(attempt, task)
        if AttemptStatus.RUNNING not in self._ATTEMPT_NEXT[expected_attempt_status]:
            raise RepositoryAttemptStateConflict(
                "Illegal attempt start transition"
            )

        with self.transaction():
            current = self._attempt_current_status(attempt.attempt_id)
            if current is None:
                raise RepositoryAttemptNotFound(attempt.attempt_id)
            if current is not expected_attempt_status:
                raise RepositoryAttemptStateConflict(
                    "Attempt status differs from the expected state"
                )
            self._update_attempt_row(
                attempt, expected_status=expected_attempt_status,
            )
            self._write_task_update(
                task, expected_task_version, remove_queue_entry=True,
            )

        return attempt.model_copy(deep=True)

    def finalize_result_with_task(
        self,
        receipt: ResultReceipt,
        attempt: ExecutionAttempt,
        task: TaskRecord,
        *,
        expected_task_version: int,
        expected_attempt_status: AttemptStatus = AttemptStatus.RUNNING,
        allow_existing_receipt: bool = True,
    ) -> ResultReceipt:
        """Atomically check/insert Receipt, terminal Attempt, terminal Task.

        A matching previously accepted receipt is returned without changes;
        a conflicting digest raises ``RepositoryResultConflict``. A live
        coordinator can disable the duplicate return when it must confirm that
        the particular snapshots supplied by this call were committed.
        """

        receipt = _validate_model_instance(receipt, ResultReceipt, "receipt")
        attempt = _validate_model_instance(
            attempt, ExecutionAttempt, "attempt",
        )
        task = _validate_model_instance(task, TaskRecord, "task")
        self._validate_receipt_attempt_binding(receipt, attempt)
        self._validate_receipt_task_binding(receipt, attempt, task)
        if AttemptStatus(receipt.status.value) not in (
            self._ATTEMPT_NEXT[expected_attempt_status]
        ):
            raise RepositoryAttemptStateConflict(
                "Illegal attempt result transition"
            )

        with self.transaction():
            existing = self.get_receipt(receipt.attempt_id)
            if existing is not None:
                self._load_receipt_result(existing)
                if (
                    existing.task_id != receipt.task_id
                    or existing.worker_id != receipt.worker_id
                    or existing.controller_epoch != receipt.controller_epoch
                ):
                    raise RepositoryDataError(
                        "Accepted receipt does not match the requested attempt"
                    )
                if (
                    existing.result_digest != receipt.result_digest
                    or existing.status is not receipt.status
                ):
                    raise RepositoryResultConflict(
                        "Attempt already has a different accepted result"
                    )
                if not allow_existing_receipt:
                    raise RepositoryDataError(
                        "Result was already committed independently"
                    )
                return existing

            current = self.get_attempt(attempt.attempt_id)
            if current is None:
                raise RepositoryAttemptNotFound(attempt.attempt_id)
            if current.status is not expected_attempt_status:
                raise RepositoryAttemptStateConflict(
                    "Attempt status differs from the expected state"
                )
            if (
                current.task_id != attempt.task_id
                or current.worker_id != attempt.worker_id
                or current.controller_epoch != attempt.controller_epoch
                or current.selected_trust_version != attempt.selected_trust_version
                or current.created_at != attempt.created_at
                or current.started_at != attempt.started_at
                or current.expires_at != attempt.expires_at
            ):
                raise RepositoryDataError(
                    "Terminal attempt disagrees with the persisted assignment"
                )
            persisted_task = self.get_task(task.task_id)
            if persisted_task is None:
                raise RepositoryTaskNotFound(task.task_id)
            self._validate_attempt_task_binding(current, persisted_task)
            if persisted_task.status is not TaskStatus.RUNNING:
                raise RepositoryDataError(
                    "Only a persisted running task can accept a new result"
                )

            self._insert_receipt_row(receipt)
            self._update_attempt_row(
                attempt, expected_status=expected_attempt_status,
            )
            self._write_task_update(
                task, expected_task_version, remove_queue_entry=True,
            )

        return receipt.model_copy(deep=True)

    def close_attempt_with_task(
        self,
        attempt: ExecutionAttempt,
        task: TaskRecord | None,
        *,
        expected_task_version: int | None = None,
        expected_attempt_status: AttemptStatus | None = None,
    ) -> ExecutionAttempt:
        """Atomically close an attempt and optionally persist its task state.

        Repeating the same close on an already-terminal attempt is idempotent.
        """

        attempt = _validate_model_instance(
            attempt, ExecutionAttempt, "attempt",
        )
        if attempt.status not in {
            AttemptStatus.CANCELLED, AttemptStatus.EXPIRED,
        }:
            raise RepositoryDataError(
                "Close requires a CANCELLED or EXPIRED attempt snapshot"
            )
        if task is not None:
            task = _validate_model_instance(task, TaskRecord, "task")
            if task.status not in {
                TaskStatus.CANCELLED, TaskStatus.FAILED,
            }:
                raise RepositoryDataError(
                    "Closed attempt requires a terminal task snapshot"
                )
            if expected_task_version is None:
                raise RepositoryDataError(
                    "Task version is required for a task close"
                )
            self._validate_attempt_task_binding(attempt, task)
        elif expected_task_version is not None:
            raise RepositoryDataError(
                "Task version is only valid with a task snapshot"
            )

        with self.transaction():
            current = self._attempt_current_status(attempt.attempt_id)
            if current is None:
                raise RepositoryAttemptNotFound(attempt.attempt_id)
            if current in self._ATTEMPT_TERMINAL:
                if current is attempt.status:
                    return self._attempt_from_row(
                        self.fetchone(
                            f"{self._ATTEMPT_SELECT} WHERE attempt_id = ?",
                            (str(attempt.attempt_id),),
                        )
                    )
                raise RepositoryAttemptStateConflict(
                    "Attempt is already terminal in another state"
                )
            if (
                expected_attempt_status is not None
                and current is not expected_attempt_status
            ):
                raise RepositoryAttemptStateConflict(
                    "Attempt status differs from the expected state"
                )
            if attempt.status not in self._ATTEMPT_NEXT[current]:
                raise RepositoryAttemptStateConflict(
                    "Illegal attempt close transition"
                )

            if task is not None:
                self._write_task_update(
                    task, expected_task_version, remove_queue_entry=True,
                )
            self._update_attempt_row(attempt, expected_status=current)

        return attempt.model_copy(deep=True)

    # =========================================
    # Typed append-only security audit persistence (Stage 4.6.6)
    # =========================================

    def save_audit_event(self, event: object) -> AuditEvent:
        """Append one validated AuditEvent or return an identical duplicate.

        Event IDs are immutable. Reusing an event ID with different content
        raises ``RepositoryAuditEventConflict``; existing rows are never
        overwritten or deleted.
        """

        try:
            validated = AuditEvent.model_validate(event)
        except (ValueError, TypeError):
            raise RepositoryDataError("Invalid audit event") from None

        try:
            with self.transaction():
                row = self.fetchone(
                    f"{_AUDIT_EVENT_SELECT} WHERE event_id = ?",
                    (str(validated.event_id),),
                )
                if row is not None:
                    existing = self._audit_event_from_row(row)
                    if existing != validated:
                        raise RepositoryAuditEventConflict(
                            validated.event_id
                        )
                    return existing

                try:
                    self._insert_audit_event_row(validated)
                except sqlite3.IntegrityError:
                    row = self.fetchone(
                        f"{_AUDIT_EVENT_SELECT} WHERE event_id = ?",
                        (str(validated.event_id),),
                    )
                    if row is None:
                        raise RepositoryError(
                            "Unable to persist audit event"
                        ) from None
                    existing = self._audit_event_from_row(row)
                    if existing != validated:
                        raise RepositoryAuditEventConflict(
                            validated.event_id
                        ) from None
                    return existing
        except RepositoryError:
            raise
        except sqlite3.Error:
            raise RepositoryError("Unable to persist audit event") from None

        return validated.model_copy(deep=True)

    def get_audit_event(self, event_id: UUID) -> AuditEvent | None:
        """Read one immutable audit event by ID."""
        if isinstance(event_id, str):
            try:
                event_id = UUID(event_id)
            except ValueError:
                raise RepositoryDataError("Invalid audit event ID") from None
        if not isinstance(event_id, UUID):
            raise RepositoryDataError("Invalid audit event ID")

        try:
            row = self.fetchone(
                f"{_AUDIT_EVENT_SELECT} WHERE event_id = ?",
                (str(event_id),),
            )
        except sqlite3.Error:
            raise RepositoryError("Unable to read audit event") from None
        if row is None:
            return None
        return self._audit_event_from_row(row)

    def list_audit_events(
        self,
        *,
        event_id: UUID | str | None = None,
        action: AuditAction | str | None = None,
        actor_type: AuditActorType | str | None = None,
        node_id: str | None = None,
        actor_id: str | None = None,
        outcome: AuditOutcome | str | None = None,
        after: datetime | None = None,
        before: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditEvent]:
        """Return a bounded, deterministic audit history snapshot.

        Results are ordered by timestamp ascending and event ID ascending.
        Exact filters cover event ID, action, actor type, node, actor and
        outcome; ``after``/``before`` form an inclusive time range.
        """
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise RepositoryDataError("Audit event limit must be between 1 and 1000")
        if type(offset) is not int or offset < 0:
            raise RepositoryDataError("Audit event offset must be non-negative")

        clauses: list[str] = []
        parameters: list[object] = []

        if event_id is not None:
            if isinstance(event_id, str):
                try:
                    event_id_value = UUID(event_id)
                except ValueError:
                    raise RepositoryDataError(
                        "Invalid audit event ID filter"
                    ) from None
            elif isinstance(event_id, UUID):
                event_id_value = event_id
            else:
                raise RepositoryDataError("Invalid audit event ID filter")
            clauses.append("event_id = ?")
            parameters.append(str(event_id_value))

        if action is not None:
            try:
                action_clause = AuditAction(action)
            except (ValueError, TypeError):
                raise RepositoryDataError("Invalid audit action filter") from None
            clauses.append("action = ?")
            parameters.append(action_clause.value)

        if actor_type is not None:
            try:
                actor_type_clause = AuditActorType(actor_type)
            except (ValueError, TypeError):
                raise RepositoryDataError(
                    "Invalid audit actor type filter"
                ) from None
            clauses.append("actor_type = ?")
            parameters.append(actor_type_clause.value)

        if outcome is not None:
            try:
                outcome_clause = AuditOutcome(outcome)
            except (ValueError, TypeError):
                raise RepositoryDataError("Invalid audit outcome filter") from None
            clauses.append("outcome = ?")
            parameters.append(outcome_clause.value)

        for label, value in (("node_id", node_id), ("actor_id", actor_id)):
            if value is None:
                continue
            if not isinstance(value, str) or not value:
                raise RepositoryDataError(f"Invalid audit {label} filter")
            clauses.append(f"{label} = ?")
            parameters.append(value)

        timestamp_start = self._audit_time_filter(after, "after")
        timestamp_end = self._audit_time_filter(before, "before")
        if (
            timestamp_start is not None
            and timestamp_end is not None
            and timestamp_start > timestamp_end
        ):
            raise RepositoryDataError("Invalid audit time range")
        if timestamp_start is not None:
            clauses.append("timestamp >= ?")
            parameters.append(timestamp_start)
        if timestamp_end is not None:
            clauses.append("timestamp <= ?")
            parameters.append(timestamp_end)

        sql = _AUDIT_EVENT_SELECT
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp ASC, event_id ASC LIMIT ? OFFSET ?"
        parameters.extend((limit, offset))

        try:
            rows = self.fetchall(sql, parameters)
        except sqlite3.Error:
            raise RepositoryError("Unable to read audit events") from None
        return [self._audit_event_from_row(row) for row in rows]

    @staticmethod
    def _audit_time_filter(
        value: datetime | None, label: str,
    ) -> str | None:
        if value is None:
            return None
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise RepositoryDataError(f"Invalid audit {label} time")
        return _utc_timestamp(value)

    def _insert_audit_event_row(self, event: AuditEvent) -> None:
        self.execute(
            _AUDIT_EVENT_INSERT,
            (
                str(event.event_id),
                _utc_timestamp(event.timestamp),
                event.actor_id,
                event.actor_type.value,
                event.action.value,
                event.attempted_action.value
                if event.attempted_action is not None else None,
                event.node_id,
                event.previous_status.value
                if event.previous_status is not None else None,
                event.new_status.value
                if event.new_status is not None else None,
                event.previous_version,
                event.new_version,
                event.reason.value if event.reason is not None else None,
                event.outcome.value,
                event.error_code.value
                if event.error_code is not None else None,
                str(event.request_id)
                if event.request_id is not None else None,
            ),
        )

    @staticmethod
    def _audit_event_from_row(row) -> AuditEvent:
        try:
            return AuditEvent.model_validate({
                "event_id": row[0],
                "timestamp": row[1],
                "actor_id": row[2],
                "actor_type": row[3],
                "action": row[4],
                "attempted_action": row[5],
                "node_id": row[6],
                "previous_status": row[7],
                "new_status": row[8],
                "previous_version": row[9],
                "new_version": row[10],
                "reason": row[11],
                "outcome": row[12],
                "error_code": row[13],
                "request_id": row[14],
            })
        except (ValueError, TypeError):
            raise RepositoryDataError(
                "Persisted audit event is invalid"
            ) from None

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
