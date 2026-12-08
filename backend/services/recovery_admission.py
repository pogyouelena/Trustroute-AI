"""Per-Worker recovery admission for Controller restarts.

Recovery admission is deliberately independent of Trust, Runtime, Task and
Attempt status. It only decides whether a Worker has completed the recovery
reconnection requirements for the current Controller lifecycle. Existing Trust,
Runtime, policy, capability and resource checks still apply afterwards.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from uuid import UUID

from backend.database.repository import (
    CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN,
    ControllerRecoverySnapshot,
)


class RecoveryAdmissionState(str, Enum):
    WAITING_FOR_HEARTBEAT = "waiting_for_heartbeat"
    WAITING_FOR_DRAIN_CONFIRMATION = "waiting_for_drain_confirmation"
    ELIGIBLE = "eligible"


class RecoveryAdmissionError(RuntimeError):
    """Recovery admission operation failed."""


class RecoveryAdmissionEpochMismatch(RecoveryAdmissionError):
    """The confirmation belongs to a different Controller epoch."""


class RecoveryAdmissionNotIsolated(RecoveryAdmissionError):
    """The Worker is not under recovery isolation."""


class RecoveryAdmissionActiveExecution(RecoveryAdmissionError):
    """The Worker has a conflicting active current-epoch execution."""


class RecoveryAdmissionInactive(RecoveryAdmissionError):
    """Recovery admission belongs to a non-active Controller lifecycle."""


@dataclass(frozen=True, slots=True)
class DrainConfirmation:
    controller_epoch: UUID
    confirmed_at: datetime
    heartbeat_generation: int


@dataclass(frozen=True, slots=True)
class WorkerAdmissionDecision:
    worker_id: str
    state: RecoveryAdmissionState
    reason_code: str
    requires_drain_confirmation: bool
    heartbeat_observed: bool
    drain_confirmed: bool
    confirmed_at: datetime | None
    last_heartbeat_at: datetime | None


class RecoveryAdmission:
    """Track heartbeat and administrator-drain requirements per Worker.

    This object is lifecycle-scoped and is never persisted. A new Controller
    lifecycle derives fresh interruption evidence and requires fresh heartbeat
    and administrator confirmation.
    """

    def __init__(
        self,
        *,
        controller_epoch: UUID,
        isolated_worker_ids: Iterable[str],
        recovered_worker_ids: Iterable[str] = (),
        clock: Callable[[], datetime] | None = None,
    ):
        if not isinstance(controller_epoch, UUID):
            raise ValueError("controller_epoch must be a UUID")
        isolated = _unique_worker_ids(isolated_worker_ids)
        recovered = _unique_worker_ids(recovered_worker_ids)
        self._controller_epoch = controller_epoch
        self._isolated = frozenset(isolated)
        self._recovered = frozenset(recovered)
        self._clock = clock if clock is not None else (
            lambda: datetime.now(timezone.utc)
        )
        self._lock = RLock()
        self._active = True
        self._heartbeat_generation = 0
        self._worker_begin_generation: dict[str, int] = {}
        self._worker_heartbeat_generation: dict[str, int] = {}
        self._last_heartbeat_at: dict[str, datetime] = {}
        self._confirmations: dict[str, DrainConfirmation] = {}

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def controller_epoch(self) -> UUID:
        return self._controller_epoch

    @property
    def isolated_worker_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._isolated))

    @property
    def recovered_worker_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._recovered))

    def invalidate(self) -> None:
        """Invalidate this lifecycle's admission and confirmation state."""
        with self._lock:
            self._active = False
            self._confirmations.clear()

    def begin_heartbeat(self, worker_id: str) -> int:
        """Reserve a Controller-observed heartbeat generation at receipt.

        The generation is allocated before Runtime publication so a heartbeat
        accepted before administrator drain confirmation cannot be reordered
        into a post-confirmation heartbeat merely because its completion
        callback was delayed. The heartbeat becomes observed only through
        :meth:`complete_heartbeat`.
        """
        _require_worker_id(worker_id)
        with self._lock:
            if not self._active:
                raise RecoveryAdmissionInactive(
                    "Recovery admission is not active"
                )
            self._heartbeat_generation += 1
            generation = self._heartbeat_generation
            self._worker_begin_generation[worker_id] = generation
            return generation

    def complete_heartbeat(
        self,
        worker_id: str,
        generation: int,
        *,
        observed_at: datetime | None = None,
    ) -> WorkerAdmissionDecision:
        """Publish one heartbeat completion for an already reserved ticket."""
        _require_worker_id(worker_id)
        if type(generation) is not int or generation <= 0:
            raise ValueError("Heartbeat generation must be a positive integer")
        observed = self._timestamp(observed_at)
        with self._lock:
            if not self._active:
                raise RecoveryAdmissionInactive(
                    "Recovery admission is not active"
                )
            latest_begin = self._worker_begin_generation.get(worker_id, 0)
            if generation > latest_begin:
                raise ValueError("Heartbeat generation was not reserved")
            previous = self._worker_heartbeat_generation.get(worker_id, 0)
            if generation > previous:
                self._worker_heartbeat_generation[worker_id] = generation
                self._last_heartbeat_at[worker_id] = observed
            return self._decision_locked(worker_id)

    def record_heartbeat(
        self,
        worker_id: str,
        *,
        observed_at: datetime | None = None,
    ) -> WorkerAdmissionDecision:
        """Record one completed Controller-observed authenticated heartbeat."""
        generation = self.begin_heartbeat(worker_id)
        return self.complete_heartbeat(
            worker_id, generation, observed_at=observed_at,
        )

    def confirm_drained(
        self,
        worker_id: str,
        *,
        controller_epoch: UUID,
        has_active_execution: Callable[[], bool] | None = None,
        observed_at: datetime | None = None,
    ) -> WorkerAdmissionDecision:
        """Record administrator confirmation for an isolated Worker.

        The active-execution callback is evaluated before taking the admission
        lock so this path cannot invert the Dispatcher's
        AttemptRegistry-coordination -> recovery-admission lock ordering.
        """
        _require_worker_id(worker_id)
        if not isinstance(controller_epoch, UUID):
            raise ValueError("controller_epoch must be a UUID")
        if has_active_execution is not None and has_active_execution():
            raise RecoveryAdmissionActiveExecution(
                "Worker has conflicting active execution"
            )
        observed = self._timestamp(observed_at)
        with self._lock:
            if not self._active:
                raise RecoveryAdmissionInactive(
                    "Recovery admission is not active"
                )
            if controller_epoch != self._controller_epoch:
                raise RecoveryAdmissionEpochMismatch(
                    "Confirmation Controller epoch is stale"
                )
            if worker_id not in self._isolated:
                raise RecoveryAdmissionNotIsolated(
                    "Worker is not subject to recovery isolation"
                )
            existing = self._confirmations.get(worker_id)
            if existing is None:
                self._confirmations[worker_id] = DrainConfirmation(
                    controller_epoch=controller_epoch,
                    confirmed_at=observed,
                    heartbeat_generation=(
                        self._worker_begin_generation.get(worker_id, 0)
                    ),
                )
            # Repeated confirmations never reset the heartbeat requirement.
            return self._decision_locked(worker_id)

    def decision(self, worker_id: str) -> WorkerAdmissionDecision:
        _require_worker_id(worker_id)
        with self._lock:
            return self._decision_locked(worker_id)

    def is_worker_eligible(self, worker_id: str) -> bool:
        """Return whether recovery admission permits policy evaluation."""
        with self._lock:
            if not self._active:
                return False
            return (
                self._decision_locked(worker_id).state
                is RecoveryAdmissionState.ELIGIBLE
            )

    def status_summary(
        self,
        worker_ids: Iterable[str] = (),
    ) -> dict[str, object]:
        """Return safe aggregate diagnostics without Worker identities."""
        with self._lock:
            if not self._active:
                return {
                    "active": False,
                    "controller_epoch": str(self._controller_epoch),
                    "total_workers": 0,
                    "awaiting_heartbeat": 0,
                    "awaiting_drain_confirmation": 0,
                    "eligible": 0,
                    "isolated": 0,
                }
            known = set(worker_ids)
            known.update(self._recovered)
            known.update(self._isolated)
            known.update(self._worker_heartbeat_generation)
            known.update(self._worker_begin_generation)
            known.update(self._confirmations)
            counts = {
                RecoveryAdmissionState.WAITING_FOR_HEARTBEAT: 0,
                RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION: 0,
                RecoveryAdmissionState.ELIGIBLE: 0,
            }
            for worker_id in known:
                counts[self._decision_locked(worker_id).state] += 1
            return {
                "active": self._active,
                "controller_epoch": str(self._controller_epoch),
                "total_workers": len(known),
                "awaiting_heartbeat": counts[
                    RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
                ],
                "awaiting_drain_confirmation": counts[
                    RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
                ],
                "eligible": counts[RecoveryAdmissionState.ELIGIBLE],
                "isolated": len(self._isolated),
            }

    def _decision_locked(self, worker_id: str) -> WorkerAdmissionDecision:
        if not self._active:
            raise RecoveryAdmissionInactive(
                "Recovery admission is not active"
            )
        isolated = worker_id in self._isolated
        generation = self._worker_heartbeat_generation.get(worker_id, 0)
        last_heartbeat = self._last_heartbeat_at.get(worker_id)
        confirmation = self._confirmations.get(worker_id)

        if isolated and confirmation is None:
            state = RecoveryAdmissionState.WAITING_FOR_DRAIN_CONFIRMATION
            reason = "drain_confirmation_required"
        elif isolated and generation <= confirmation.heartbeat_generation:
            state = RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
            reason = "fresh_heartbeat_required_after_confirmation"
        elif generation == 0:
            state = RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
            reason = "fresh_heartbeat_required"
        else:
            state = RecoveryAdmissionState.ELIGIBLE
            reason = "eligible"

        return WorkerAdmissionDecision(
            worker_id=worker_id,
            state=state,
            reason_code=reason,
            requires_drain_confirmation=isolated,
            heartbeat_observed=generation > 0,
            drain_confirmed=confirmation is not None,
            confirmed_at=(
                confirmation.confirmed_at if confirmation is not None else None
            ),
            last_heartbeat_at=last_heartbeat,
        )

    def _timestamp(self, observed_at: datetime | None) -> datetime:
        value = observed_at if observed_at is not None else self._clock()
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError("Recovery admission timestamp must be timezone-aware")
        return value.astimezone(timezone.utc)


def derive_interrupted_worker_ids(
    snapshot: ControllerRecoverySnapshot | None,
) -> tuple[str, ...]:
    """Conservatively derive Workers with possibly unresolved old execution."""
    if snapshot is None:
        return ()

    interrupted: set[str] = set(snapshot.interrupted_worker_ids)
    attempts_by_task: dict[str, list[object]] = {}
    receipt_attempt_ids = {
        receipt.attempt_id for receipt in snapshot.receipts
    }
    for attempt in snapshot.attempts:
        attempts_by_task.setdefault(attempt.task_id, []).append(attempt)
        # A started Attempt without a committed Receipt is unresolved remote
        # execution evidence even if it was already closed CANCELLED/EXPIRED.
        if (
            attempt.started_at is not None
            and attempt.attempt_id not in receipt_attempt_ids
        ):
            interrupted.add(attempt.worker_id)

    for task in snapshot.tasks:
        if task.error_code != CONTROLLER_RESTART_EXECUTION_STATE_UNKNOWN:
            continue
        if task.selected_node_id is not None:
            interrupted.add(task.selected_node_id)
        for attempt in attempts_by_task.get(task.task_id, ()):
            interrupted.add(attempt.worker_id)
    return tuple(sorted(interrupted))


def has_recovery_history(
    snapshot: ControllerRecoverySnapshot | None,
) -> bool:
    return bool(
        snapshot is not None
        and (snapshot.tasks or snapshot.attempts or snapshot.receipts)
    )


def _unique_worker_ids(worker_ids: Iterable[str]) -> tuple[str, ...]:
    result: set[str] = set()
    for worker_id in worker_ids:
        _require_worker_id(worker_id)
        result.add(worker_id)
    return tuple(sorted(result))


def _require_worker_id(worker_id: str) -> None:
    if not isinstance(worker_id, str) or not worker_id:
        raise ValueError("Invalid Worker identity")
