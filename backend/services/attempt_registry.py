from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from threading import RLock
from uuid import UUID, uuid4

from backend.database.repository import SQLiteRepository
from backend.models.execution import AttemptStatus, ExecutionAttempt, ResultReceipt


_ACTIVE_STATUSES = frozenset({AttemptStatus.OFFERED, AttemptStatus.RUNNING})


class ExecutionAttemptError(ValueError):
    """An execution attempt operation could not be applied."""


class AttemptNotFound(ExecutionAttemptError):
    """The attempt ID is unknown to this registry."""


class AttemptConflict(ExecutionAttemptError):
    """An attempt already exists or its current state disallows the operation."""


class AttemptExpired(ExecutionAttemptError):
    """The attempt deadline has passed."""


class ResultConflict(ExecutionAttemptError):
    """A different result has already been accepted for this attempt."""


class ExecutionPublicationError(RuntimeError):
    """Durable execution state could not be safely published in memory."""


class AttemptRegistry:
    """In-memory attempt and receipt storage scoped to one Controller epoch.

    Commit callbacks are synchronous in-memory task transitions. Persist
    callbacks are invoked before any attempt/receipt publication and are
    supplied by ExecutionDispatcher to write the attempt/receipt plus the
    corresponding task state in one repository transaction. A repository-backed
    registry requires this callback for each lifecycle mutation. Callbacks must
    not reenter the registry or perform external work beyond that persistence.
    """

    def __init__(
        self,
        *,
        controller_epoch: UUID | None = None,
        repository: SQLiteRepository | None = None,
    ):
        if repository is not None and not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")
        self._controller_epoch = controller_epoch if controller_epoch is not None else uuid4()
        self._lock = RLock()
        self._attempts: dict[UUID, ExecutionAttempt] = {}
        self._active_attempt_ids: dict[UUID, None] = {}
        self._offered_by_worker: dict[str, dict[UUID, None]] = {}
        self._latest_by_task: dict[str, UUID] = {}
        self._receipts: dict[UUID, ResultReceipt] = {}
        # Historical execution is deliberately separate from every current-
        # epoch lookup used by Worker offers, Start, Result and expiry.
        self._historical_attempts: dict[UUID, ExecutionAttempt] = {}
        self._historical_receipts: dict[UUID, ResultReceipt] = {}
        self._historical_latest_by_task: dict[str, UUID] = {}
        self._repository = repository
        self._publication_failed = False

    @property
    def repository(self) -> SQLiteRepository | None:
        return self._repository

    @property
    def controller_epoch(self) -> UUID:
        return self._controller_epoch

    @contextmanager
    def coordination(self) -> Iterator[None]:
        """Serialize dispatcher operations using this registry's lock."""
        with self._lock:
            self._require_consistent_publication()
            yield

    def _require_consistent_publication(self) -> None:
        if self._publication_failed:
            raise ExecutionPublicationError("Execution persistence requires reconciliation")

    def _mark_publication_failed(self) -> None:
        # Dispatcher calls this while holding the coordination lock.
        self._publication_failed = True

    def get_attempt(self, attempt_id: UUID) -> ExecutionAttempt:
        with self._lock:
            return self._get_attempt(attempt_id).model_copy(deep=True)

    def get_for_task(self, task_id: str) -> ExecutionAttempt | None:
        """Return the task's latest attempt, including terminal attempts."""
        with self._lock:
            attempt_id = self._latest_by_task.get(task_id)
            if attempt_id is None:
                return None
            return self._attempts[attempt_id].model_copy(deep=True)

    def get_receipt(self, attempt_id: UUID) -> ResultReceipt | None:
        with self._lock:
            receipt = self._receipts.get(attempt_id)
            return receipt.model_copy(deep=True) if receipt is not None else None

    # ==================================
    # Historical execution indexes
    # ==================================

    def hydrate_historical(
        self,
        attempts: Iterable[ExecutionAttempt],
        receipts: Iterable[ResultReceipt],
    ) -> None:
        """Restore history without making it current execution state.

        This is reconstruction of already committed records, not a lifecycle
        mutation. No persistence callback is invoked and the records never enter
        the current attempt, active, offer or receipt indexes used by Worker
        operations.
        """
        historical: dict[UUID, ExecutionAttempt] = {}
        for attempt in attempts:
            if not isinstance(attempt, ExecutionAttempt):
                raise ValueError("hydrate_historical requires ExecutionAttempt entries")
            if attempt.attempt_id in historical:
                raise ValueError("Duplicate historical execution attempt")
            if attempt.status in _ACTIVE_STATUSES:
                raise ValueError("Historical attempts must be terminal")
            historical[attempt.attempt_id] = attempt.model_copy(deep=True)

        historical_receipts: dict[UUID, ResultReceipt] = {}
        for receipt in receipts:
            if not isinstance(receipt, ResultReceipt):
                raise ValueError("hydrate_historical requires ResultReceipt entries")
            if receipt.attempt_id in historical_receipts:
                raise ValueError("Duplicate historical execution receipt")
            attempt = historical.get(receipt.attempt_id)
            if attempt is None:
                raise ValueError("Historical receipt references an unknown attempt")
            if (
                receipt.task_id != attempt.task_id
                or receipt.worker_id != attempt.worker_id
                or receipt.controller_epoch != attempt.controller_epoch
                or receipt.status.value != attempt.status.value
                or receipt.result_digest != attempt.result_digest
                or receipt.accepted_at != attempt.finished_at
            ):
                raise ValueError("Historical receipt does not match its attempt")
            if receipt.status.value not in {
                AttemptStatus.COMPLETED.value, AttemptStatus.FAILED.value,
            }:
                raise ValueError("Historical receipt has an invalid terminal status")
            historical_receipts[receipt.attempt_id] = receipt.model_copy(deep=True)

        latest: dict[str, UUID] = {}
        for attempt in historical.values():
            current_id = latest.get(attempt.task_id)
            if current_id is None:
                latest[attempt.task_id] = attempt.attempt_id
                continue
            current = historical[current_id]
            if (attempt.created_at, str(attempt.attempt_id)) > (
                current.created_at, str(current_id)
            ):
                latest[attempt.task_id] = attempt.attempt_id

        with self._lock:
            current_ids = set(self._attempts)
            if current_ids.intersection(historical):
                raise ValueError("Historical and current attempt indexes overlap")
            self._historical_attempts = historical
            self._historical_receipts = historical_receipts
            self._historical_latest_by_task = latest

    def get_historical_attempt(
        self, attempt_id: UUID,
    ) -> ExecutionAttempt | None:
        with self._lock:
            attempt = self._historical_attempts.get(attempt_id)
            return attempt.model_copy(deep=True) if attempt is not None else None

    def get_historical_for_task(
        self, task_id: str,
    ) -> ExecutionAttempt | None:
        with self._lock:
            attempt_id = self._historical_latest_by_task.get(task_id)
            attempt = (
                self._historical_attempts.get(attempt_id)
                if attempt_id is not None else None
            )
            return attempt.model_copy(deep=True) if attempt is not None else None

    def get_historical_receipt(
        self, attempt_id: UUID,
    ) -> ResultReceipt | None:
        with self._lock:
            receipt = self._historical_receipts.get(attempt_id)
            return receipt.model_copy(deep=True) if receipt is not None else None

    def list_historical_attempts_for_task(
        self, task_id: str,
    ) -> list[ExecutionAttempt]:
        with self._lock:
            attempts = [
                attempt.model_copy(deep=True)
                for attempt in self._historical_attempts.values()
                if attempt.task_id == task_id
            ]
        return sorted(
            attempts, key=lambda attempt: (attempt.created_at, str(attempt.attempt_id))
        )

    def list_historical_attempts(self) -> list[ExecutionAttempt]:
        with self._lock:
            attempts = list(self._historical_attempts.values())
        return sorted(
            (
                attempt.model_copy(deep=True)
                for attempt in attempts
            ),
            key=lambda attempt: (attempt.created_at, str(attempt.attempt_id)),
        )

    def list_historical_receipts(self) -> list[ResultReceipt]:
        with self._lock:
            receipts = list(self._historical_receipts.values())
        return sorted(
            (
                receipt.model_copy(deep=True)
                for receipt in receipts
            ),
            key=lambda receipt: (receipt.accepted_at, str(receipt.attempt_id)),
        )

    def active_attempt_count(self) -> int:
        with self._lock:
            return len(self._active_attempt_ids)

    def has_active_attempt_for_worker(self, worker_id: str) -> bool:
        with self._lock:
            return any(
                self._attempts[attempt_id].worker_id == worker_id
                for attempt_id in self._active_attempt_ids
            )

    @property
    def requires_reconciliation(self) -> bool:
        """Whether a publication/integrity fault disabled this registry."""
        with self._lock:
            return self._publication_failed

    def historical_attempt_count(self) -> int:
        with self._lock:
            return len(self._historical_attempts)

    def historical_receipt_count(self) -> int:
        with self._lock:
            return len(self._historical_receipts)

    def list_offers_for_worker(self, worker_id: str) -> list[ExecutionAttempt]:
        """Return detached OFFERED candidates in publication order for one worker."""
        with self._lock:
            offer_ids = self._offered_by_worker.get(worker_id)
            if offer_ids is None:
                return []
            return [self._attempts[attempt_id].model_copy(deep=True) for attempt_id in offer_ids]

    def create_attempt(
        self,
        attempt: ExecutionAttempt,
        *,
        commit: Callable[[], object] | None = None,
        persist: Callable[[ExecutionAttempt], object] | None = None,
    ) -> ExecutionAttempt:
        candidate = attempt.with_updates()
        with self._lock:
            if candidate.controller_epoch != self._controller_epoch:
                raise AttemptConflict("Attempt belongs to a different Controller epoch")
            if candidate.status != AttemptStatus.OFFERED:
                raise AttemptConflict("A new attempt must be offered")
            if candidate.attempt_id in self._attempts:
                raise AttemptConflict("Attempt ID is already registered")
            current_id = self._latest_by_task.get(candidate.task_id)
            if current_id is not None and self._attempts[current_id].status in _ACTIVE_STATUSES:
                raise AttemptConflict("Task already has an active attempt")
            snapshot = self._publish_attempt(candidate, commit, persist)
            self._latest_by_task[candidate.task_id] = candidate.attempt_id
            return snapshot

    def start_attempt(
        self,
        attempt_id: UUID,
        now: datetime,
        *,
        commit: Callable[[], object] | None = None,
        persist: Callable[[ExecutionAttempt], object] | None = None,
    ) -> ExecutionAttempt:
        _require_aware(now)
        with self._lock:
            attempt = self._get_attempt(attempt_id)
            if attempt.status != AttemptStatus.OFFERED:
                raise AttemptConflict("Attempt cannot be started from its current status")
            if now >= attempt.expires_at:
                raise AttemptExpired("Attempt deadline has passed")
            candidate = attempt.with_updates(status=AttemptStatus.RUNNING, started_at=now)
            return self._publish_attempt(candidate, commit, persist)

    def finalize_result(
        self,
        receipt: ResultReceipt,
        *,
        commit: Callable[[], object] | None = None,
        persist: Callable[[ExecutionAttempt], object] | None = None,
    ) -> ResultReceipt:
        candidate_receipt = ResultReceipt.model_validate(receipt.model_dump(mode="python"))
        with self._lock:
            self._require_consistent_publication()
            attempt = self._get_attempt(candidate_receipt.attempt_id)
            if (
                candidate_receipt.task_id != attempt.task_id
                or candidate_receipt.worker_id != attempt.worker_id
                or candidate_receipt.controller_epoch != attempt.controller_epoch
            ):
                raise AttemptConflict("Receipt does not match the execution attempt")

            accepted = self._receipts.get(attempt.attempt_id)
            if accepted is not None:
                if (
                    accepted.result_digest != candidate_receipt.result_digest
                    or accepted.status != candidate_receipt.status
                ):
                    raise ResultConflict("Attempt already has a different result")
                return accepted.model_copy(deep=True)

            if attempt.status != AttemptStatus.RUNNING:
                raise AttemptConflict("Attempt is not running")
            if candidate_receipt.accepted_at >= attempt.expires_at:
                raise AttemptExpired("Attempt deadline has passed")

            candidate_attempt = attempt.with_updates(
                status=AttemptStatus(candidate_receipt.status.value),
                finished_at=candidate_receipt.accepted_at,
                result_digest=candidate_receipt.result_digest,
            )
            snapshot = candidate_receipt.model_copy(deep=True)
            self._publish_attempt(candidate_attempt, commit, persist)
            self._receipts[attempt.attempt_id] = candidate_receipt
            return snapshot

    def close_attempt(
        self,
        attempt_id: UUID,
        target_status: AttemptStatus,
        now: datetime,
        *,
        commit: Callable[[], object] | None = None,
        persist: Callable[[ExecutionAttempt], object] | None = None,
    ) -> ExecutionAttempt:
        _require_aware(now)
        with self._lock:
            attempt = self._get_attempt(attempt_id)
            if target_status not in (AttemptStatus.CANCELLED, AttemptStatus.EXPIRED):
                raise AttemptConflict("An attempt can only be closed by cancellation or expiration")
            if attempt.status not in _ACTIVE_STATUSES:
                raise AttemptConflict("Attempt is already terminal")
            if target_status == AttemptStatus.EXPIRED and now < attempt.expires_at:
                raise AttemptConflict("Attempt deadline has not passed")
            candidate = attempt.with_updates(status=target_status, finished_at=now)
            return self._publish_attempt(candidate, commit, persist)

    def list_expired(self, now: datetime) -> list[ExecutionAttempt]:
        """Return active attempts due for explicit expiration."""
        _require_aware(now)
        with self._lock:
            active_attempts = (
                self._attempts[attempt_id]
                for attempt_id in self._active_attempt_ids
            )
            return [
                attempt.model_copy(deep=True)
                for attempt in active_attempts
                if now >= attempt.expires_at
            ]

    def _get_attempt(self, attempt_id: UUID) -> ExecutionAttempt:
        attempt = self._attempts.get(attempt_id)
        if attempt is None:
            raise AttemptNotFound("Unknown execution attempt")
        return attempt

    def _publish_attempt(
        self,
        attempt: ExecutionAttempt,
        commit: Callable[[], object] | None,
        persist: Callable[[ExecutionAttempt], object] | None = None,
    ) -> ExecutionAttempt:
        if commit is not None and persist is not None:
            raise ValueError("Attempt commit and persist callbacks are exclusive")
        if self._repository is not None and persist is None:
            raise ValueError("Repository-backed AttemptRegistry requires a persistence callback")
        self._require_consistent_publication()
        snapshot = attempt.model_copy(deep=True)
        if persist is not None:
            persist(attempt)
        elif commit is not None:
            commit()
        self._attempts[attempt.attempt_id] = attempt
        if attempt.status in _ACTIVE_STATUSES:
            self._active_attempt_ids[attempt.attempt_id] = None
        else:
            self._active_attempt_ids.pop(attempt.attempt_id, None)

        if attempt.status is AttemptStatus.OFFERED:
            self._offered_by_worker.setdefault(attempt.worker_id, {})[attempt.attempt_id] = None
        elif (offer_ids := self._offered_by_worker.get(attempt.worker_id)) is not None:
            offer_ids.pop(attempt.attempt_id, None)
            if not offer_ids:
                del self._offered_by_worker[attempt.worker_id]
        return snapshot


def _require_aware(value: datetime) -> None:
    if value.utcoffset() is None:
        raise ValueError("Attempt operation timestamp must be timezone-aware")
