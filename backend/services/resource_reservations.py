"""In-memory Controller-side resource reservations (Stage 4.5).

A reservation is created atomically with an execution attempt and released on
terminal attempt transitions. It never replaces task or attempt state; it only
bounds concurrent GPU-memory commitments per Worker.
"""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from threading import RLock
from uuid import UUID


class ResourceReservationError(ValueError):
    """A reservation operation was invalid or conflicted."""


@dataclass(frozen=True)
class ResourceReservation:
    """One Worker resource commitment tied to an execution attempt."""

    attempt_id: UUID
    task_id: str
    worker_id: str
    gpu_memory_gb: float
    created_at: datetime


class ResourceReservationRegistry:
    """Thread-safe in-memory reservation storage.

    Reservation insertion/removal is also performed while the dispatcher holds
    the AttemptRegistry coordination lock, so scheduling decisions and
    reservations are committed atomically with attempt creation.
    """

    def __init__(self):
        self._lock = RLock()
        self._by_attempt: dict[UUID, ResourceReservation] = {}

    def reserve(
        self,
        *,
        attempt_id: UUID,
        task_id: str,
        worker_id: str,
        gpu_memory_gb: float,
        created_at: datetime,
    ) -> ResourceReservation:

        if not isinstance(attempt_id, UUID):
            raise ResourceReservationError("Invalid reservation attempt ID")
        if not isinstance(task_id, str) or not task_id:
            raise ResourceReservationError("Invalid reservation task ID")
        if not isinstance(worker_id, str) or not worker_id:
            raise ResourceReservationError("Invalid reservation worker ID")
        if (
            not isinstance(gpu_memory_gb, (int, float))
            or isinstance(gpu_memory_gb, bool)
            or not isfinite(gpu_memory_gb)
            or gpu_memory_gb < 0
        ):
            raise ResourceReservationError("Invalid reservation memory quantity")
        if not isinstance(created_at, datetime) or created_at.utcoffset() is None:
            raise ResourceReservationError("Invalid reservation timestamp")

        reservation = ResourceReservation(
            attempt_id=attempt_id,
            task_id=task_id,
            worker_id=worker_id,
            gpu_memory_gb=float(gpu_memory_gb),
            created_at=created_at,
        )

        with self._lock:
            if attempt_id in self._by_attempt:
                raise ResourceReservationError(
                    "Attempt already has a resource reservation"
                )
            self._by_attempt[attempt_id] = reservation

        return reservation

    def release(self, attempt_id: UUID) -> bool:
        """Release a reservation; idempotent for already-released attempts."""

        with self._lock:
            return self._by_attempt.pop(attempt_id, None) is not None

    def get(self, attempt_id: UUID) -> ResourceReservation | None:
        with self._lock:
            return self._by_attempt.get(attempt_id)

    def reserved_gpu_memory_gb(self, worker_id: str) -> float:
        """Total committed GPU memory for one Worker (finite, non-negative)."""

        with self._lock:
            total = 0.0
            for reservation in self._by_attempt.values():
                if reservation.worker_id == worker_id:
                    total += reservation.gpu_memory_gb

        if not isfinite(total) or total < 0:
            raise ResourceReservationError("Invalid resource reservation total")

        return total

    def list_for_worker(self, worker_id: str) -> list[ResourceReservation]:
        with self._lock:
            return [
                reservation
                for reservation in self._by_attempt.values()
                if reservation.worker_id == worker_id
            ]

    def snapshot(self) -> tuple[ResourceReservation, ...]:
        with self._lock:
            return tuple(self._by_attempt.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_attempt)
