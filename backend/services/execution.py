"""In-process scheduling, start authorization, and result acceptance."""

import re
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from threading import RLock, local
from uuid import UUID

from backend.database.repository import RepositoryDataError, SQLiteRepository
from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionOffer,
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.execution_wire import ExecutionWireError, encode_execution_grant
from backend.models.node import ComputeNode
from backend.models.result import TaskResult
from backend.models.task import TaskStatus
from backend.models.task_record import TaskRecord
from backend.nodes.registry import NodeNotFound, NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.resource_filter import (
    REASON_RESOURCE_RESERVATION_MISSING,
    evaluate_gpu_capacity,
    gpu_resources_required,
    required_gpu_memory_gb,
)
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.scorer import SchedulerScorer
from backend.security.policy_engine import PolicyContext, PolicyEngine
from backend.services.attempt_registry import (
    AttemptExpired,
    AttemptRegistry,
    ExecutionAttemptError,
    ExecutionPublicationError,
    ResultConflict,
)
from backend.services.recovery_admission import RecoveryAdmission
from backend.services.resource_reservations import (
    ResourceReservationRegistry,
)
from backend.tasks.registry import TaskNotFound, TaskVersionConflict
from backend.tasks.service import TaskService


_ACTIVE_ATTEMPTS = frozenset({AttemptStatus.OFFERED, AttemptStatus.RUNNING})
_WORKER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}")

_CONTROLLER_SHUTDOWN_ADMISSION_PAUSED = "controller_shutdown"
_CONTROLLER_SHUTDOWN_ADMISSION_MESSAGE = (
    "Execution services are shutting down"
)
_EXECUTION_OPERATION_STATE = local()


@contextmanager
def execution_operation_admitted():
    """Mark one already-admitted runner operation for shutdown draining.

    This is only used by ``ExecutionRunner._dispatch_if_active`` after its
    stop check. It lets an in-flight automatic scheduling operation finish
    during shutdown while direct/new scheduling remains paused.
    """
    previous = getattr(_EXECUTION_OPERATION_STATE, "admitted", False)
    _EXECUTION_OPERATION_STATE.admitted = True
    try:
        yield
    finally:
        _EXECUTION_OPERATION_STATE.admitted = previous


def _execution_operation_admitted() -> bool:
    return bool(getattr(_EXECUTION_OPERATION_STATE, "admitted", False))


class ExecutionDenied(ExecutionAttemptError):
    """A task or Worker failed an execution precondition."""

    def __init__(self, reason_code: str):
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class ExecutionSnapshot:
    """Detached task, attempt, and receipt from one coordinated read."""

    task: TaskRecord
    attempt: ExecutionAttempt | None
    receipt: ResultReceipt | None


class ExecutionDispatcher:
    """Coordinate execution operations through a shared AttemptRegistry lock.

    TaskService owns task CAS updates under that guard. Start also holds the
    selected node's trust lock through the short SQLite transaction and both
    publications. Scoring and Worker execution run outside those locks.
    """

    def __init__(
        self,
        task_service: TaskService,
        node_registry: NodeRegistry,
        scheduler_engine: SchedulerEngine,
        scheduler_scorer: SchedulerScorer,
        scheduler_router: SchedulerRouter,
        attempt_registry: AttemptRegistry,
        clock: Callable[[], datetime],
        *,
        attempt_ttl: timedelta = timedelta(minutes=5),
        policy_engine: PolicyEngine | None = None,
        resource_reservations: ResourceReservationRegistry | None = None,
        repository: SQLiteRepository | None = None,
        recovery_admission: RecoveryAdmission | None = None,
    ):
        if attempt_ttl <= timedelta(0):
            raise ValueError("attempt_ttl must be positive")
        if repository is not None and not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")
        if repository is not None and attempt_registry.repository is not None:
            if repository is not attempt_registry.repository:
                raise ValueError(
                    "ExecutionDispatcher and AttemptRegistry repositories differ"
                )
        if recovery_admission is not None and not isinstance(
            recovery_admission, RecoveryAdmission,
        ):
            raise TypeError("recovery_admission must be a RecoveryAdmission")
        self._tasks = task_service
        self._nodes = node_registry
        self._scheduler = scheduler_engine
        self._scorer = scheduler_scorer
        self._router = scheduler_router
        self._attempts = attempt_registry
        self._repository = (
            repository
            if repository is not None
            else attempt_registry.repository
        )
        self._clock = clock
        self._attempt_ttl = attempt_ttl
        self._policy = (
            policy_engine
            if policy_engine is not None
            else PolicyEngine()
        )
        self._reservations = (
            resource_reservations
            if resource_reservations is not None
            else ResourceReservationRegistry()
        )
        self._admission_lock = RLock()
        self._admission_paused = False
        self._admission_reason_code: str | None = None
        self._admission_message: str | None = None
        self._recovery_admission = recovery_admission
        self._queue_wait_lock = RLock()
        self._queue_wait_reason: str | None = None
        self._queue_wait_task_id: str | None = None
        self._status_observer: Callable[[], None] | None = None

    def pause_execution_admission(
        self,
        *,
        reason_code: str = _CONTROLLER_SHUTDOWN_ADMISSION_PAUSED,
        message: str = _CONTROLLER_SHUTDOWN_ADMISSION_MESSAGE,
    ) -> None:
        """Pause new scheduling and grants for shutdown or an integrity fault.

        Recovery waiting is per-Worker and must not use this global gate.
        """
        with self._admission_lock:
            self._admission_paused = True
            self._admission_reason_code = reason_code
            self._admission_message = message

    def execution_admission_status(self) -> dict[str, object]:
        with self._admission_lock:
            return {
                "paused": self._admission_paused,
                "reason_code": self._admission_reason_code,
                "message": self._admission_message,
            }

    @property
    def execution_admission_paused(self) -> bool:
        with self._admission_lock:
            return self._admission_paused

    def schedule_next(self) -> TaskRecord | None:
        """Claim one eligible task and publish a scheduled attempt or rejection.

        In recovered operation the queue head is inspected without being
        consumed. The exact Task and version observed during admission is then
        claimed under the same AttemptRegistry coordination boundary. If no
        Worker currently satisfies recovery admission, the Task stays queued.
        """
        task = self._claim_next_schedulable_task()
        if task is None:
            return None

        try:
            nodes = self._recovery_eligible_nodes(
                self._nodes.list_nodes()
            )
            eligible = self._scheduler.evaluate(
                nodes, task.request, now=self._now(),
            )
            candidates, resource_denials = self._resource_candidates(
                eligible.candidates, task.request,
            )
            scores = self._scorer.score_all(
                candidates,
                task.request,
                reserved_gpu_memory_gb=self._reservations.reserved_gpu_memory_gb,
            )
            route = self._router.route(task.request, scores)
            with self._attempts.coordination():
                if route.selected is None:
                    return self._tasks.transition_task(
                        task.task_id, task.task_version, TaskStatus.REJECTED,
                        error_code=self._rejection_code(
                            candidates, resource_denials, route.reason_code,
                        ),
                    )

                now = self._now()
                selected = self._select_reservable(
                    route.ranked_candidates, task.request,
                )
                if selected is None:
                    return self._tasks.transition_task(
                        task.task_id, task.task_version, TaskStatus.REJECTED,
                        error_code="gpu_memory_reserved",
                    )

                attempt = ExecutionAttempt(
                    task_id=task.task_id,
                    worker_id=selected.node_id,
                    selected_trust_version=selected.trust_version,
                    controller_epoch=self._attempts.controller_epoch,
                    created_at=now,
                    expires_at=now + self._attempt_ttl,
                )

                reserved = False
                try:
                    self._reserve_attempt(attempt, task.request, now)
                    reserved = True

                    if self._repository is None:
                        def schedule() -> None:
                            nonlocal task
                            task = self._transition_execution_task(
                                task.task_id, task.task_version, TaskStatus.SCHEDULED,
                                selected_node_id=attempt.worker_id,
                                selected_trust_version=attempt.selected_trust_version,
                            )

                        self._attempts.create_attempt(attempt, commit=schedule)
                    else:
                        def persist_schedule(commit, candidate: ExecutionAttempt) -> None:
                            nonlocal task
                            expected_version = task.task_version

                            def write(updated_task: TaskRecord) -> None:
                                commit(
                                    self._repository.save_attempt_with_task,
                                    candidate,
                                    updated_task,
                                    expected_task_version=expected_version,
                                )

                            task = self._transition_execution_task(
                                task.task_id,
                                expected_version,
                                TaskStatus.SCHEDULED,
                                selected_node_id=candidate.worker_id,
                                selected_trust_version=(
                                    candidate.selected_trust_version
                                ),
                                persistence=write,
                            )

                        self._persist_attempt(
                            partial(self._attempts.create_attempt, attempt),
                            persist_schedule,
                            previous_status=None,
                        )
                except ExecutionPublicationError:
                    # A durable offer may still own this capacity.
                    raise
                except Exception:
                    if reserved:
                        self._reservations.release(attempt.attempt_id)
                    raise
                return task
        except ExecutionPublicationError:
            raise
        except Exception:
            # If another caller already cancelled the task, its decision wins.
            with self._attempts.coordination():
                current = self._tasks.get_task(task.task_id)
                if current.status is TaskStatus.FILTERING:
                    try:
                        self._tasks.transition_task(
                            current.task_id, current.task_version, TaskStatus.FAILED,
                            error_code="scheduler_failure",
                        )
                    except TaskVersionConflict:
                        if self._tasks.get_task(task.task_id).status is TaskStatus.FILTERING:
                            raise
            raise

    def _claim_next_schedulable_task(self) -> TaskRecord | None:
        with self._attempts.coordination():
            admission = self.execution_admission_status()
            if admission["paused"] and not (
                admission["reason_code"] == _CONTROLLER_SHUTDOWN_ADMISSION_PAUSED
                and _execution_operation_admitted()
            ):
                return None

            recovery = self._recovery_admission
            if recovery is None:
                self._clear_queue_wait()
                return self._tasks.claim_next_task()
            if not recovery.active:
                self._set_queue_wait(
                    "recovery_admission_inactive", None,
                )
                return None

            preview = self._tasks.preview_queued_head()
            if preview is None:
                self._clear_queue_wait()
                return None
            wait_reason = self._recovery_queue_wait_reason(preview)
            if wait_reason is not None:
                self._set_queue_wait(wait_reason, preview.task_id)
                return None

            claimed = self._tasks.claim_queued_task(
                preview.task_id, preview.task_version,
            )
            if claimed is None:
                # The queue head or Task version changed after preview; never
                # consume a different Task to bypass the admission decision.
                self._set_queue_wait("queue_head_changed", preview.task_id)
                return None
            self._clear_queue_wait()
            return claimed

    def _recovery_queue_wait_reason(
        self, task: TaskRecord,
    ) -> str | None:
        recovery = self._recovery_admission
        assert recovery is not None
        nodes = self._nodes.list_nodes()
        admitted_nodes = self._recovery_eligible_nodes(nodes)
        if not admitted_nodes:
            summary = recovery.status_summary(
                node.identity.node_id for node in nodes
            )
            if summary["awaiting_drain_confirmation"]:
                return "recovery_waiting_for_drain_confirmation"
            if summary["awaiting_heartbeat"]:
                return "recovery_waiting_for_worker_heartbeat"
            return "recovery_waiting_for_worker"

        eligible = self._scheduler.evaluate(
            admitted_nodes, task.request, now=self._now(),
        )
        candidates, _resource_denials = self._resource_candidates(
            eligible.candidates, task.request,
        )
        if not candidates:
            return "waiting_for_eligible_worker"
        scores = self._scorer.score_all(
            candidates,
            task.request,
            reserved_gpu_memory_gb=self._reservations.reserved_gpu_memory_gb,
        )
        route = self._router.route(task.request, scores)
        if route.selected is None:
            return "waiting_for_scheduler_capacity"
        return None

    def _recovery_eligible_nodes(
        self, nodes: Sequence[ComputeNode],
    ) -> list[ComputeNode]:
        recovery = self._recovery_admission
        if recovery is None:
            return list(nodes)
        if not recovery.active:
            return []
        return [
            node for node in nodes
            if recovery.is_worker_eligible(node.identity.node_id)
        ]

    def _worker_recovery_eligible(self, worker_id: str) -> bool:
        recovery = self._recovery_admission
        if recovery is None:
            return True
        if not recovery.active:
            return False
        return recovery.is_worker_eligible(worker_id)

    def _set_queue_wait(
        self, reason_code: str, task_id: str | None,
    ) -> None:
        with self._queue_wait_lock:
            self._queue_wait_reason = reason_code
            self._queue_wait_task_id = task_id
        self._notify_status()

    def _clear_queue_wait(self) -> None:
        with self._queue_wait_lock:
            self._queue_wait_reason = None
            self._queue_wait_task_id = None
        self._notify_status()

    def set_status_observer(
        self, observer: Callable[[], None] | None,
    ) -> None:
        self._status_observer = observer

    def _notify_status(self) -> None:
        observer = self._status_observer
        if observer is None:
            return
        try:
            observer()
        except Exception:
            # Diagnostics must never affect scheduling correctness.
            return

    def queue_wait_status(self) -> dict[str, str | None]:
        with self._queue_wait_lock:
            return {
                "reason_code": self._queue_wait_reason,
                "task_id": self._queue_wait_task_id,
            }

    @property
    def recovery_admission(self) -> RecoveryAdmission | None:
        return self._recovery_admission

    def execution_health_status(self) -> dict[str, object]:
        """Return safe diagnostics for health and administrator surfaces."""
        gate = self.execution_admission_status()
        if self._attempts.requires_reconciliation:
            state = "integrity_blocked"
        elif gate["paused"]:
            state = "shutting_down"
        elif self._recovery_admission is not None:
            summary = self._recovery_admission.status_summary(
                node.identity.node_id
                for node in self._nodes.list_nodes(refresh_runtime=False)
            )
            state = (
                "waiting_for_workers"
                if summary["eligible"] == 0
                else "available"
            )
        else:
            state = "available"
        queue_wait = self.queue_wait_status()
        return {
            "state": state,
            "execution_admission_paused": bool(gate["paused"]),
            "execution_admission_reason": gate["reason_code"],
            "recovery_admission_active": (
                self._recovery_admission is not None
                and self._recovery_admission.active
            ),
            "queue_waiting_reason": queue_wait["reason_code"],
            "queue_head_task_id": queue_wait["task_id"],
        }

    def _persist_attempt(self, mutate, persist, *, previous_status: AttemptStatus | None):
        """Run the durable write and publication under the coordination lock."""
        committed_or_uncertain = False

        def commit(operation, candidate: ExecutionAttempt, /, *args, **kwargs):
            nonlocal committed_or_uncertain
            try:
                result = operation(candidate, *args, **kwargs)
            except Exception:
                # A failure at the write boundary may occur after SQLite commits.
                # Attempt status always changes in these transactions.
                try:
                    durable = self._repository.get_attempt(candidate.attempt_id)
                    durable_status = durable.status if durable is not None else None
                    committed_or_uncertain = durable_status is not previous_status
                except Exception:
                    committed_or_uncertain = True
                raise
            committed_or_uncertain = True
            return result

        try:
            return mutate(persist=partial(persist, commit))
        except BaseException as error:
            if committed_or_uncertain:
                self._attempts._mark_publication_failed()
                if isinstance(error, Exception):
                    raise ExecutionPublicationError(
                        "Execution persistence requires reconciliation"
                    ) from None
            raise

    @staticmethod
    def _rejection_code(candidates, resource_denials, route_reason_code: str) -> str:
        if not candidates and resource_denials:
            if "gpu_memory_reserved" in resource_denials:
                return "gpu_memory_reserved"
            return resource_denials[0]
        return route_reason_code

    def _resource_candidates(self, candidates, task):
        """Apply reserved-capacity filtering to policy-approved candidates."""

        eligible = []
        denials = []

        for candidate in candidates:
            try:
                reserved = self._reservations.reserved_gpu_memory_gb(
                    candidate.node_id
                )
            except Exception:
                denials.append("invalid_resource_reservation")
                continue

            resource = evaluate_gpu_capacity(
                candidate.node,
                task,
                reserved_gpu_memory_gb=reserved,
            )

            if resource.eligible:
                eligible.append(candidate)
            else:
                denials.append(resource.reason_code)

        return eligible, denials

    def _select_reservable(self, ranked_candidates, task):
        """Pick the best candidate that still has capacity under the lock."""

        for scored in ranked_candidates:
            if scored.score is None:
                continue
            try:
                reserved = self._reservations.reserved_gpu_memory_gb(
                    scored.node_id
                )
            except Exception:
                continue
            resource = evaluate_gpu_capacity(
                scored.candidate.node,
                task,
                reserved_gpu_memory_gb=reserved,
            )
            if resource.eligible:
                return scored
        return None

    def _reserve_attempt(self, attempt, task, now):
        required = (
            required_gpu_memory_gb(task)
            if gpu_resources_required(task)
            else 0.0
        )
        return self._reservations.reserve(
            attempt_id=attempt.attempt_id,
            task_id=attempt.task_id,
            worker_id=attempt.worker_id,
            gpu_memory_gb=required,
            created_at=now,
        )

    def _attempt_reservation_denial(self, attempt, task, node) -> str | None:
        """Revalidate reservations/capacity at offer and Start time.

        A GPU task attempt without a Controller reservation fails closed.
        Non-GPU internal attempts remain compatible (no capacity is reserved
        for them, and PolicyEngine/Runtime checks still apply).
        """

        reservation = self._reservations.get(attempt.attempt_id)
        if reservation is None:
            if gpu_resources_required(task):
                return REASON_RESOURCE_RESERVATION_MISSING
            return None

        try:
            reserved = self._reservations.reserved_gpu_memory_gb(
                node.identity.node_id
            )
        except Exception:
            return "invalid_resource_reservation"

        others = max(0.0, reserved - reservation.gpu_memory_gb)

        resource = evaluate_gpu_capacity(
            node, task, reserved_gpu_memory_gb=others,
        )

        return None if resource.eligible else resource.reason_code

    def get_execution_snapshot(self, task_id: str) -> ExecutionSnapshot:
        """Read one task and its latest execution records under the writer guard.

        This is an administrator/maintenance read. It may fall back to the
        separate historical index after a restart; Worker offer, Start, Result
        and expiry paths never consult historical records.
        """
        with self._attempts.coordination():
            task = self._tasks.get_task(task_id)
            attempt = self._attempts.get_for_task(task_id)
            receipt = (
                self._attempts.get_receipt(attempt.attempt_id) if attempt is not None else None
            )
            if attempt is None:
                attempt = self._attempts.get_historical_for_task(task_id)
                receipt = (
                    self._attempts.get_historical_receipt(attempt.attempt_id)
                    if attempt is not None else None
                )
            return ExecutionSnapshot(task, attempt, receipt)

    def get_offer(self, task_id: str) -> ExecutionOffer | None:
        """Return the binding for a scheduled, unexpired attempt without task input."""
        if self.execution_admission_paused:
            return None
        with self._attempts.coordination():
            attempt = self._attempts.get_for_task(task_id)
            if (
                attempt is None
                or attempt.controller_epoch != self._attempts.controller_epoch
                or not self._worker_recovery_eligible(attempt.worker_id)
                or attempt.status is not AttemptStatus.OFFERED
                or self._now() >= attempt.expires_at
            ):
                return None
            if self._scheduled_task_for_attempt(attempt) is None:
                return None
            return ExecutionOffer.from_attempt(attempt)

    def get_offer_for_worker(self, authenticated_worker_id: str) -> ExecutionOffer | None:
        """Advertise the first eligible offer in publication order.

        The caller supplies the identity returned by the authentication layer.
        """
        if (
            not isinstance(authenticated_worker_id, str)
            or not _WORKER_ID.fullmatch(authenticated_worker_id)
        ):
            return None
        if self.execution_admission_paused:
            return None
        if not self._worker_recovery_eligible(authenticated_worker_id):
            return None

        with self._attempts.coordination():
            offers = self._attempts.list_offers_for_worker(authenticated_worker_id)
            if not offers:
                return None
            node = self._nodes.get_live_snapshot(authenticated_worker_id)
            if node is None or node.identity.node_id != authenticated_worker_id:
                return None

            for attempt in offers:
                if (
                    attempt.worker_id != authenticated_worker_id
                    or attempt.controller_epoch != self._attempts.controller_epoch
                    or attempt.status is not AttemptStatus.OFFERED
                ):
                    continue
                try:
                    task = self._scheduled_task_for_attempt(attempt)
                except TaskNotFound:
                    continue
                now = self._now()
                if task is None or now >= attempt.expires_at:
                    continue
                context = PolicyContext.from_task_and_node(
                    task.request, node, evaluated_at=now,
                )
                evaluation = self._policy.evaluate(context)
                if not evaluation.allowed:
                    continue
                if node.trust.version != attempt.selected_trust_version:
                    continue
                if self._attempt_reservation_denial(
                    attempt, task.request, node,
                ) is not None:
                    continue
                return ExecutionOffer.from_attempt(attempt)
        return None

    def _scheduled_task_for_attempt(self, attempt: ExecutionAttempt) -> TaskRecord | None:
        task = self._tasks.get_task(attempt.task_id)
        if task.status is TaskStatus.SCHEDULED and self._selection_matches(task, attempt):
            return task
        return None

    def start(self, task_id: str, attempt_id: UUID, worker_id: str) -> ExecutionRequest:
        """Issue one in-process grant to the selected, currently authorized Worker."""
        grant = self._start(task_id, attempt_id, worker_id, controller_epoch=None)
        assert isinstance(grant, ExecutionRequest)
        return grant

    def start_http(
        self, task_id: str, attempt_id: UUID, worker_id: str, *, controller_epoch: UUID,
    ) -> bytes:
        """Issue an epoch-bound grant as already prepared JSON bytes."""
        if not isinstance(controller_epoch, UUID):
            raise ExecutionDenied("controller_epoch_mismatch")
        grant = self._start(task_id, attempt_id, worker_id, controller_epoch=controller_epoch)
        assert isinstance(grant, bytes)
        return grant

    def _start(
        self, task_id: str, attempt_id: UUID, worker_id: str, *, controller_epoch: UUID | None,
    ) -> ExecutionRequest | bytes:
        with self._attempts.coordination():
            attempt = self._attempts.get_attempt(attempt_id)
            self._check_identity(attempt, task_id, worker_id)
            self._require_current_attempt_epoch(attempt)
            wire = controller_epoch is not None
            if wire and (
                controller_epoch != attempt.controller_epoch
                or controller_epoch != self._attempts.controller_epoch
            ):
                raise ExecutionDenied("controller_epoch_mismatch")
            if self.execution_admission_paused:
                raise ExecutionDenied("recovery_admission_paused")
            if not self._worker_recovery_eligible(attempt.worker_id):
                raise ExecutionDenied("recovery_admission_required")
            if attempt.status is AttemptStatus.EXPIRED:
                raise AttemptExpired("Execution attempt expired")
            task = (
                self._tasks._get_published_task(task_id)
                if wire
                else self._tasks.get_task(task_id)
            )
            if (
                task.status is not TaskStatus.SCHEDULED
                or attempt.status is not AttemptStatus.OFFERED
            ):
                raise ExecutionDenied("attempt_not_offered")
            if not self._selection_matches(task, attempt):
                raise ExecutionDenied("selection_mismatch")

            offer = ExecutionOffer.from_attempt(attempt)
            grant: ExecutionRequest | bytes | ExecutionWireError
            if wire:
                # Prepare before taking the trust lock. Check fresh eligibility
                # afterward, including expiry, even if the response cannot be encoded.
                try:
                    grant = encode_execution_grant(offer, task.request)
                except ExecutionWireError as error:
                    grant = error
            else:
                grant = ExecutionRequest(offer=offer, request=task.request)
            try:
                authorize = partial(
                    self._authorize_start, task, attempt,
                    wire=wire, wire_error=grant if isinstance(grant, ExecutionWireError) else None,
                )
                if wire:
                    self._nodes.authorize_execution(worker_id, authorize, refresh_runtime=False)
                else:
                    self._nodes.authorize_execution(worker_id, authorize)
            except NodeNotFound:
                self._require_unexpired(attempt, task, self._now(), publish_only=wire)
                raise ExecutionDenied("node_not_found") from None
            assert not isinstance(grant, ExecutionWireError)
            return grant

    def _authorize_start(
        self, task: TaskRecord, attempt: ExecutionAttempt, node: ComputeNode, *,
        wire: bool, wire_error: ExecutionWireError | None,
    ) -> None:
        now = self._now()
        self._require_unexpired(attempt, task, now, publish_only=wire)

        context = PolicyContext.from_task_and_node(
            task.request, node, evaluated_at=now,
        )
        evaluation = self._policy.evaluate(context)

        if not evaluation.allowed:
            trust_check = evaluation.check("trust")
            data_check = evaluation.check("data")
            if (
                (trust_check is not None and not trust_check.allowed)
                or (data_check is not None and not data_check.allowed)
            ):
                # Trust/data authorization failures retain precedence over a
                # trust-version change, matching the existing lifecycle order.
                raise ExecutionDenied(evaluation.reason_code)
            if evaluation.reason_code == "policy_context_invalid":
                raise ExecutionDenied(evaluation.reason_code)

        # A changed Trust version still invalidates a previously offered grant.
        if node.trust.version != attempt.selected_trust_version:
            raise ExecutionDenied("trust_version_changed")

        if not evaluation.allowed:
            raise ExecutionDenied(evaluation.reason_code)

        reservation_denial = self._attempt_reservation_denial(
            attempt, task.request, node,
        )
        if reservation_denial is not None:
            raise ExecutionDenied(reservation_denial)

        if wire_error is not None:
            raise wire_error

        transition = self._publish_execution_transition if wire else self._transition_execution_task
        if self._repository is None:
            self._attempts.start_attempt(
                attempt.attempt_id, now,
                commit=partial(
                    transition,
                    task.task_id,
                    task.task_version,
                    TaskStatus.RUNNING,
                ),
            )
        else:
            def persist_start(commit, candidate: ExecutionAttempt) -> None:
                expected_version = task.task_version

                def write(updated_task: TaskRecord) -> None:
                    commit(
                        self._repository.start_attempt_with_task,
                        candidate,
                        updated_task,
                        expected_task_version=expected_version,
                        expected_attempt_status=AttemptStatus.OFFERED,
                    )

                transition(
                    task.task_id,
                    expected_version,
                    TaskStatus.RUNNING,
                    persistence=write,
                )

            self._persist_attempt(
                partial(self._attempts.start_attempt, attempt.attempt_id, now),
                persist_start,
                previous_status=attempt.status,
            )

    def submit_result(self, worker_id: str, response: ExecutionResponse) -> ResultReceipt:
        """Accept a validated result from an already identified internal caller."""
        # Freeze an independent copy of the mutable result data before hashing it.
        response = ExecutionResponse.model_validate(deepcopy(dict(response)))
        digest = response.result_digest()
        with self._attempts.coordination():
            attempt = self._attempts.get_attempt(response.attempt_id)
            self._check_identity(attempt, response.task_id, worker_id)
            self._require_current_attempt_epoch(attempt)
            if (
                response.controller_epoch != attempt.controller_epoch
                or response.controller_epoch != self._attempts.controller_epoch
            ):
                raise ExecutionDenied("controller_epoch_mismatch")

            accepted = self._attempts.get_receipt(attempt.attempt_id)
            if accepted is not None:
                if accepted.result_digest != digest:
                    raise ResultConflict("The attempt already has a different result")
                if self._repository is not None:
                    durable = self._repository.get_committed_result(attempt.attempt_id)
                    current_task = self._tasks.get_task(attempt.task_id)
                    if durable != (accepted, attempt, current_task):
                        raise RepositoryDataError("Cached and durable execution results differ")
                if self._reservations.get(attempt.attempt_id) is not None:
                    self._reservations.release(attempt.attempt_id)
                return accepted

            task = self._tasks.get_task(attempt.task_id)
            now = self._now()
            self._require_unexpired(attempt, task, now)
            if task.status is not TaskStatus.RUNNING or attempt.status is not AttemptStatus.RUNNING:
                raise ExecutionDenied("attempt_not_running")
            if not self._selection_matches(task, attempt):
                raise ExecutionDenied("selection_mismatch")

            target = TaskStatus.COMPLETED if response.success else TaskStatus.FAILED
            result = TaskResult(
                task_id=task.task_id,
                node_id=attempt.worker_id,
                status=target,
                success=response.success,
                output=response.output,
                latency_ms=response.latency_ms,
                # Keep Worker diagnostics out of task metadata, which may appear in repr.
                error_code=None if response.success else "worker_execution_failed",
                created_at=now,
            )
            receipt = ResultReceipt(
                attempt_id=attempt.attempt_id,
                task_id=task.task_id,
                worker_id=attempt.worker_id,
                controller_epoch=attempt.controller_epoch,
                status=target,
                task_version=task.task_version + 1,
                result_digest=digest,
                accepted_at=now,
            )
            if self._repository is None:
                finalized = self._attempts.finalize_result(
                    receipt,
                    commit=partial(
                        self._transition_execution_task,
                        task.task_id,
                        task.task_version,
                        target,
                        result=result,
                        error_code=result.error_code,
                    ),
                )
            else:
                def persist_result(commit, candidate: ExecutionAttempt) -> None:
                    expected_version = task.task_version

                    def write(updated_task: TaskRecord) -> None:
                        commit(
                            partial(self._repository.finalize_result_with_task, receipt),
                            candidate,
                            updated_task,
                            expected_task_version=expected_version,
                            expected_attempt_status=AttemptStatus.RUNNING,
                            allow_existing_receipt=False,
                        )

                    self._transition_execution_task(
                        task.task_id,
                        expected_version,
                        target,
                        result=result,
                        error_code=result.error_code,
                        persistence=write,
                    )

                finalized = self._persist_attempt(
                    partial(self._attempts.finalize_result, receipt),
                    persist_result,
                    previous_status=attempt.status,
                )
            self._reservations.release(attempt.attempt_id)
            return finalized

    def cancel(self, task_id: str, expected_version: int) -> TaskRecord:
        """Cancel through TaskService and close any corresponding active attempt."""
        with self._attempts.coordination():
            current = self._tasks.get_task(task_id)
            if type(expected_version) is not int or expected_version < 0:
                raise ValueError("expected_version must be a non-negative integer")
            if current.status is TaskStatus.CANCELLED:
                return current
            attempt = self._attempts.get_for_task(task_id)
            if attempt is None:
                return self._tasks.cancel_task(task_id, expected_version)
            if attempt.status not in _ACTIVE_ATTEMPTS:
                return self._transition_execution_task(
                    task_id, expected_version, TaskStatus.CANCELLED,
                )

            cancelled: TaskRecord

            if self._repository is None:
                def cancel_task() -> None:
                    nonlocal cancelled
                    cancelled = self._transition_execution_task(
                        task_id, expected_version, TaskStatus.CANCELLED,
                    )

                self._attempts.close_attempt(
                    attempt.attempt_id,
                    AttemptStatus.CANCELLED,
                    self._now(),
                    commit=cancel_task,
                )
            else:
                def persist_cancel(commit, candidate: ExecutionAttempt) -> None:
                    nonlocal cancelled
                    expected = expected_version

                    def write(updated_task: TaskRecord) -> None:
                        commit(
                            self._repository.close_attempt_with_task,
                            candidate,
                            updated_task,
                            expected_task_version=expected,
                            expected_attempt_status=attempt.status,
                        )

                    cancelled = self._transition_execution_task(
                        task_id,
                        expected,
                        TaskStatus.CANCELLED,
                        persistence=write,
                    )

                self._persist_attempt(
                    partial(
                        self._attempts.close_attempt, attempt.attempt_id,
                        AttemptStatus.CANCELLED, self._now(),
                    ),
                    persist_cancel,
                    previous_status=attempt.status,
                )
            self._reservations.release(attempt.attempt_id)
            return cancelled

    def expire_attempts(self) -> list[ExecutionAttempt]:
        """Close due attempts and fail corresponding active tasks without redispatch."""
        with self._attempts.coordination():
            now = self._now()
            return [
                self._expire(attempt, self._tasks.get_task(attempt.task_id), now)
                for attempt in self._attempts.list_expired(now)
            ]

    def _require_unexpired(
        self,
        attempt: ExecutionAttempt,
        task: TaskRecord,
        now: datetime,
        *,
        publish_only: bool = False,
    ) -> None:
        if attempt.status is AttemptStatus.EXPIRED:
            raise AttemptExpired("Execution attempt expired")
        if attempt.status in _ACTIVE_ATTEMPTS and now >= attempt.expires_at:
            self._expire(attempt, task, now, publish_only=publish_only)
            raise AttemptExpired("Execution attempt expired")

    def _expire(
        self,
        attempt: ExecutionAttempt,
        task: TaskRecord,
        now: datetime,
        *,
        publish_only: bool = False,
    ) -> ExecutionAttempt:
        transition = (
            self._publish_execution_transition
            if publish_only
            else self._transition_execution_task
        )

        def should_fail_task() -> bool:
            return (
                task.status in {TaskStatus.SCHEDULED, TaskStatus.RUNNING}
                and self._selection_matches(task, attempt)
            )

        if self._repository is None:
            def fail_task() -> None:
                if should_fail_task():
                    transition(
                        task.task_id, task.task_version, TaskStatus.FAILED,
                        error_code="execution_timeout",
                    )

            expired = self._attempts.close_attempt(
                attempt.attempt_id, AttemptStatus.EXPIRED, now, commit=fail_task,
            )
        else:
            def persist_expiry(commit, candidate: ExecutionAttempt) -> None:
                if should_fail_task():
                    expected = task.task_version

                    def write(updated_task: TaskRecord) -> None:
                        commit(
                            self._repository.close_attempt_with_task,
                            candidate,
                            updated_task,
                            expected_task_version=expected,
                            expected_attempt_status=attempt.status,
                        )

                    transition(
                        task.task_id,
                        expected,
                        TaskStatus.FAILED,
                        error_code="execution_timeout",
                        persistence=write,
                    )
                else:
                    commit(
                        self._repository.close_attempt_with_task,
                        candidate,
                        None,
                        expected_attempt_status=attempt.status,
                    )

            expired = self._persist_attempt(
                partial(
                    self._attempts.close_attempt, attempt.attempt_id,
                    AttemptStatus.EXPIRED, now,
                ),
                persist_expiry,
                previous_status=attempt.status,
            )
        self._reservations.release(attempt.attempt_id)
        return expired

    def _transition_execution_task(
        self,
        task_id: str,
        expected_version: int,
        target_status: TaskStatus,
        *,
        persistence: Callable[[TaskRecord], object] | None = None,
        **changes: object,
    ) -> TaskRecord:
        updated = self._tasks._transition_execution_task(
            task_id, expected_version, target_status, owner=self._attempts,
            persistence=persistence, **changes,
        )
        assert updated is not None
        return updated

    def _publish_execution_transition(
        self,
        task_id: str,
        expected_version: int,
        status: TaskStatus,
        *,
        persistence: Callable[[TaskRecord], object] | None = None,
        **changes: object,
    ) -> None:
        self._tasks._transition_execution_task(
            task_id, expected_version, status, owner=self._attempts,
            publish_only=True, persistence=persistence, **changes,
        )

    @staticmethod
    def _check_identity(attempt: ExecutionAttempt, task_id: str, worker_id: str) -> None:
        if task_id != attempt.task_id:
            raise ExecutionDenied("task_mismatch")
        if worker_id != attempt.worker_id:
            raise ExecutionDenied("worker_mismatch")

    def _require_current_attempt_epoch(self, attempt: ExecutionAttempt) -> None:
        """Enforce current-index, attempt and Controller epochs at the boundary."""
        if attempt.controller_epoch != self._attempts.controller_epoch:
            raise ExecutionDenied("controller_epoch_mismatch")

    @staticmethod
    def _selection_matches(task: TaskRecord, attempt: ExecutionAttempt) -> bool:
        return (
            task.selected_node_id == attempt.worker_id
            and task.selected_trust_version == attempt.selected_trust_version
        )

    def _now(self) -> datetime:
        now = self._clock()
        if now.utcoffset() is None:
            raise ValueError("Execution clock must return a timezone-aware datetime")
        return now.astimezone(timezone.utc)
