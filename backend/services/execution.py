"""In-process scheduling, start authorization, and result acceptance."""

import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from uuid import UUID

from backend.models.execution import (
    AttemptStatus,
    ExecutionAttempt,
    ExecutionOffer,
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt,
)
from backend.models.node import ComputeNode
from backend.models.result import TaskResult
from backend.models.task import TaskStatus
from backend.models.task_record import TaskRecord
from backend.nodes.registry import NodeNotFound, NodeRegistry
from backend.scheduler.engine import SchedulerEngine
from backend.scheduler.router import SchedulerRouter
from backend.scheduler.runtime_filter import evaluate_runtime_eligibility
from backend.scheduler.scorer import SchedulerScorer
from backend.scheduler.trust_filter import evaluate_trust_eligibility
from backend.services.attempt_registry import (
    AttemptExpired,
    AttemptRegistry,
    ExecutionAttemptError,
    ResultConflict,
)
from backend.tasks.registry import TaskNotFound, TaskVersionConflict
from backend.tasks.service import TaskService


_ACTIVE_ATTEMPTS = frozenset({AttemptStatus.OFFERED, AttemptStatus.RUNNING})
_WORKER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}")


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
    selected node's trust lock through both publications. Scoring and execution
    run outside the coordination lock.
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
    ):
        if attempt_ttl <= timedelta(0):
            raise ValueError("attempt_ttl must be positive")
        self._tasks = task_service
        self._nodes = node_registry
        self._scheduler = scheduler_engine
        self._scorer = scheduler_scorer
        self._router = scheduler_router
        self._attempts = attempt_registry
        self._clock = clock
        self._attempt_ttl = attempt_ttl

    def schedule_next(self) -> TaskRecord | None:
        """Claim one task and publish a scheduled attempt or a rejection."""
        task = self._tasks.claim_next_task()
        if task is None:
            return None

        try:
            nodes = self._nodes.list_nodes()
            eligible = self._scheduler.evaluate(nodes, task.request, now=self._now())
            scores = self._scorer.score_all(eligible.candidates, task.request)
            route = self._router.route(task.request, scores)
            with self._attempts.coordination():
                if route.selected is None:
                    return self._tasks.transition_task(
                        task.task_id, task.task_version, TaskStatus.REJECTED,
                        error_code=route.reason_code,
                    )

                now = self._now()
                attempt = ExecutionAttempt(
                    task_id=task.task_id,
                    worker_id=route.selected.node_id,
                    selected_trust_version=route.selected.trust_version,
                    controller_epoch=self._attempts.controller_epoch,
                    created_at=now,
                    expires_at=now + self._attempt_ttl,
                )

                def schedule() -> None:
                    nonlocal task
                    task = self._transition_execution_task(
                        task.task_id, task.task_version, TaskStatus.SCHEDULED,
                        selected_node_id=attempt.worker_id,
                        selected_trust_version=attempt.selected_trust_version,
                    )

                self._attempts.create_attempt(attempt, commit=schedule)
                return task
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

    def get_execution_snapshot(self, task_id: str) -> ExecutionSnapshot:
        """Read one task and its latest execution records under the writer guard."""
        with self._attempts.coordination():
            task = self._tasks.get_task(task_id)
            attempt = self._attempts.get_for_task(task_id)
            receipt = (
                self._attempts.get_receipt(attempt.attempt_id) if attempt is not None else None
            )
            return ExecutionSnapshot(task, attempt, receipt)

    def get_offer(self, task_id: str) -> ExecutionOffer | None:
        """Return the binding for a scheduled, unexpired attempt without task input."""
        with self._attempts.coordination():
            attempt = self._attempts.get_for_task(task_id)
            if (
                attempt is None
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
                trust = evaluate_trust_eligibility(node, task.request, now=now)
                if not trust.eligible or trust.trust_version != attempt.selected_trust_version:
                    continue
                if evaluate_runtime_eligibility(node, task.request).eligible:
                    return ExecutionOffer.from_attempt(attempt)
        return None

    def _scheduled_task_for_attempt(self, attempt: ExecutionAttempt) -> TaskRecord | None:
        task = self._tasks.get_task(attempt.task_id)
        if task.status is TaskStatus.SCHEDULED and self._selection_matches(task, attempt):
            return task
        return None

    def start(self, task_id: str, attempt_id: UUID, worker_id: str) -> ExecutionRequest:
        """Issue one in-process grant to the selected, currently authorized Worker."""
        with self._attempts.coordination():
            attempt = self._attempts.get_attempt(attempt_id)
            self._check_identity(attempt, task_id, worker_id)
            if attempt.status is AttemptStatus.EXPIRED:
                raise AttemptExpired("Execution attempt expired")
            task = self._tasks.get_task(task_id)
            if task.status is not TaskStatus.SCHEDULED or attempt.status is not AttemptStatus.OFFERED:
                raise ExecutionDenied("attempt_not_offered")
            if not self._selection_matches(task, attempt):
                raise ExecutionDenied("selection_mismatch")

            request = ExecutionRequest(offer=ExecutionOffer.from_attempt(attempt), request=task.request)
            try:
                self._nodes.authorize_execution(
                    worker_id, partial(self._authorize_start, task, attempt),
                )
            except NodeNotFound:
                self._require_unexpired(attempt, task, self._now())
                raise ExecutionDenied("node_not_found") from None
        return request

    def _authorize_start(self, task: TaskRecord, attempt: ExecutionAttempt, node: ComputeNode) -> None:
        runtime = evaluate_runtime_eligibility(node, task.request)
        now = self._now()
        self._require_unexpired(attempt, task, now)
        trust = evaluate_trust_eligibility(node, task.request, now=now)
        if not trust.eligible:
            raise ExecutionDenied(trust.reason_code)
        if trust.trust_version != attempt.selected_trust_version:
            raise ExecutionDenied("trust_version_changed")
        if not runtime.eligible:
            raise ExecutionDenied(runtime.reason_code)

        self._attempts.start_attempt(
            attempt.attempt_id, now,
            commit=partial(
                self._transition_execution_task, task.task_id, task.task_version, TaskStatus.RUNNING,
            ),
        )

    def submit_result(self, worker_id: str, response: ExecutionResponse) -> ResultReceipt:
        """Accept a validated result from an already identified internal caller."""
        # Freeze an independent copy of the mutable result data before hashing it.
        response = ExecutionResponse.model_validate(deepcopy(dict(response)))
        digest = response.result_digest()
        with self._attempts.coordination():
            attempt = self._attempts.get_attempt(response.attempt_id)
            self._check_identity(attempt, response.task_id, worker_id)
            if response.controller_epoch != attempt.controller_epoch:
                raise ExecutionDenied("controller_epoch_mismatch")

            accepted = self._attempts.get_receipt(attempt.attempt_id)
            if accepted is not None:
                if accepted.result_digest != digest:
                    raise ResultConflict("The attempt already has a different result")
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
            return self._attempts.finalize_result(
                receipt,
                commit=partial(
                    self._transition_execution_task, task.task_id, task.task_version, target,
                    result=result, error_code=result.error_code,
                ),
            )

    def cancel(self, task_id: str, expected_version: int) -> TaskRecord:
        """Cancel through TaskService and close any corresponding active attempt."""
        with self._attempts.coordination():
            attempt = self._attempts.get_for_task(task_id)
            if attempt is None:
                return self._tasks.cancel_task(task_id, expected_version)
            if attempt.status not in _ACTIVE_ATTEMPTS:
                return self._transition_execution_task(task_id, expected_version, TaskStatus.CANCELLED)

            cancelled: TaskRecord

            def cancel_task() -> None:
                nonlocal cancelled
                cancelled = self._transition_execution_task(task_id, expected_version, TaskStatus.CANCELLED)

            self._attempts.close_attempt(
                attempt.attempt_id, AttemptStatus.CANCELLED, self._now(), commit=cancel_task,
            )
            return cancelled

    def expire_attempts(self) -> list[ExecutionAttempt]:
        """Close due attempts and fail corresponding active tasks without redispatch."""
        with self._attempts.coordination():
            now = self._now()
            return [
                self._expire(attempt, self._tasks.get_task(attempt.task_id), now)
                for attempt in self._attempts.list_expired(now)
            ]

    def _require_unexpired(self, attempt: ExecutionAttempt, task: TaskRecord, now: datetime) -> None:
        if attempt.status is AttemptStatus.EXPIRED:
            raise AttemptExpired("Execution attempt expired")
        if attempt.status in _ACTIVE_ATTEMPTS and now >= attempt.expires_at:
            self._expire(attempt, task, now)
            raise AttemptExpired("Execution attempt expired")

    def _expire(self, attempt: ExecutionAttempt, task: TaskRecord, now: datetime) -> ExecutionAttempt:
        def fail_task() -> None:
            if (
                task.status in {TaskStatus.SCHEDULED, TaskStatus.RUNNING}
                and self._selection_matches(task, attempt)
            ):
                self._transition_execution_task(
                    task.task_id, task.task_version, TaskStatus.FAILED,
                    error_code="execution_timeout",
                )

        return self._attempts.close_attempt(
            attempt.attempt_id, AttemptStatus.EXPIRED, now, commit=fail_task,
        )

    def _transition_execution_task(
        self, task_id: str, expected_version: int, target_status: TaskStatus, **changes: object,
    ) -> TaskRecord:
        return self._tasks._transition_execution_task(
            task_id, expected_version, target_status, owner=self._attempts, **changes,
        )

    @staticmethod
    def _check_identity(attempt: ExecutionAttempt, task_id: str, worker_id: str) -> None:
        if task_id != attempt.task_id:
            raise ExecutionDenied("task_mismatch")
        if worker_id != attempt.worker_id:
            raise ExecutionDenied("worker_mismatch")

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
