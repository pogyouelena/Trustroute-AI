"""Single-task orchestration for the standalone HTTP Worker."""

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import Event, Lock
from uuid import UUID

from backend.models.execution import ExecutionRequest, ExecutionResponse, ResultReceipt
from backend.security.execution_body import canonical_execution_body
from worker.errors import (
    IdentityMismatch,
    ReceiptValidationError,
    StartNotSent,
    WorkerAttemptExpired,
    WorkerAttemptNotFound,
    WorkerAuthenticationError,
    WorkerAuthorizationDenied,
    WorkerConflictError,
    WorkerConnectError,
    WorkerProtocolError,
    WorkerRateLimited,
    WorkerRequestRejected,
    WorkerServiceUnavailable,
    WorkerTransportError,
)
from worker.execution_client import MAX_RESULT_RETRY_ATTEMPTS, PollOffer, WorkerExecutionClient
from worker.executor import ExecutionOutcome, Executor, InvalidTaskInput, UnsupportedTaskType


_logger = logging.getLogger(__name__)
_RETRYABLE = (WorkerTransportError, WorkerServiceUnavailable, WorkerRateLimited)
_AUTH_FAILURE = (WorkerAuthenticationError, IdentityMismatch)
_START_DENIALS = {
    WorkerAuthorizationDenied: "start_authorization_denied",
    WorkerAttemptNotFound: "start_attempt_not_found",
    WorkerAttemptExpired: "start_attempt_expired",
    WorkerConflictError: "start_conflict",
    WorkerRequestRejected: "start_request_rejected",
}


class WorkerExecutionState(StrEnum):
    IDLE = "idle"
    POLLING = "polling"
    STARTING = "starting"
    EXECUTING = "executing"
    SUBMITTING_RESULT = "submitting_result"
    RESULT_PENDING = "result_pending"
    BACKOFF = "backoff"
    STOPPED = "stopped"


@dataclass(frozen=True)
class WorkerExecutionConfig:
    poll_interval: float = 1.0
    backoff_initial: float = 0.5
    backoff_max: float = 8.0
    result_max_attempts: int = 3
    pending_recovery_cycles: int = 2
    max_tracked_attempts: int = 4096

    def __post_init__(self) -> None:
        for interval in (self.poll_interval, self.backoff_initial, self.backoff_max):
            if type(interval) not in (int, float) or not 0 < interval <= 60 or not math.isfinite(interval):
                raise ValueError("Worker execution intervals must be positive and at most 60 seconds")
        if self.backoff_initial > self.backoff_max:
            raise ValueError("Worker execution backoff limits are inconsistent")
        if type(self.result_max_attempts) is not int or not 1 <= self.result_max_attempts <= MAX_RESULT_RETRY_ATTEMPTS:
            raise ValueError("Invalid Worker result retry limit")
        if type(self.pending_recovery_cycles) is not int or not 0 <= self.pending_recovery_cycles <= 5:
            raise ValueError("Invalid Worker pending result recovery limit")
        if type(self.max_tracked_attempts) is not int or not 1 <= self.max_tracked_attempts <= 65536:
            raise ValueError("Invalid Worker attempt tracking limit")


class WorkerExecutionLoop:
    """Orchestrate grants with one active computation or unconfirmed result.

    The client validates the full grant and verifies receipt binding. Local
    state tracks orchestration only. The Controller owns execution lifecycle.
    """

    def __init__(
        self,
        client: WorkerExecutionClient,
        executor: Executor,
        *,
        config: WorkerExecutionConfig = WorkerExecutionConfig(),
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], object] | None = None,
        ready: Callable[[], bool] = lambda: True,
        stop_signal: Event | None = None,
    ):
        self._client = client
        self._executor = executor
        self._config = config
        self._clock = clock
        self._ready = ready
        self._stop = stop_signal if stop_signal is not None else Event()
        self._wait = self._stop.wait if wait is None else wait
        self._state_lock = Lock()
        self._iteration_lock = Lock()
        self._run_lock = Lock()
        self._state = WorkerExecutionState.IDLE
        self._stop_reason: str | None = None
        self._authorization_lost = False
        self._last_receipt: ResultReceipt | None = None
        self._pending: ExecutionResponse | None = None
        self._pending_cycles = 0
        self._tracked: set[tuple[UUID, UUID]] = set()
        self._idle_logged = False
        self._next_delay = config.poll_interval
        self._backoff_scope: str | None = None
        self._backoff_delay = config.backoff_initial

    @property
    def state(self) -> WorkerExecutionState:
        with self._state_lock:
            return self._state

    @property
    def stop_reason(self) -> str | None:
        with self._state_lock:
            return self._stop_reason

    @property
    def last_receipt(self) -> ResultReceipt | None:
        with self._state_lock:
            return self._last_receipt

    @property
    def pending_result(self) -> ExecutionResponse | None:
        with self._state_lock:
            pending = self._pending
        return pending.model_copy(deep=True) if pending is not None else None

    def request_stop(self, *, authorization_lost: bool = False) -> None:
        """Interrupt waits and prevent new Poll or Start operations."""
        with self._state_lock:
            already_stopped = self._stop.is_set()
            if authorization_lost:
                self._authorization_lost = True
                if self._stop_reason is None:
                    self._stop_reason = "heartbeat_authorization_lost"
            self._stop.set()
        if not already_stopped:
            _logger.info("worker_execution_stop_requested")

    def run(self) -> None:
        """Run sequentially until stopped or reaching a terminal local outcome."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Worker execution loop is already running")
        _logger.info("worker_execution_loop_started")
        try:
            while True:
                with self._iteration_lock:
                    state = self._run_iteration()
                if state is WorkerExecutionState.STOPPED:
                    break
                if not self._stop.is_set():
                    self._wait(self._next_delay)
        finally:
            self.request_stop()
            with self._iteration_lock:
                self._finish_stop()
            self._run_lock.release()

    def run_once(self) -> WorkerExecutionState:
        """Perform one Poll/grant or recovery cycle without an inter-cycle wait."""
        if not self._iteration_lock.acquire(blocking=False):
            return self.state
        try:
            return self._run_iteration()
        finally:
            self._iteration_lock.release()

    def _run_iteration(self) -> WorkerExecutionState:
        if not self._stop.is_set():
            if self._pending is not None:
                if self._begin(WorkerExecutionState.SUBMITTING_RESULT):
                    self._pending_cycles += 1
                    self._submit(self._pending, max_attempts=1)
            elif self._ready():
                self._poll()
            else:
                self._backoff("heartbeat_not_ready", scope="heartbeat")
        if self._stop.is_set():
            self._finish_stop()
        return self.state

    def _poll(self) -> None:
        if not self._begin(WorkerExecutionState.POLLING):
            return
        try:
            offer = self._client.poll()
        except _RETRYABLE:
            self._backoff("poll_unavailable", scope="poll")
            return
        except _AUTH_FAILURE:
            self._halt("poll_authentication_failed")
            return
        except Exception:
            self._halt("poll_protocol_error")
            return
        if offer is None:
            if not self._idle_logged:
                _logger.info("worker_execution_poll_idle")
                self._idle_logged = True
            self._idle()
            return
        if not isinstance(offer, PollOffer):
            self._halt("poll_protocol_error")
            return
        self._idle_logged = False
        self._start(offer)

    def _start(self, offer: PollOffer) -> None:
        key = (offer.controller_epoch, offer.attempt_id)
        if key in self._tracked:
            self._idle()
            return
        self._event("offer_received", offer)
        if not self._ready() or not self._begin(WorkerExecutionState.STARTING):
            self._idle()
            return
        # Never evict a grant or unknown Start within this process. An evicted
        # identity could be delivered again through a stale offer.
        if len(self._tracked) >= self._config.max_tracked_attempts:
            self._halt("attempt_tracking_limit")
            return
        self._tracked.add(key)
        try:
            grant = self._client.start(offer, before_send=self._start_allowed)
        except StartNotSent:
            self._tracked.remove(key)
            self._idle()
            return
        except (WorkerConnectError, WorkerServiceUnavailable, WorkerRateLimited):
            # The client only reports these when Start is known not to have
            # committed. Post-send 5xx and malformed grants are unknown.
            self._tracked.remove(key)
            self._backoff("start_unavailable", scope="start")
            return
        except WorkerTransportError:
            self._event("start_outcome_unknown", offer)
            self._backoff("start_outcome_unknown", scope="start")
            return
        except _AUTH_FAILURE:
            self._halt("start_authentication_failed")
            return
        except Exception as error:
            reason = _START_DENIALS.get(type(error))
            if reason is None:
                self._halt("start_protocol_error")
                return
            self._tracked.remove(key)
            self._event("start_denied", offer, reason=reason)
            self._idle()
            return

        if not isinstance(grant, ExecutionRequest):
            self._halt("start_protocol_error")
            return
        self._execute(grant)

    def _start_allowed(self) -> bool:
        # The client calls this after receiving the Start challenge and
        # immediately before handing the signed POST to its transport.
        if not self._ready():
            return False
        with self._state_lock:
            return not self._stop.is_set()

    def _execute(self, grant: ExecutionRequest) -> None:
        with self._state_lock:
            if self._authorization_lost:
                return
            self._state = WorkerExecutionState.EXECUTING
        offer = grant.offer
        binding = {
            "task_id": offer.task_id,
            "attempt_id": offer.attempt_id,
            "controller_epoch": offer.controller_epoch,
        }
        self._event("execution_started", offer)
        started = self._clock()
        failure: str | None = None
        try:
            outcome = self._executor.execute(grant)
        except UnsupportedTaskType:
            failure = "unsupported_task_type"
        except InvalidTaskInput:
            failure = "invalid_task_input"
        except Exception:
            failure = "execution_failed"
        latency_ms = max(0.0, (self._clock() - started) * 1000)
        if failure is None:
            try:
                if type(outcome) is not ExecutionOutcome or type(outcome.success) is not bool:
                    raise ValueError("Invalid executor outcome")
                if outcome.success:
                    # Freeze native JSON before model validation can coerce it.
                    output = json.loads(canonical_execution_body({"output": outcome.output}))["output"]
                    result = self._client.prepare_result(ExecutionResponse(
                        **binding, success=True, output=output, latency_ms=latency_ms,
                    ))
                else:
                    failure = "execution_failed"
            except (ValueError, WorkerProtocolError):
                failure = "invalid_execution_output"

        if failure is not None:
            result = self._client.prepare_result(ExecutionResponse(
                **binding, success=False, error_code=failure, latency_ms=latency_ms,
            ))
            self._event("execution_failed", result, reason=failure)
        else:
            self._event("execution_completed", result)

        with self._state_lock:
            self._pending = result
        self._pending_cycles = 0
        self._submit(result, max_attempts=self._config.result_max_attempts)

    def _submit(self, result: ExecutionResponse, *, max_attempts: int) -> None:
        self._set_state(WorkerExecutionState.SUBMITTING_RESULT)
        self._event("result_submission_attempted", result)
        try:
            # The client validates the receipt binding and retries independent
            # snapshots of the same semantic result with a fresh nonce each time.
            receipt = self._client.submit_result_with_retry(result.model_copy(deep=True), max_attempts=max_attempts)
            if not isinstance(receipt, ResultReceipt):
                raise ReceiptValidationError()
        except _RETRYABLE:
            self._event("pending_result_retained", result, reason="result_unconfirmed")
            if self._pending_cycles >= self._config.pending_recovery_cycles:
                self._halt("result_recovery_exhausted")
            else:
                self._backoff("result_unconfirmed", scope="result", state=WorkerExecutionState.RESULT_PENDING)
            return
        except Exception as error:
            reason = _result_failure_reason(error)
            self._event("pending_result_retained", result, reason=reason)
            self._halt(reason)
            return

        with self._state_lock:
            self._last_receipt = receipt
            self._pending = None
        self._event("receipt_acknowledged", receipt)
        self._idle()

    def _begin(self, state: WorkerExecutionState) -> bool:
        with self._state_lock:
            if self._stop.is_set():
                return False
            self._state = state
            return True

    def _idle(self) -> None:
        self._backoff_scope = None
        self._backoff_delay = self._config.backoff_initial
        self._next_delay = self._config.poll_interval
        self._set_state(WorkerExecutionState.IDLE)

    def _backoff(self, reason: str, *, scope: str, state: WorkerExecutionState = WorkerExecutionState.BACKOFF) -> None:
        if self._backoff_scope != scope:
            self._backoff_delay = self._config.backoff_initial
        self._backoff_scope = scope
        self._next_delay = self._backoff_delay
        self._backoff_delay = min(self._config.backoff_max, self._backoff_delay * 2)
        self._set_state(state)
        _logger.info("worker_execution_backoff_entered", extra={"reason_code": reason, "delay": self._next_delay})

    def _halt(self, reason: str) -> None:
        with self._state_lock:
            self._stop_reason = reason
            self._stop.set()

    def _finish_stop(self) -> None:
        with self._state_lock:
            if self._state is WorkerExecutionState.STOPPED:
                return
            if self._stop_reason is None:
                self._stop_reason = "pending_result_unconfirmed" if self._pending is not None else "stop_requested"
            self._state = WorkerExecutionState.STOPPED
            reason = self._stop_reason
        _logger.info("worker_execution_loop_stopped", extra={"reason_code": reason})

    def _set_state(self, state: WorkerExecutionState) -> None:
        with self._state_lock:
            self._state = state

    @staticmethod
    def _event(event: str, assignment, *, reason: str | None = None) -> None:
        _logger.info(
            "worker_execution_%s", event,
            extra={
                "attempt_id": str(assignment.attempt_id),
                "controller_epoch": str(assignment.controller_epoch),
                "reason_code": reason,
            },
        )


def _result_failure_reason(error: Exception) -> str:
    if isinstance(error, ReceiptValidationError):
        return "result_receipt_invalid"
    if isinstance(error, WorkerConflictError):
        return "result_conflict"
    if isinstance(error, WorkerAttemptNotFound):
        return "result_attempt_not_found"
    if isinstance(error, WorkerAttemptExpired):
        return "result_attempt_expired"
    if isinstance(error, _AUTH_FAILURE):
        return "result_authentication_failed"
    if isinstance(error, WorkerRequestRejected):
        return "result_request_rejected"
    return "result_protocol_error"
