"""Drive Controller execution within one application lifespan."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from threading import Event

import anyio

from backend.services.execution import (
    ExecutionDispatcher,
    execution_operation_admitted,
)


_logger = logging.getLogger(__name__)


class ExecutionRunner:
    """Run sequential dispatcher ticks on behalf of one event loop."""

    def __init__(
        self,
        dispatcher: ExecutionDispatcher,
        *,
        tick_interval: float = 1.0,
        max_tasks_per_tick: int = 16,
    ):
        if not isfinite(tick_interval) or tick_interval <= 0:
            raise ValueError("Execution tick interval must be finite and positive")
        if type(max_tasks_per_tick) is not int or max_tasks_per_tick < 1:
            raise ValueError("Maximum tasks per tick must be a positive integer")

        self._dispatcher = dispatcher
        self._tick_interval = tick_interval
        self._max_tasks_per_tick = max_tasks_per_tick
        self._backoff_limit = max(30.0, tick_interval)
        self._stop_requested = Event()
        self._wake = anyio.Event()
        self._driving = False

    def request_stop(self) -> None:
        """Stop admitting operations and wake the timer from the owning loop."""
        self._stop_requested.set()
        self._wake.set()

    async def tick(self) -> bool:
        """Process one batch while idle and report whether every call succeeded."""
        with self._drive():
            return await self._tick()

    async def run(self) -> None:
        """Drive ticks until stopped, slowing down after operation failures."""
        with self._drive():
            delay = self._tick_interval
            consecutive_failed_ticks = 0
            while not self._stop_requested.is_set():
                await self._wait_for_next_tick(delay)
                if self._stop_requested.is_set():
                    break
                if await self._tick():
                    delay = self._tick_interval
                    consecutive_failed_ticks = 0
                else:
                    delay = min(delay * 2, self._backoff_limit)
                    consecutive_failed_ticks += 1
                    _logger.warning(
                        "Controller execution runner backing off",
                        extra={
                            "consecutive_failed_ticks": consecutive_failed_ticks,
                            "retry_delay_seconds": delay,
                        },
                    )

    @contextmanager
    def _drive(self) -> Iterator[None]:
        if self._driving:
            raise RuntimeError("Execution runner already has an active driver")
        self._driving = True
        try:
            yield
        finally:
            self._driving = False

    async def _wait_for_next_tick(self, delay: float) -> None:
        with anyio.move_on_after(delay):
            await self._wake.wait()

    async def _tick(self) -> bool:
        if self._stop_requested.is_set():
            return True

        expiration_ok = True
        try:
            await self._dispatch(self._dispatcher.expire_attempts)
        except Exception as error:
            _log_failure("expire_attempts", error)
            expiration_ok = False

        for _ in range(self._max_tasks_per_tick):
            if self._stop_requested.is_set():
                break
            try:
                scheduled = await self._dispatch(self._dispatcher.schedule_next)
            except Exception as error:
                _log_failure("schedule_next", error)
                return False
            if scheduled is None:
                break
        return expiration_ok

    async def _dispatch(self, operation: Callable[[], object]) -> object | None:
        return await anyio.to_thread.run_sync(
            self._dispatch_if_active, operation, abandon_on_cancel=False,
        )

    def _dispatch_if_active(self, operation: Callable[[], object]) -> object | None:
        # Recheck after the offload has obtained a worker thread. The
        # admission marker lets an operation already past this check finish
        # during shutdown without allowing new scheduling.
        if self._stop_requested.is_set():
            return None
        with execution_operation_admitted():
            return operation()


def _log_failure(operation: str, error: Exception) -> None:
    _logger.error(
        "Controller execution operation failed",
        extra={"execution_operation": operation, "error_type": type(error).__name__},
    )
