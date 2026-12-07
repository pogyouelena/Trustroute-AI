"""Explicitly configured computation handlers for authorized Worker grants."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from backend.models.execution import ExecutionRequest
from backend.models.task import TaskType


@dataclass(frozen=True)
class ExecutionOutcome:
    """Computation outcome without assignment identifiers or diagnostics."""

    success: bool
    output: object = field(default=None, repr=False)


class ExecutionError(RuntimeError):
    """An expected failure of a configured computation handler."""


class UnsupportedTaskType(ExecutionError):
    """This Worker has no handler registered for the authorized task type."""


class Executor(Protocol):
    def execute(self, grant: ExecutionRequest) -> ExecutionOutcome: ...


class HandlerExecutor:
    """Dispatch using a local allowlist keyed by the authorized task type."""

    def __init__(self, handlers: Mapping[TaskType, Callable[[ExecutionRequest], ExecutionOutcome]]):
        if any(type(task_type) is not TaskType or not callable(handler) for task_type, handler in handlers.items()):
            raise ValueError("Invalid executor handler configuration")
        self._handlers = dict(handlers)

    def execute(self, grant: ExecutionRequest) -> ExecutionOutcome:
        handler = self._handlers.get(grant.request.task_type)
        if handler is None:
            raise UnsupportedTaskType("No handler for the authorized task type")
        return handler(grant)
