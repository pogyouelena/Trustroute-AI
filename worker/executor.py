"""Explicitly configured computation handlers for authorized Worker grants."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from backend.models.execution import ExecutionRequest
from backend.models.task import TaskType


@dataclass(frozen=True)
class ExecutionOutcome:
    """Computation outcome without assignment identifiers or diagnostics."""

    success: bool
    output: object = field(default=None, repr=False)


class Handler(Protocol):
    """Compute an outcome from an authorized grant without assigning its identity."""

    def __call__(self, grant: ExecutionRequest, /) -> ExecutionOutcome: ...


class ExecutionError(RuntimeError):
    """An expected failure of a configured computation handler."""


class UnsupportedTaskType(ExecutionError):
    """This Worker has no handler registered for the authorized task type."""


class InvalidTaskInput(ExecutionError):
    """An authorized task's input failed the local handler validation."""


class Executor(Protocol):
    def execute(self, grant: ExecutionRequest) -> ExecutionOutcome: ...


class HandlerExecutor:
    """Dispatch using a local allowlist keyed by the authorized task type.

    An executor may be bound to the HandlerRegistry whose startup snapshot
    supplied its handlers. The binding is metadata used by WorkerAgent to
    reject legacy execute()-only injections; it does not change dispatch.
    """

    def __init__(
        self,
        handlers: Mapping[TaskType, Handler],
        *,
        registry: object | None = None,
    ):
        if any(type(task_type) is not TaskType or not callable(handler) for task_type, handler in handlers.items()):
            raise ValueError("Invalid executor handler configuration")
        self._handlers = dict(handlers)
        self._registry = registry

    @classmethod
    def from_registry(
        cls,
        registry,
        task_types: Iterable[TaskType] | None = None,
    ) -> "HandlerExecutor":
        """Build an executor from the Registry's fixed startup ready snapshot."""

        snapshot_handlers = registry.snapshot.handlers

        if task_types is None:
            handlers = dict(snapshot_handlers)
        else:
            handlers = {}
            for task_type in task_types:
                handler = snapshot_handlers.get(task_type)
                if handler is not None:
                    handlers[task_type] = handler

        return cls(handlers, registry=registry)

    @property
    def handlers(self) -> Mapping[TaskType, Handler]:
        """Read-only view of the exact handlers this executor can dispatch."""

        return MappingProxyType(self._handlers)

    @property
    def task_types(self) -> frozenset[TaskType]:
        return frozenset(self._handlers)

    @property
    def registry(self) -> object | None:
        """The HandlerRegistry this executor was built from, when known."""

        return self._registry

    def execute(self, grant: ExecutionRequest) -> ExecutionOutcome:
        handler = self._handlers.get(grant.request.task_type)
        if handler is None:
            raise UnsupportedTaskType("No handler for the authorized task type")
        return handler(grant)
