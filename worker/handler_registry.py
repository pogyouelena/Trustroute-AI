"""Local catalog of computation handlers keyed by task type.

The existing Worker integration uses a separate, fixed startup snapshot.
Entries supplied at construction are initialized and checked independently
for that snapshot, which supplies both the signed capabilities and executor.
Catalog registration and lookup do not invoke callbacks or change the
startup snapshot.

Readiness is conservative. If any declared handler later loses health, the
Worker stops requesting new tasks and stops sending new Start requests, while
already authorized computations and pending results continue through the
existing lifecycle. The Controller is not notified by this local gate.
"""

import math

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from threading import Lock
from types import MappingProxyType

from backend.models.execution import ExecutionRequest
from backend.models.task import TaskType

from worker.executor import (
    Executor,
    ExecutionOutcome,
    Handler,
    HandlerExecutor,
    InvalidTaskInput
)


MAX_HANDLERS = 32

READY = "ready"
INITIALIZATION_FAILED = "initialization_failed"
HEALTH_CHECK_FAILED = "health_check_failed"
INVALID_HEALTH_RESULT = "invalid_health_result"


class HandlerConfigurationError(ValueError):
    """Explicit local handler configuration is invalid or ambiguous."""


class DuplicateHandlerError(HandlerConfigurationError):
    """A handler is already registered for this task type."""

    def __init__(self, task_type: TaskType):
        self.task_type = task_type
        super().__init__(f"Duplicate handler mapping for task type {task_type.value}")


def _require_task_type(task_type: object) -> None:
    if type(task_type) is not TaskType:
        raise HandlerConfigurationError("Handler task type must be a TaskType value")


def _require_number(value, name, *, allow_zero):
    """Validate one finite numeric handler resource requirement."""

    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (not allow_zero and value == 0)
    ):
        raise HandlerConfigurationError(
            f"Handler resource requirement {name} is invalid"
        )


def _normalize_capabilities(values) -> tuple[str, ...]:
    """Normalize capability tags the same way NodeIdentity does."""

    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Iterable)
    ):
        raise HandlerConfigurationError(
            "Handler capabilities must be an iterable of strings"
        )

    normalized = set()

    for value in values:

        if not isinstance(value, str):
            raise HandlerConfigurationError(
                "Handler capabilities must contain only strings"
            )

        tag = value.strip().lower()

        if not tag:
            raise HandlerConfigurationError(
                "Handler capabilities must not be empty"
            )

        normalized.add(tag)

    return tuple(sorted(normalized))


@dataclass(frozen=True)
class HandlerResourceRequirements:
    """Validated resource descriptor for one local handler.

    The descriptor is metadata derived from the explicit handler
    configuration. It is exposed in the read-only ready snapshot and does not
    change Controller scheduling in this stage.
    """

    requires_gpu: bool = False
    min_gpu_memory_gb: float | None = None
    max_latency_ms: float | None = None

    def __post_init__(self) -> None:

        if type(self.requires_gpu) is not bool:
            raise HandlerConfigurationError(
                "Handler resource requires_gpu must be a boolean"
            )

        if self.min_gpu_memory_gb is not None:

            _require_number(
                self.min_gpu_memory_gb,
                "min_gpu_memory_gb",
                allow_zero=True
            )

            if not self.requires_gpu:
                raise HandlerConfigurationError(
                    "Handler GPU memory requirement requires requires_gpu"
                )

        if self.max_latency_ms is not None:
            _require_number(
                self.max_latency_ms,
                "max_latency_ms",
                allow_zero=False
            )


@dataclass(frozen=True)
class HandlerStatus:
    """Readiness result of one explicitly configured handler."""

    task_type: TaskType
    capabilities: tuple[str, ...]
    ready: bool
    reason: str | None = None


@dataclass(frozen=True)
class HandlerSpec:
    """Immutable handler binding keyed by task type with its local metadata."""

    task_type: TaskType
    capabilities: Sequence[str]
    handler: Handler = field(repr=False)
    resource_requirements: HandlerResourceRequirements = (
        HandlerResourceRequirements()
    )
    initialize: Callable[[], None] | None = field(default=None, repr=False)
    health_check: Callable[[], bool] | None = field(default=None, repr=False)
    validate_input: Callable[[ExecutionRequest], None] | None = field(
        default=None, repr=False,
    )

    def __post_init__(self) -> None:

        _require_task_type(self.task_type)

        if not callable(self.handler):
            raise HandlerConfigurationError(
                "Handler must be callable"
            )

        if type(self.resource_requirements) is not HandlerResourceRequirements:
            raise HandlerConfigurationError(
                "Handler resource requirements are invalid"
            )

        object.__setattr__(
            self,
            "capabilities",
            _normalize_capabilities(self.capabilities)
        )

        for name in ("initialize", "health_check", "validate_input"):

            value = getattr(self, name)

            if value is not None and not callable(value):
                raise HandlerConfigurationError(
                    f"Handler {name} must be callable"
                )


@dataclass(frozen=True)
class ReadyHandlerSnapshot:
    """Immutable view of the handlers that passed initialization and health."""

    capabilities: tuple[str, ...]
    handlers: Mapping[TaskType, Handler]
    validators: Mapping[TaskType, Callable[[ExecutionRequest], None]]
    resource_requirements: Mapping[TaskType, HandlerResourceRequirements]
    statuses: tuple[HandlerStatus, ...]
    configured_count: int

    @property
    def task_types(self) -> tuple[TaskType, ...]:
        return tuple(self.handlers)

    @property
    def ready_count(self) -> int:
        return len(self.handlers)


class _ValidatedHandlerExecutor:
    """Executor protocol wrapper: validate authorized input before computing."""

    def __init__(
        self,
        handlers: Mapping[TaskType, Handler],
        validators: Mapping[TaskType, Callable[[ExecutionRequest], None]],
    ):

        self._validators = validators
        self._executor = HandlerExecutor(handlers)

    def execute(self, grant: ExecutionRequest) -> ExecutionOutcome:

        if not isinstance(grant, ExecutionRequest):
            raise TypeError("Handler execution requires an ExecutionRequest")

        validator = self._validators.get(
            grant.request.task_type
        )

        if validator is not None:

            try:
                validator(grant)
            except Exception:
                # Validation failures keep the existing failure-result flow and
                # never invoke the computation handler.
                raise InvalidTaskInput(
                    "Task input failed local handler validation"
                ) from None

        return self._executor.execute(grant)


def _register_spec(registrations: dict[TaskType, HandlerSpec], spec: HandlerSpec) -> None:
    if not isinstance(spec, HandlerSpec):
        raise HandlerConfigurationError("Handler registry entries must be HandlerSpec instances")
    task_type = spec.task_type
    _require_task_type(task_type)
    if task_type in registrations:
        raise DuplicateHandlerError(task_type)
    if len(registrations) >= MAX_HANDLERS:
        raise HandlerConfigurationError(f"Handler registry exceeds the {MAX_HANDLERS}-handler limit")
    registrations[task_type] = spec


def _validate_specs(specs: Iterable[HandlerSpec]) -> dict[TaskType, HandlerSpec]:
    """Validate explicit entries before any handler code runs."""

    if (
        isinstance(specs, (str, bytes, Mapping))
        or not isinstance(specs, Iterable)
    ):
        raise HandlerConfigurationError(
            "Handler registry requires an iterable of HandlerSpec entries"
        )

    validated = tuple(specs)

    if len(validated) > MAX_HANDLERS:
        raise HandlerConfigurationError(
            f"Handler registry exceeds the {MAX_HANDLERS}-handler limit"
        )

    registrations: dict[TaskType, HandlerSpec] = {}
    for spec in validated:
        _register_spec(registrations, spec)
    return registrations


def _initialize_handler(spec: HandlerSpec) -> HandlerStatus:
    """Initialize and health check one handler without affecting the others."""

    if spec.initialize is not None:

        try:
            spec.initialize()
        except Exception:
            return HandlerStatus(
                task_type=spec.task_type,
                capabilities=spec.capabilities,
                ready=False,
                reason=INITIALIZATION_FAILED
            )

    if spec.health_check is not None:

        try:
            result = spec.health_check()
        except Exception:
            return HandlerStatus(
                task_type=spec.task_type,
                capabilities=spec.capabilities,
                ready=False,
                reason=HEALTH_CHECK_FAILED
            )

        if type(result) is not bool:
            return HandlerStatus(
                task_type=spec.task_type,
                capabilities=spec.capabilities,
                ready=False,
                reason=INVALID_HEALTH_RESULT
            )

        if not result:
            return HandlerStatus(
                task_type=spec.task_type,
                capabilities=spec.capabilities,
                ready=False,
                reason=HEALTH_CHECK_FAILED
            )

    return HandlerStatus(
        task_type=spec.task_type,
        capabilities=spec.capabilities,
        ready=True,
        reason=READY
    )


class HandlerRegistry:
    """Register and look up handler specifications by exact TaskType.

    The catalog includes all configured specifications. The existing Worker
    executor and signed capability view use only the fixed startup snapshot
    created from constructor entries. Later catalog registrations are not
    activated by lookup or registration.
    """

    def __init__(self, specs: Iterable[HandlerSpec] = ()):

        validated = _validate_specs(specs)
        statuses: list[HandlerStatus] = []
        ready_specs: list[HandlerSpec] = []
        health_checks: list[
            tuple[TaskType, Callable[[], bool]]
        ] = []

        for spec in validated.values():

            status = _initialize_handler(spec)
            statuses.append(status)

            if not status.ready:
                continue

            ready_specs.append(spec)

            if spec.health_check is not None:
                health_checks.append((spec.task_type, spec.health_check))

        handlers = {
            spec.task_type: spec.handler for spec in ready_specs
        }
        validators = {
            spec.task_type: spec.validate_input
            for spec in ready_specs
            if spec.validate_input is not None
        }
        requirements = {
            spec.task_type: spec.resource_requirements
            for spec in ready_specs
        }
        capabilities = tuple(sorted({
            capability
            for spec in ready_specs
            for capability in spec.capabilities
        }))

        self._snapshot = ReadyHandlerSnapshot(
            capabilities=capabilities,
            handlers=MappingProxyType(dict(handlers)),
            validators=MappingProxyType(dict(validators)),
            resource_requirements=MappingProxyType(dict(requirements)),
            statuses=tuple(statuses),
            configured_count=len(validated)
        )
        self._health_checks = tuple(health_checks)
        self._health_checks_by_task_type = MappingProxyType({
            task_type: health_check
            for task_type, health_check in health_checks
        })
        self._executor = _ValidatedHandlerExecutor(
            self._snapshot.handlers, self._snapshot.validators,
        )
        self._registrations = validated
        self._registration_lock = Lock()

    def register(self, spec: HandlerSpec) -> None:
        """Add a specification without running its callbacks or replacing an entry."""
        with self._registration_lock:
            _register_spec(self._registrations, spec)

    def get(self, task_type: TaskType) -> HandlerSpec | None:
        """Find a registered specification, or return None for a missing type."""
        _require_task_type(task_type)
        with self._registration_lock:
            return self._registrations.get(task_type)

    def is_registered(self, task_type: TaskType) -> bool:
        """Check whether the catalog has a specification for this task type."""
        return self.get(task_type) is not None

    def registered_snapshot(self) -> Mapping[TaskType, HandlerSpec]:
        """Return a detached, read-only inventory in task type value order."""
        with self._registration_lock:
            entries = sorted(self._registrations.items(), key=lambda entry: entry[0].value)
        return MappingProxyType(dict(entries))

    @property
    def snapshot(self) -> ReadyHandlerSnapshot:
        return self._snapshot

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Capabilities declared for the signed registration identity."""

        return self._snapshot.capabilities

    @property
    def executor(self) -> Executor:
        """Execution mapping that validates input before dispatching a handler."""

        return self._executor

    @property
    def statuses(self) -> tuple[HandlerStatus, ...]:
        return self._snapshot.statuses

    @property
    def task_types(self) -> tuple[TaskType, ...]:
        return self._snapshot.task_types

    def ready(self) -> bool:
        """Return whether new tasks may be acquired under the declared handlers.

        The registry is not ready when no handler is in the ready snapshot or
        when any declared handler's health check now fails (or raises).
        """

        if not self._snapshot.handlers:
            return False

        for _task_type, health_check in self._health_checks:

            try:
                result = health_check()
            except Exception:
                return False

            if result is not True:
                return False

        return True

    def ready_for_task_types(
        self, task_types: Iterable[TaskType],
    ) -> bool:
        """Health gate restricted to the supplied startup-ready task types.

        Only handlers participating in a verified capability declaration should
        be passed here, so an unverified handler cannot pause admission. An
        empty declaration is never ready for new task acquisition.
        """

        if (
            isinstance(task_types, (str, bytes, Mapping))
            or not isinstance(task_types, Iterable)
        ):
            raise HandlerConfigurationError(
                "Handler health gate requires an iterable of TaskType values"
            )

        allowed = []

        for task_type in task_types:
            _require_task_type(task_type)
            allowed.append(task_type)

        if not allowed:
            return False

        for task_type in allowed:

            if task_type not in self._snapshot.handlers:
                return False

            health_check = self._health_checks_by_task_type.get(task_type)

            if health_check is None:
                continue

            try:
                result = health_check()
            except Exception:
                return False

            if result is not True:
                return False

        return True

    def executor_for_task_types(
        self, task_types: Iterable[TaskType],
    ) -> Executor:
        """Return an executor restricted to the supplied startup-ready types.

        The allowlist comes from the fixed startup snapshot, so handlers added
        to the catalog later are never dispatchable by this executor.
        """

        if (
            isinstance(task_types, (str, bytes, Mapping))
            or not isinstance(task_types, Iterable)
        ):
            raise HandlerConfigurationError(
                "Handler executor selection requires an iterable of TaskType values"
            )

        allowed = set()

        for task_type in task_types:
            _require_task_type(task_type)
            allowed.add(task_type)

        allowed_handlers = {
            task_type: handler
            for task_type, handler in self._snapshot.handlers.items()
            if task_type in allowed
        }
        allowed_validators = {
            task_type: validator
            for task_type, validator in self._snapshot.validators.items()
            if task_type in allowed
        }

        return _ValidatedHandlerExecutor(
            allowed_handlers, allowed_validators,
        )
