"""Validate local Handler declarations against fixed startup evidence and an explicit policy."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from backend.models.task import TaskType
from worker.handler_registry import (
    HandlerRegistry,
    HandlerResourceRequirements,
    HandlerSpec,
    HandlerStatus,
)


_CAPABILITY_TAG = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_TASK_TYPES = tuple(sorted(TaskType, key=lambda task_type: task_type.value))
_NO_CAPABILITIES: frozenset[str] = frozenset()


class CapabilityKind(StrEnum):
    """Classify declared labels. Resource labels carry no live resource measurements."""

    TASK = "task"
    RESOURCE = "resource"


class CapabilityValidationStatus(StrEnum):
    VERIFIED = "verified"
    NOT_REGISTERED = "not_registered"
    NOT_READY = "not_ready"
    REJECTED = "rejected"


class CapabilityIssueCode(StrEnum):
    UNKNOWN_TASK_TYPE = "unknown_task_type"
    HANDLER_NOT_REGISTERED = "handler_not_registered"
    HANDLER_NOT_READY = "handler_not_ready"
    HANDLER_BINDING_MISMATCH = "handler_binding_mismatch"
    INVALID_CAPABILITY = "invalid_capability"
    CAPABILITY_NOT_ALLOWED = "capability_not_allowed"
    INVALID_HANDLER_SPEC = "invalid_handler_spec"


@dataclass(frozen=True, slots=True)
class CapabilityValidationIssue:
    """A sanitized reason and its task type, if the type could be identified."""

    code: CapabilityIssueCode
    task_type: TaskType | None = None


@dataclass(frozen=True, slots=True)
class CapabilitySource:
    """Identify the Handler by its unique task type in the captured Registry."""

    task_type: TaskType
    kind: CapabilityKind


def _is_capability_tag(label: object) -> bool:
    return type(label) is str and len(label) <= 64 and _CAPABILITY_TAG.fullmatch(label) is not None


def _freeze_policy_rows(rows: Mapping[TaskType, Iterable[str]]) -> Mapping[TaskType, frozenset[str]]:
    if not isinstance(rows, Mapping):
        raise ValueError("Capability policy requires a mapping by task type")
    frozen = {}
    for task_type, labels in rows.items():
        if type(task_type) is not TaskType:
            raise ValueError("Capability policy requires TaskType keys")
        if isinstance(labels, (str, bytes, Mapping)) or not isinstance(labels, Iterable):
            raise ValueError("Capability policy requires an iterable of labels per task type")
        checked = set()
        for label in labels:
            if not _is_capability_tag(label):
                raise ValueError("Capability policy contains an invalid label")
            checked.add(label)
        frozen[task_type] = frozenset(checked)
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True, init=False)
class CapabilityPolicy:
    """Per-task allowlists. Resource labels are also explicitly listed per task."""

    task_capabilities: Mapping[TaskType, frozenset[str]]
    resource_capabilities: Mapping[TaskType, frozenset[str]]

    def __init__(
        self,
        task_capabilities: Mapping[TaskType, Iterable[str]],
        resource_capabilities: Mapping[TaskType, Iterable[str]] | None = None,
    ):
        tasks = _freeze_policy_rows(task_capabilities)
        resources = _freeze_policy_rows({} if resource_capabilities is None else resource_capabilities)
        task_labels: set[str] = set()
        for labels in tasks.values():
            if not task_labels.isdisjoint(labels):
                raise ValueError("A task-specific capability can belong to only one task type")
            task_labels.update(labels)
        if any(not task_labels.isdisjoint(labels) for labels in resources.values()):
            raise ValueError("A capability cannot be both task-specific and a resource label")
        object.__setattr__(self, "task_capabilities", tasks)
        object.__setattr__(self, "resource_capabilities", resources)


@dataclass(frozen=True, slots=True)
class VerifiedCapabilities:
    """Detached validation result with task-scoped provenance for each label."""

    by_task_type: Mapping[TaskType, tuple[str, ...]]
    capabilities: tuple[str, ...]
    sources: Mapping[str, tuple[CapabilitySource, ...]]
    statuses: Mapping[TaskType, CapabilityValidationStatus]
    issues: tuple[CapabilityValidationIssue, ...]

    def __post_init__(self) -> None:
        by_task = {task_type: tuple(labels) for task_type, labels in self.by_task_type.items()}
        sources = {label: tuple(entries) for label, entries in self.sources.items()}
        object.__setattr__(self, "by_task_type", MappingProxyType(by_task))
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        object.__setattr__(self, "sources", MappingProxyType(sources))
        object.__setattr__(self, "statuses", MappingProxyType(dict(self.statuses)))
        object.__setattr__(self, "issues", tuple(self.issues))


def _verify_spec(
    task_type: TaskType,
    spec: object,
    startup_handler: object,
    startup_status: HandlerStatus | None,
    policy: CapabilityPolicy,
) -> tuple[str, ...] | CapabilityIssueCode:
    # An exact specification has the base class's frozen metadata contract.
    if type(spec) is not HandlerSpec:
        return CapabilityIssueCode.INVALID_HANDLER_SPEC
    spec_task_type = getattr(spec, "task_type", None)
    handler = getattr(spec, "handler", None)
    requirements = getattr(spec, "resource_requirements", None)
    if (
        type(spec_task_type) is not TaskType
        or not callable(handler)
        or type(requirements) is not HandlerResourceRequirements
    ):
        return CapabilityIssueCode.INVALID_HANDLER_SPEC
    if spec_task_type is not task_type:
        return CapabilityIssueCode.HANDLER_BINDING_MISMATCH

    if getattr(startup_status, "ready", None) is not True or startup_handler is None:
        return CapabilityIssueCode.HANDLER_NOT_READY
    if startup_handler is not handler:
        return CapabilityIssueCode.HANDLER_BINDING_MISMATCH

    labels = getattr(spec, "capabilities", None)
    if type(labels) is not tuple or any(not _is_capability_tag(label) for label in labels):
        return CapabilityIssueCode.INVALID_CAPABILITY
    startup_labels = getattr(startup_status, "capabilities", None)
    if type(startup_labels) is not tuple or any(not _is_capability_tag(label) for label in startup_labels):
        return CapabilityIssueCode.HANDLER_NOT_READY
    if labels != startup_labels:
        return CapabilityIssueCode.HANDLER_BINDING_MISMATCH

    task_labels = policy.task_capabilities.get(task_type)
    resource_labels = policy.resource_capabilities.get(task_type)
    if task_labels is None and resource_labels is None:
        return CapabilityIssueCode.CAPABILITY_NOT_ALLOWED
    allowed = (task_labels or _NO_CAPABILITIES) | (resource_labels or _NO_CAPABILITIES)
    if not allowed.issuperset(labels):
        return CapabilityIssueCode.CAPABILITY_NOT_ALLOWED
    return tuple(sorted(set(labels)))


class CapabilityValidator:
    """Consume Registry snapshots once, without invoking computation or readiness hooks."""

    @staticmethod
    def validate(registry: HandlerRegistry, policy: CapabilityPolicy) -> VerifiedCapabilities:
        catalog = registry.registered_snapshot()
        startup = registry.snapshot

        # TaskType inherits str. Drop malformed keys before any enum lookup so
        # a plain string cannot supply registration or readiness evidence.
        registered = {key: spec for key, spec in catalog.items() if type(key) is TaskType}
        ready_handlers = startup.handlers
        startup_handlers = {key: handler for key, handler in ready_handlers.items() if type(key) is TaskType}
        unknown_type = len(registered) != len(catalog) or len(startup_handlers) != len(ready_handlers)
        startup_statuses: dict[TaskType, HandlerStatus | None] = {}
        for row in startup.statuses:
            if type(row) is not HandlerStatus:
                continue
            task_type = getattr(row, "task_type", None)
            if type(task_type) is not TaskType:
                unknown_type = True
                continue
            # Multiple rows do not provide unambiguous startup evidence.
            startup_statuses[task_type] = None if task_type in startup_statuses else row

        by_task_type: dict[TaskType, tuple[str, ...]] = {}
        statuses: dict[TaskType, CapabilityValidationStatus] = {}
        sources: dict[str, list[CapabilitySource]] = {}
        issues = [CapabilityValidationIssue(CapabilityIssueCode.UNKNOWN_TASK_TYPE)] if unknown_type else []
        for task_type in _TASK_TYPES:
            if task_type not in registered:
                by_task_type[task_type] = ()
                statuses[task_type] = CapabilityValidationStatus.NOT_REGISTERED
                issues.append(CapabilityValidationIssue(CapabilityIssueCode.HANDLER_NOT_REGISTERED, task_type))
                continue

            verified = _verify_spec(
                task_type,
                registered[task_type],
                startup_handlers.get(task_type),
                startup_statuses.get(task_type),
                policy,
            )
            if isinstance(verified, CapabilityIssueCode):
                by_task_type[task_type] = ()
                statuses[task_type] = (
                    CapabilityValidationStatus.NOT_READY
                    if verified is CapabilityIssueCode.HANDLER_NOT_READY
                    else CapabilityValidationStatus.REJECTED
                )
                issues.append(CapabilityValidationIssue(verified, task_type))
                continue

            by_task_type[task_type] = verified
            statuses[task_type] = CapabilityValidationStatus.VERIFIED
            resource_labels = policy.resource_capabilities.get(task_type, _NO_CAPABILITIES)
            for label in verified:
                kind = CapabilityKind.RESOURCE if label in resource_labels else CapabilityKind.TASK
                sources.setdefault(label, []).append(CapabilitySource(task_type, kind))

        capabilities = tuple(sorted(sources))
        return VerifiedCapabilities(
            by_task_type=by_task_type,
            capabilities=capabilities,
            sources={label: tuple(sources[label]) for label in capabilities},
            statuses=statuses,
            issues=tuple(issues),
        )


def verified_task_types(result: VerifiedCapabilities) -> tuple[TaskType, ...]:
    """Return the sorted task types whose handlers passed policy validation."""

    return tuple(sorted(
        (
            task_type
            for task_type, status in result.statuses.items()
            if status is CapabilityValidationStatus.VERIFIED
        ),
        key=lambda task_type: task_type.value,
    ))
