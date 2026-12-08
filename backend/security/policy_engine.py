"""Unified, side-effect-free policy evaluation engine (Stage 4.4).

The engine evaluates four independent dimensions in a deterministic order:

1. Context validity (structural fail-closed checks)
2. Trust + data authorization (via the Stage 4.3 ``can_access_data`` policy)
3. Runtime eligibility (via the existing Runtime filter rules)
4. Capability availability (via the existing Runtime filter capability rules)

It does not modify Trust, Runtime, task, attempt, or registry state.
There is no dynamic rule language: one typed, immutable context and one
structured evaluation result.

``PolicyContext`` never contains raw task payloads, secrets, HMAC material,
or credentials. It carries only task metadata and detached Trust/Runtime
snapshots.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from backend.models.identity import NodeIdentity
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import DataClassification, NodeTrust

from backend.security.policy import PolicyReason, can_access_data
from backend.scheduler.runtime_filter import evaluate_runtime_eligibility


POLICY_VERSION = "4.4"

POLICY_ALLOWED = "policy_allowed"
POLICY_CONTEXT_INVALID = "policy_context_invalid"
CONTEXT_VALID = "context_valid"
DATA_CLASS_AUTHORIZED = "data_class_authorized"
CAPABILITY_SATISFIED = "capability_satisfied"

CAPABILITY_REASON_CODES = frozenset({
    "invalid_required_capability",
    "required_capability_missing",
})


@dataclass(frozen=True)
class PolicyContext:
    """Immutable snapshot needed to evaluate one Worker for one task.

    The context is built from detached copies of the Worker identity, Trust,
    and Runtime snapshots plus task metadata. It intentionally excludes the
    task payload, credentials, secrets, and HMAC material.
    """

    task_id: str
    task_type: TaskType
    required_capabilities: tuple[str, ...]
    data_class: DataClassification
    requires_gpu: bool
    min_gpu_memory_gb: float | None
    max_latency_ms: float | None
    worker_identity: NodeIdentity
    trust: NodeTrust
    runtime: NodeRuntime
    evaluated_at: datetime

    @classmethod
    def from_task_and_node(
        cls,
        task: TaskRequest,
        node: ComputeNode,
        *,
        evaluated_at: datetime | None = None,
    ) -> "PolicyContext":
        """Build a detached, immutable context from current task/node models."""

        timestamp = (
            evaluated_at
            if evaluated_at is not None
            else datetime.now(timezone.utc)
        )

        return cls(
            task_id=task.task_id,
            task_type=task.task_type,
            required_capabilities=tuple(task.required_capabilities),
            data_class=task.data_class,
            requires_gpu=task.requires_gpu,
            min_gpu_memory_gb=task.min_gpu_memory_gb,
            max_latency_ms=task.max_latency_ms,
            worker_identity=node.identity.model_copy(deep=True),
            trust=node.trust.model_copy(deep=True),
            runtime=node.runtime.model_copy(deep=True),
            evaluated_at=timestamp,
        )


@dataclass(frozen=True)
class PolicyCheckResult:
    """Result of one policy dimension."""

    check: str
    allowed: bool
    reason_code: str


@dataclass(frozen=True)
class PolicyEvaluation:
    """Deterministic, machine-readable result of one policy evaluation."""

    allowed: bool
    reason_code: str
    policy_version: str
    evaluated_at: datetime
    checks: tuple[PolicyCheckResult, ...]

    def check(self, name: str) -> PolicyCheckResult | None:
        """Return the named check result, if it was evaluated."""

        for result in self.checks:
            if result.check == name:
                return result

        return None


def _to_utc(value) -> datetime | None:

    if not isinstance(value, datetime):
        return None

    try:
        if value.tzinfo is None or value.utcoffset() is None:
            return None

        return value.astimezone(timezone.utc)

    except (OverflowError, ValueError):
        return None


def _deny_context(context) -> PolicyEvaluation:
    """Fail closed for an unusable context without touching any state."""

    evaluated_at = (
        context.evaluated_at
        if isinstance(context, PolicyContext)
        and isinstance(context.evaluated_at, datetime)
        else None
    )

    return PolicyEvaluation(
        allowed=False,
        reason_code=POLICY_CONTEXT_INVALID,
        policy_version=POLICY_VERSION,
        evaluated_at=evaluated_at,
        checks=(PolicyCheckResult(
            check="context",
            allowed=False,
            reason_code=POLICY_CONTEXT_INVALID,
        ),),
    )


def _result(
    *,
    checks: tuple[PolicyCheckResult, ...],
    reason_code: str,
    evaluated_at: datetime,
) -> PolicyEvaluation:

    return PolicyEvaluation(
        allowed=reason_code == POLICY_ALLOWED,
        reason_code=reason_code,
        policy_version=POLICY_VERSION,
        evaluated_at=evaluated_at,
        checks=checks,
    )


class PolicyEngine:
    """Evaluate one ``PolicyContext`` without side effects."""

    def evaluate(self, context: PolicyContext) -> PolicyEvaluation:
        """Return an ALLOW/DENY evaluation with stable reason codes."""

        if not isinstance(context, PolicyContext):
            return _deny_context(context)

        evaluated_at = _to_utc(context.evaluated_at)
        if evaluated_at is None:
            return _deny_context(context)

        # Structural context checks; malformed snapshots fail closed.
        if (
            type(context.task_type) is not TaskType
            or not isinstance(context.worker_identity, NodeIdentity)
            or not isinstance(context.runtime, NodeRuntime)
            or not isinstance(context.required_capabilities, (tuple, list))
            or not isinstance(context.requires_gpu, bool)
        ):
            return _deny_context(context)

        # Unknown classification is a data-policy denial, not an ALLOW.
        if type(context.data_class) is not DataClassification:
            return _result(
                checks=(PolicyCheckResult(
                    check="data",
                    allowed=False,
                    reason_code=PolicyReason.UNKNOWN_DATA_CLASS.value,
                ),),
                reason_code=PolicyReason.UNKNOWN_DATA_CLASS.value,
                evaluated_at=evaluated_at,
            )

        checks: list[PolicyCheckResult] = [
            PolicyCheckResult("context", True, CONTEXT_VALID),
        ]

        # Trust + data authorization (Stage 4.3 policy).
        access = can_access_data(
            context.trust,
            context.data_class,
            now=evaluated_at,
        )

        if not access.allowed:

            reason = access.reason.value

            if reason in {
                PolicyReason.TRUST_STATE_INVALID.value,
                PolicyReason.TRUST_STATUS_NOT_TRUSTED.value,
                PolicyReason.TRUST_EXPIRATION_MISSING.value,
                PolicyReason.TRUST_EXPIRATION_INVALID.value,
                PolicyReason.TRUST_EXPIRED.value,
            }:
                checks.append(PolicyCheckResult("trust", False, reason))
                return _result(
                    checks=tuple(checks),
                    reason_code=reason,
                    evaluated_at=evaluated_at,
                )

            checks.append(PolicyCheckResult("trust", True, "eligible"))
            checks.append(PolicyCheckResult("data", False, reason))
            return _result(
                checks=tuple(checks),
                reason_code=reason,
                evaluated_at=evaluated_at,
            )

        checks.append(PolicyCheckResult("trust", True, "eligible"))
        checks.append(PolicyCheckResult(
            "data", True, DATA_CLASS_AUTHORIZED,
        ))

        # Runtime + capability eligibility reuses the existing filter rules.
        try:
            task = TaskRequest(
                task_type=context.task_type,
                data_class=context.data_class,
                required_capabilities=list(context.required_capabilities),
                requires_gpu=context.requires_gpu,
                min_gpu_memory_gb=context.min_gpu_memory_gb,
                max_latency_ms=context.max_latency_ms,
            )
            node = ComputeNode(
                identity=context.worker_identity,
                trust=context.trust,
                runtime=context.runtime,
            )
            runtime = evaluate_runtime_eligibility(node, task)
        except Exception:
            return _deny_context(context)

        if runtime.eligible:
            checks.append(PolicyCheckResult(
                "runtime", True, runtime.reason_code,
            ))
            checks.append(PolicyCheckResult(
                "capability", True, CAPABILITY_SATISFIED,
            ))
            return _result(
                checks=tuple(checks),
                reason_code=POLICY_ALLOWED,
                evaluated_at=evaluated_at,
            )

        if runtime.reason_code in CAPABILITY_REASON_CODES:
            checks.append(PolicyCheckResult(
                "capability", False, runtime.reason_code,
            ))
        else:
            checks.append(PolicyCheckResult(
                "runtime", False, runtime.reason_code,
            ))

        return _result(
            checks=tuple(checks),
            reason_code=runtime.reason_code,
            evaluated_at=evaluated_at,
        )
