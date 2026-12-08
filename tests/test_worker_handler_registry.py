"""Tests for the local Handler Registry and readiness-derived capabilities.

Stage 4.2.8.3.5.3.1. These tests use local handler doubles and the real
Controller Worker HTTP APIs through TestClient; no external services are used.
"""

import json
import logging

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from uuid import UUID

import pytest

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.execution import (
    ExecutionOffer,
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt
)
from backend.models.identity import NodeIdentity, NodeType
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.security.identity import generate_node_secret

from worker.agent import WorkerAgent
from worker.capability_validation import CapabilityPolicy, CapabilityValidator
from worker.errors import (
    RegistrationDeferred,
    StartNotSent,
    WorkerServiceUnavailable,
)
from worker.execution_client import (
    CHALLENGE_PATH,
    POLL_PATH,
    START_PATH,
    WorkerExecutionClient
)
from worker.execution_loop import (
    WorkerExecutionConfig,
    WorkerExecutionLoop,
    WorkerExecutionState
)
from worker.executor import (
    ExecutionError,
    ExecutionOutcome,
    Handler,
    HandlerExecutor,
    InvalidTaskInput,
    UnsupportedTaskType
)
from worker.handler_registry import (
    HEALTH_CHECK_FAILED,
    INITIALIZATION_FAILED,
    INVALID_HEALTH_RESULT,
    READY,
    DuplicateHandlerError,
    HandlerConfigurationError,
    HandlerRegistry,
    HandlerResourceRequirements,
    HandlerSpec,
    HandlerStatus,
    ReadyHandlerSnapshot
)
from worker.transport import HttpResponse
from tests.test_worker_execution_client import FakeTransport, poll_response


WORKER_ID = "handler-registry-worker"
NOW = datetime(2040, 1, 1, tzinfo=timezone.utc)
EXCEPTION_MARKER = "private-handler-exception-marker"
INPUT_MARKER = "private-handler-input-marker"
OUTPUT_MARKER = "private-handler-output-marker"
DEFAULT_CAPABILITIES = ("cpu_compute", "local_processing")
EVENT_TIMEOUT = 4

CLASSIFICATION = TaskType.CLASSIFICATION
EMBEDDING = TaskType.EMBEDDING


# ======================================
# Handler Doubles
# ======================================


def success_handler(grant):
    return ExecutionOutcome(success=True, output={"marker": OUTPUT_MARKER})


def recording_handler(calls, *, success=True, output=None):
    def handler(grant):
        calls.append(grant)
        return ExecutionOutcome(
            success=success,
            output={"marker": OUTPUT_MARKER} if output is None else output,
        )
    return handler


def handler_spec(
    task_type=CLASSIFICATION,
    capabilities=("classification",),
    *,
    handler=None,
    **options,
):
    return HandlerSpec(
        task_type=task_type,
        capabilities=capabilities,
        handler=handler if handler is not None else success_handler,
        **options,
    )


def make_registry(*specs):
    return HandlerRegistry(specs)


CLASSIFICATION_POLICY = CapabilityPolicy({CLASSIFICATION: ("classification",)})
EMBEDDING_POLICY = CapabilityPolicy({EMBEDDING: ("embedding", "gpu_compute")})


# ======================================
# Loop Doubles
# ======================================


def _make_offer(number=1, *, epoch=1):
    from worker.execution_client import PollOffer

    return PollOffer(
        task_id=f"handler-task-{number}",
        attempt_id=UUID(int=number),
        controller_epoch=UUID(int=epoch),
        expires_at=NOW + timedelta(minutes=5),
    )


def _make_grant(offer, *, task_type=CLASSIFICATION, payload=None):
    return ExecutionRequest(
        offer=ExecutionOffer(
            **offer.model_dump(),
            worker_id=WORKER_ID,
            selected_trust_version=1,
        ),
        request=TaskRequest(
            task_id=offer.task_id,
            task_type=task_type,
            payload=(
                {"value": INPUT_MARKER}
                if payload is None
                else payload
            ),
            created_at=NOW,
        ),
    )


def _make_receipt(result):
    return ResultReceipt(
        task_id=result.task_id,
        attempt_id=result.attempt_id,
        controller_epoch=result.controller_epoch,
        worker_id=WORKER_ID,
        status=(
            TaskStatus.COMPLETED
            if result.success
            else TaskStatus.FAILED
        ),
        task_version=2,
        accepted_at=NOW,
        result_digest=result.result_digest(),
    )


def _resolve(step, *args):
    if isinstance(step, BaseException):
        raise step
    return step(*args) if callable(step) else step


class _NoTransport:
    def request(self, *args, **kwargs):
        pytest.fail("Local handler preparation must not make HTTP requests")


class LoopClient:
    """Minimal WorkerExecutionClient double for deterministic loop tests."""

    worker_id = WORKER_ID

    def __init__(
        self,
        *,
        polls=(),
        starts=(),
        submissions=(),
        on_poll=None,
    ):
        self.poll_steps = deque(polls)
        self.start_steps = deque(starts)
        self.submission_steps = deque(submissions)
        self.on_poll = on_poll
        self.poll_count = 0
        self.start_calls = []
        self.result_calls = []
        self.receipts = []
        self._real = WorkerExecutionClient(
            WORKER_ID, "ba" * 32, _NoTransport()
        )

    def prepare_result(self, result):
        return self._real.prepare_result(result)

    def poll(self):
        self.poll_count += 1
        if self.on_poll is not None:
            self.on_poll()
        step = self.poll_steps.popleft() if self.poll_steps else None
        return _resolve(step)

    def start(self, offer, *, before_send=None):
        if before_send is not None and not before_send():
            raise StartNotSent()
        self.start_calls.append(offer)
        step = (
            self.start_steps.popleft()
            if self.start_steps
            else _make_grant
        )
        return _resolve(step, offer)

    def submit_result_with_retry(self, result, *, max_attempts):
        self.result_calls.append(
            (result.model_copy(deep=True), max_attempts)
        )
        step = (
            self.submission_steps.popleft()
            if self.submission_steps
            else _make_receipt
        )
        receipt = _resolve(step, result)
        self.receipts.append(receipt)
        return receipt


def loop_for(client, executor, *, ready=None, config=None):
    return WorkerExecutionLoop(
        client,
        executor,
        config=config if config is not None else WorkerExecutionConfig(),
        clock=lambda: 0.0,
        wait=lambda _delay: None,
        ready=ready if ready is not None else (lambda: True),
    )


# ======================================
# Agent HTTP Helpers
# ======================================


def make_identity(
    *,
    node_id=WORKER_ID,
    capabilities=DEFAULT_CAPABILITIES,
    node_type=NodeType.EDGE_WORKER,
):
    return NodeIdentity(
        node_id=node_id,
        name="Handler Registry Worker",
        node_type=node_type,
        endpoint="http://127.0.0.1:9601",
        capabilities=list(capabilities),
    )


def agent_metrics():
    return {
        "gpu_metrics_available": False,
        "cpu_usage": 10,
        "memory_usage": 20,
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def http_post(http, *, captured_paths=None, captured_registrations=None):
    def post(path, body):
        if captured_paths is not None:
            captured_paths.append(path)
        if (
            captured_registrations is not None
            and path == "/api/v1/nodes"
        ):
            captured_registrations.append(deepcopy(body))
        response = http.post(path, json=body)
        return response.status_code, response.json()
    return post


def make_agent(identity, secret, post, *, registry=None, policy=None, **options):
    if registry is not None:
        return WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=policy,
            execution_transport=_NoTransport(),
            **options,
        )
    return WorkerAgent(
        identity, secret, post, agent_metrics,
        **options,
    )


# ======================================
# A. Ready Snapshot and Capability Derivation
# ======================================


def test_all_ready_handlers_derive_capabilities_and_execution_mapping():
    classification_calls = []
    embedding_calls = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("Classification",),
            handler=recording_handler(classification_calls),
        ),
        handler_spec(
            EMBEDDING, ("embedding", "gpu_compute"),
            handler=recording_handler(embedding_calls),
        ),
    )

    snapshot = registry.snapshot

    assert isinstance(snapshot, ReadyHandlerSnapshot)
    assert snapshot.capabilities == ("classification", "embedding", "gpu_compute")
    assert set(snapshot.task_types) == {CLASSIFICATION, EMBEDDING}
    assert snapshot.ready_count == 2
    assert snapshot.configured_count == 2
    assert all(status.ready for status in snapshot.statuses)
    assert registry.task_types == (CLASSIFICATION, EMBEDDING)
    assert registry.ready() is True

    grant = _make_grant(_make_offer())
    outcome = registry.executor.execute(grant)

    assert outcome.success is True
    assert classification_calls == [grant]
    assert embedding_calls == []


def test_partial_readiness_excludes_failed_handlers_everywhere():
    classification_calls = []
    embedding_calls = []

    def failing_initialize():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(classification_calls),
        ),
        handler_spec(
            EMBEDDING, ("gpu_compute",),
            handler=recording_handler(embedding_calls),
            initialize=failing_initialize,
        ),
    )

    assert registry.capabilities == ("classification",)
    assert registry.task_types == (CLASSIFICATION,)
    assert registry.snapshot.configured_count == 2
    assert registry.snapshot.ready_count == 1

    statuses = {
        status.task_type: status for status in registry.statuses
    }

    assert statuses[CLASSIFICATION].ready is True
    assert statuses[CLASSIFICATION].reason == READY
    assert statuses[EMBEDDING].ready is False
    assert statuses[EMBEDDING].reason == INITIALIZATION_FAILED

    with pytest.raises(UnsupportedTaskType):
        registry.executor.execute(
            _make_grant(_make_offer(), task_type=EMBEDDING)
        )

    assert classification_calls == []
    assert embedding_calls == []


def test_all_handlers_failed_declares_no_compute_capabilities():
    def failing_initialize():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(CLASSIFICATION, ("classification",),
                     initialize=failing_initialize),
        handler_spec(EMBEDDING, ("embedding",),
                     health_check=lambda: False),
    )

    assert registry.capabilities == ()
    assert registry.snapshot.handlers == {}
    assert registry.snapshot.ready_count == 0
    assert registry.ready() is False

    with pytest.raises(UnsupportedTaskType):
        registry.executor.execute(_make_grant(_make_offer()))


def test_empty_registry_declares_no_capabilities_and_is_not_ready():
    registry = make_registry()

    assert registry.capabilities == ()
    assert registry.snapshot.configured_count == 0
    assert registry.task_types == ()
    assert registry.ready() is False


def test_registry_without_health_checks_stays_ready_after_initialization():
    registry = make_registry(
        handler_spec(CLASSIFICATION, ("classification",)),
    )

    assert registry.ready() is True
    assert registry.ready() is True


def test_capability_tags_are_normalized_and_deduplicated_across_handlers():
    registry = make_registry(
        handler_spec(
            CLASSIFICATION,
            (" GPU_Compute ", "classification", "gpu_compute"),
        ),
        handler_spec(EMBEDDING, ("Classification",)),
    )

    assert registry.capabilities == ("classification", "gpu_compute")
    assert registry.snapshot.statuses[0].capabilities == (
        "classification", "gpu_compute",
    )


def test_ready_snapshot_is_read_only():
    registry = make_registry(handler_spec())
    snapshot = registry.snapshot

    assert isinstance(snapshot.capabilities, tuple)
    assert isinstance(snapshot.statuses, tuple)

    with pytest.raises(TypeError):
        snapshot.handlers[EMBEDDING] = success_handler

    with pytest.raises(TypeError):
        snapshot.validators[EMBEDDING] = lambda grant: None

    with pytest.raises(TypeError):
        snapshot.resource_requirements[EMBEDDING] = (
            HandlerResourceRequirements()
        )


def test_snapshot_exposes_validated_resource_requirements():
    requirements = HandlerResourceRequirements(
        requires_gpu=True,
        min_gpu_memory_gb=8,
        max_latency_ms=100,
    )
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("gpu_compute",),
            resource_requirements=requirements,
        )
    )

    assert (
        registry.snapshot.resource_requirements[CLASSIFICATION]
        == requirements
    )
    assert registry.ready() is True


# ======================================
# B. Configuration Validation and Failure Isolation
# ======================================


def test_duplicate_task_type_mapping_is_rejected_before_initialization():
    initialized = []

    def record_initialize():
        initialized.append(True)

    specs = [
        handler_spec(CLASSIFICATION, ("classification",),
                     initialize=record_initialize),
        handler_spec(CLASSIFICATION, ("second_classification",)),
    ]

    with pytest.raises(
        HandlerConfigurationError, match="Duplicate handler mapping"
    ):
        HandlerRegistry(specs)

    assert initialized == []


@pytest.mark.parametrize(
    "capabilities",
    [
        pytest.param("classification", id="string-not-sequence"),
        pytest.param(["classification", 1], id="non-string-tag"),
        pytest.param([""], id="empty-tag"),
        pytest.param(["   "], id="whitespace-tag"),
        pytest.param([None], id="none-tag"),
        pytest.param(123, id="not-iterable"),
    ],
)
def test_invalid_capability_configuration_is_rejected(capabilities):
    with pytest.raises(HandlerConfigurationError):
        HandlerSpec(
            task_type=CLASSIFICATION,
            capabilities=capabilities,
            handler=success_handler,
        )


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"handler": None}, id="handler-not-callable"),
        pytest.param({"task_type": "classification"}, id="task-type-not-enum"),
        pytest.param({"initialize": 1}, id="initialize-not-callable"),
        pytest.param({"health_check": "yes"}, id="health-check-not-callable"),
        pytest.param({"validate_input": 1}, id="validator-not-callable"),
        pytest.param(
            {"resource_requirements": "gpu"},
            id="requirements-not-descriptor",
        ),
    ],
)
def test_invalid_handler_spec_configuration_is_rejected(options):
    fields = {
        "task_type": CLASSIFICATION,
        "capabilities": ("classification",),
        "handler": success_handler,
    }
    fields.update(options)

    with pytest.raises(HandlerConfigurationError):
        HandlerSpec(**fields)


@pytest.mark.parametrize(
    "requirements",
    [
        pytest.param({"requires_gpu": "yes"}, id="requires-gpu-not-bool"),
        pytest.param(
            {"min_gpu_memory_gb": -1, "requires_gpu": True},
            id="negative-gpu-memory",
        ),
        pytest.param(
            {"min_gpu_memory_gb": float("nan"), "requires_gpu": True},
            id="nan-gpu-memory",
        ),
        pytest.param(
            {"min_gpu_memory_gb": float("inf"), "requires_gpu": True},
            id="infinite-gpu-memory",
        ),
        pytest.param(
            {"min_gpu_memory_gb": 8},
            id="gpu-memory-without-gpu",
        ),
        pytest.param(
            {"max_latency_ms": 0}, id="zero-latency"
        ),
        pytest.param(
            {"max_latency_ms": -1}, id="negative-latency"
        ),
        pytest.param(
            {"max_latency_ms": float("nan")}, id="nan-latency"
        ),
        pytest.param(
            {"requires_gpu": True, "min_gpu_memory_gb": "8"},
            id="gpu-memory-not-number",
        ),
    ],
)
def test_invalid_resource_requirement_descriptors_are_rejected(requirements):
    with pytest.raises(HandlerConfigurationError):
        HandlerResourceRequirements(**requirements)


def test_registry_rejects_mapping_and_non_spec_entries():
    with pytest.raises(HandlerConfigurationError):
        HandlerRegistry({CLASSIFICATION: handler_spec()})

    with pytest.raises(HandlerConfigurationError):
        HandlerRegistry([object()])


def test_initialization_failure_isolated_from_independent_handlers():
    calls = []

    def failing_initialize():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(
            EMBEDDING, ("embedding",),
            initialize=failing_initialize,
        ),
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(calls),
        ),
    )

    assert registry.capabilities == ("classification",)
    outcome = registry.executor.execute(_make_grant(_make_offer()))

    assert outcome.success is True
    assert len(calls) == 1
    assert registry.ready() is True


def test_health_check_exception_isolated_from_independent_handlers():
    calls = []

    def failing_health_check():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(EMBEDDING, ("embedding",),
                     health_check=failing_health_check),
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(calls),
        ),
    )

    statuses = {
        status.task_type: status for status in registry.statuses
    }

    assert statuses[EMBEDDING].ready is False
    assert statuses[EMBEDDING].reason == HEALTH_CHECK_FAILED
    assert statuses[CLASSIFICATION].ready is True
    assert registry.capabilities == ("classification",)
    assert registry.ready() is True
    assert registry.executor.execute(_make_grant(_make_offer())).success is True
    assert len(calls) == 1


def test_health_check_must_return_a_boolean():
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: "healthy",
        ),
        handler_spec(
            EMBEDDING, ("embedding",),
            health_check=lambda: 1,
        ),
    )

    assert registry.capabilities == ()
    assert registry.ready() is False

    reasons = {status.reason for status in registry.statuses}

    assert reasons == {INVALID_HEALTH_RESULT}


def test_statuses_report_configuration_order_and_reason_codes():

    def failing_initialize():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(EMBEDDING, ("embedding",)),
        handler_spec(
            CLASSIFICATION, ("classification",),
            initialize=failing_initialize,
        ),
    )

    statuses = registry.statuses

    assert [status.task_type for status in statuses] == [
        EMBEDDING, CLASSIFICATION,
    ]
    assert isinstance(statuses[0], HandlerStatus)
    assert statuses[0].ready is True
    assert statuses[0].reason == READY
    assert statuses[1].ready is False
    assert statuses[1].reason == INITIALIZATION_FAILED
    assert statuses[1].capabilities == ("classification",)


# ======================================
# C. Registration Capabilities over the Existing Worker HTTP Route
# ======================================


def test_controller_receives_only_ready_capabilities_from_signed_registration():
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    paths = []
    registrations = []

    def failing_initialize():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("Classification",),
        ),
        handler_spec(
            EMBEDDING, ("gpu_compute",),
            initialize=failing_initialize,
        ),
    )

    assert registry.capabilities == ("classification",)

    with TestClient(app) as http:
        post = http_post(
            http,
            captured_paths=paths,
            captured_registrations=registrations,
        )
        agent = make_agent(
            identity, secret, post,
            registry=registry,
            policy=CLASSIFICATION_POLICY,
        )

        assert agent.identity.capabilities == ["classification"]
        assert "cpu_compute" not in agent.identity.capabilities
        assert "local_processing" not in agent.identity.capabilities
        assert "gpu_compute" not in agent.identity.capabilities

        node = agent.step()

        assert node.runtime.status.value == "online"
        assert len(registrations) == 1

        signed_identity = registrations[0]["identity"]

        assert signed_identity["capabilities"] == ["classification"]
        assert set(registrations[0]) == {
            "identity", "nonce", "signature",
        }
        assert secret not in json.dumps(registrations[0])

        controller_node = app.state.node_registry.get(
            identity.node_id, refresh_runtime=False
        )

        assert controller_node.identity.capabilities == ["classification"]
        assert paths.count("/api/v1/nodes") == 1
        assert paths.index("/api/v1/nodes") < paths.index(
            "/api/v1/runtime/heartbeat"
        )


def test_all_unready_handlers_register_without_compute_capabilities():

    def failing_initialize():
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(CLASSIFICATION, ("classification",),
                     initialize=failing_initialize),
        handler_spec(EMBEDDING, ("embedding",),
                     health_check=lambda: False),
    )
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    registrations = []
    transport_calls = []

    class NoPollTransport:
        def request(self, path, body, **kwargs):
            transport_calls.append(path)
            raise AssertionError("An unready Worker must not poll")

    with TestClient(app) as http:
        post = http_post(http, captured_registrations=registrations)
        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=CapabilityPolicy({}),
            execution_transport=NoPollTransport(),
        )

        agent.step()
        agent._heartbeat_ready.set()

        assert registry.capabilities == ()
        assert registrations[0]["identity"]["capabilities"] == []
        controller_node = app.state.node_registry.get(
            identity.node_id, refresh_runtime=False
        )
        assert controller_node.identity.capabilities == []
        assert agent.identity.capabilities == []
        assert agent._verified_task_types == ()

        state = agent.execution_loop.run_once()

        assert state is WorkerExecutionState.BACKOFF
        assert transport_calls == []
        assert agent.execution_loop.state is WorkerExecutionState.BACKOFF


def test_worker_agent_requires_an_explicit_capability_policy():
    identity = make_identity()
    registry = make_registry(handler_spec())

    with pytest.raises(ValueError, match="CapabilityPolicy"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            handler_registry=registry,
            execution_transport=_NoTransport(),
        )


def test_capability_policy_is_rejected_outside_execution_mode():
    with pytest.raises(ValueError, match="execution mode"):
        WorkerAgent(
            make_identity(), generate_node_secret(),
            lambda path, body: None, agent_metrics,
            capability_policy=CLASSIFICATION_POLICY,
        )


def test_worker_agent_rejects_legacy_or_unbound_executors():
    identity = make_identity()

    with pytest.raises(ValueError, match="bare execute"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            executor=object(),
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )

    with pytest.raises(ValueError, match="bound to a HandlerRegistry"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            executor=HandlerExecutor({CLASSIFICATION: success_handler}),
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )


def test_worker_agent_rejects_executor_bound_to_a_different_registry():
    identity = make_identity()
    registry = make_registry(handler_spec())
    other_registry = make_registry(handler_spec())

    with pytest.raises(ValueError, match="same registry"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            handler_registry=registry,
            executor=HandlerExecutor.from_registry(other_registry),
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )


def test_worker_agent_rejects_executor_with_unverified_handlers():
    identity = make_identity()
    registry = make_registry(handler_spec())

    with pytest.raises(ValueError, match="not verified"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            handler_registry=registry,
            executor=HandlerExecutor(
                {CLASSIFICATION: recording_handler([])},
                registry=registry,
            ),
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )

    with pytest.raises(ValueError, match="not verified"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            handler_registry=registry,
            executor=HandlerExecutor(
                {
                    CLASSIFICATION: registry.snapshot.handlers[CLASSIFICATION],
                    EMBEDDING: recording_handler([]),
                },
                registry=registry,
            ),
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )


def test_worker_agent_accepts_a_registry_bound_executor():
    identity = make_identity()
    registry = make_registry(handler_spec())

    agent = WorkerAgent(
        identity, generate_node_secret(), lambda path, body: None,
        agent_metrics,
        executor=HandlerExecutor.from_registry(registry),
        capability_policy=CLASSIFICATION_POLICY,
        execution_transport=_NoTransport(),
    )

    assert agent._handler_registry is registry
    assert agent.identity.capabilities == ["classification"]
    assert agent._verified_task_types == (CLASSIFICATION,)
    assert agent.execution_loop is not None


def test_worker_identity_and_execution_whitelist_follow_verified_capabilities():
    identity = make_identity()
    registry = make_registry(
        handler_spec(CLASSIFICATION, ("classification",)),
        handler_spec(EMBEDDING, ("embedding", "gpu_compute")),
    )

    agent = WorkerAgent(
        identity, generate_node_secret(), lambda path, body: None,
        agent_metrics,
        handler_registry=registry,
        capability_policy=CLASSIFICATION_POLICY,
        execution_transport=_NoTransport(),
    )

    verified = CapabilityValidator.validate(
        registry, CLASSIFICATION_POLICY,
    )

    assert verified.capabilities == ("classification",)
    assert agent.identity.capabilities == list(verified.capabilities)
    assert agent._verified_task_types == (CLASSIFICATION,)

    # A startup-ready handler rejected by the policy is not executable, even
    # though its capability label is unique to it.
    with pytest.raises(UnsupportedTaskType):
        agent.execution_loop._executor.execute(
            _make_grant(_make_offer(), task_type=EMBEDDING)
        )
    assert agent.execution_loop._executor.execute(
        _make_grant(_make_offer())
    ).success is True


def test_later_registered_handlers_do_not_enter_the_current_snapshot():
    registry = make_registry(handler_spec())
    agent = WorkerAgent(
        make_identity(), generate_node_secret(),
        lambda path, body: None, agent_metrics,
        handler_registry=registry,
        capability_policy=CLASSIFICATION_POLICY,
        execution_transport=_NoTransport(),
    )

    registry.register(handler_spec(EMBEDDING, ("embedding",)))

    assert registry.is_registered(EMBEDDING)
    assert agent._verified_task_types == (CLASSIFICATION,)
    assert agent.identity.capabilities == ["classification"]
    with pytest.raises(UnsupportedTaskType):
        agent.execution_loop._executor.execute(
            _make_grant(_make_offer(), task_type=EMBEDDING)
        )


def test_health_gate_only_considers_verified_handlers():
    classification_health = {"ready": True}
    embedding_health = {"ready": True}
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: classification_health["ready"],
        ),
        handler_spec(
            EMBEDDING, ("embedding",),
            health_check=lambda: embedding_health["ready"],
        ),
    )
    agent = WorkerAgent(
        make_identity(), generate_node_secret(),
        lambda path, body: None, agent_metrics,
        handler_registry=registry,
        capability_policy=CLASSIFICATION_POLICY,
        execution_transport=_NoTransport(),
    )
    agent._heartbeat_ready.set()

    embedding_health["ready"] = False
    assert agent._execution_ready() is True

    classification_health["ready"] = False
    assert agent._execution_ready() is False

    classification_health["ready"] = True
    assert agent._execution_ready() is True


def test_worker_agent_registry_requires_execution_transport():
    identity = make_identity()
    registry = make_registry(handler_spec())

    with pytest.raises(ValueError, match="execution transport"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            handler_registry=registry,
            capability_policy=CLASSIFICATION_POLICY,
        )


def test_worker_agent_rejects_an_invalid_registry_object():
    identity = make_identity()

    with pytest.raises(ValueError, match="Invalid Handler registry"):
        WorkerAgent(
            identity, generate_node_secret(), lambda path, body: None,
            agent_metrics,
            handler_registry=object(),
            execution_transport=_NoTransport(),
        )


def test_heartbeat_only_mode_keeps_static_configured_capabilities():
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    registrations = []

    with TestClient(app) as http:
        post = http_post(http, captured_registrations=registrations)
        agent = make_agent(identity, secret, post)

        assert agent.execution_loop is None
        assert agent.identity.capabilities == list(DEFAULT_CAPABILITIES)

        agent.step()

        assert registrations[0]["identity"]["capabilities"] == sorted(
            DEFAULT_CAPABILITIES
        )
        controller_node = app.state.node_registry.get(
            identity.node_id, refresh_runtime=False
        )
        assert controller_node.identity.capabilities == sorted(
            DEFAULT_CAPABILITIES
        )


def test_first_signed_registration_defers_until_declared_handlers_are_healthy():
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    health = {"ready": True}
    registrations = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )

    with TestClient(app) as http:
        post = http_post(http, captured_registrations=registrations)
        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )

        health["ready"] = False

        with pytest.raises(RegistrationDeferred):
            agent.step()

        # The Challenge exchange happened, but no signed registration POST did.
        assert registrations == []
        assert agent.registered is False

        health["ready"] = True

        node = agent.step()

        assert node.runtime.status.value == "online"
        assert len(registrations) == 1
        assert registrations[0]["identity"]["capabilities"] == ["classification"]
        controller_node = app.state.node_registry.get(
            identity.node_id, refresh_runtime=False
        )
        assert controller_node.identity.capabilities == ["classification"]


def test_ambiguous_registration_retry_reuses_the_frozen_identity():
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    health = {"ready": True}
    registrations = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )

    with TestClient(app) as http:
        def post(path, body):
            if path == "/api/v1/nodes":
                registrations.append(deepcopy(body))
                response = http.post(path, json=body)
                if len(registrations) == 1:
                    # The Controller processed the registration, but its
                    # response never reached the Worker.
                    raise OSError("registration response lost")
                return response.status_code, response.json()
            response = http.post(path, json=body)
            return response.status_code, response.json()

        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )

        with pytest.raises(OSError):
            agent.step()

        assert agent.registered is False
        assert len(registrations) == 1

        # The identity may already exist on the Controller. The frozen copy is
        # reused and health gating no longer blocks this connectivity retry.
        health["ready"] = False

        node = agent.step()

        assert node.runtime.status.value == "online"
        assert agent.registered is True
        assert len(registrations) == 2
        assert registrations[0]["identity"] == registrations[1]["identity"]
        assert registrations[1]["identity"]["capabilities"] == ["classification"]


def test_heartbeat_continues_while_declared_handlers_are_unhealthy():
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    health = {"ready": True}
    paths = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )

    with TestClient(app) as http:
        post = http_post(http, captured_paths=paths)
        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )

        agent.step()
        agent._heartbeat_ready.set()
        registrations = paths.count("/api/v1/nodes")

        health["ready"] = False

        node = agent.step()

        assert node.runtime.status.value == "online"
        assert paths.count("/api/v1/nodes") == registrations
        assert agent._heartbeat_ready.is_set()
        assert agent._execution_ready() is False

        health["ready"] = True
        assert agent._execution_ready() is True


# === APPENDIX: input validation / health loss / compatibility ===


# ======================================
# D. Input Validation Before Computation
# ======================================


def test_invalid_task_input_produces_failure_result_without_calling_handler():
    handler_calls = []

    def validator(grant):
        if grant.request.payload.get("value") != INPUT_MARKER:
            raise ValueError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(handler_calls),
            validate_input=validator,
        )
    )
    offer = _make_offer()
    client = LoopClient(
        polls=[offer],
        starts=[
            lambda next_offer: _make_grant(
                next_offer, payload={"value": "invalid"},
            )
        ],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, registry.executor)

    loop.run_once()

    assert client.start_calls == [offer]
    assert handler_calls == []
    [(result, _max_attempts)] = client.result_calls

    assert result.success is False
    assert result.error_code == "invalid_task_input"
    assert result.output is None
    assert loop.last_receipt is not None
    assert loop.pending_result is None
    assert EXCEPTION_MARKER not in json.dumps(result.model_dump(mode="json"))
    assert EXCEPTION_MARKER not in repr(result)


def test_unsupported_task_type_produces_failure_without_any_handler_call():
    classification_calls = []
    embedding_calls = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(classification_calls),
        ),
    )
    offer = _make_offer()
    client = LoopClient(
        polls=[offer],
        starts=[
            lambda next_offer: _make_grant(
                next_offer, task_type=EMBEDDING,
            )
        ],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, registry.executor)

    loop.run_once()

    [(result, _max_attempts)] = client.result_calls

    assert result.success is False
    assert result.error_code == "unsupported_task_type"
    assert classification_calls == []
    assert embedding_calls == []
    assert loop.last_receipt is not None


def test_valid_input_reaches_the_handler_exactly_once():
    handler_calls = []
    validator_calls = []

    def validator(grant):
        validator_calls.append(grant)

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(handler_calls),
            validate_input=validator,
        )
    )
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, registry.executor)

    loop.run_once()

    assert len(validator_calls) == 1
    assert len(handler_calls) == 1
    assert handler_calls[0].request.payload == {"value": INPUT_MARKER}

    [(result, _max_attempts)] = client.result_calls

    assert result.success is True
    assert result.output == {"marker": OUTPUT_MARKER}
    assert result.error_code is None
    assert loop.last_receipt.status is TaskStatus.COMPLETED


def test_input_validation_happens_after_authorization_before_handler():
    order = []
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )

    def validator(grant):
        # The Start grant was already authorized before input validation.
        assert len(client.start_calls) == 1
        order.append("validate")

    def handler(grant):
        order.append("handler")
        return ExecutionOutcome(success=True, output={"marker": OUTPUT_MARKER})

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=handler,
            validate_input=validator,
        )
    )
    loop = loop_for(client, registry.executor)

    loop.run_once()

    assert order == ["validate", "handler"]


def test_input_validator_exception_message_is_not_leaked(caplog):
    def validator(grant):
        raise RuntimeError(EXCEPTION_MARKER)

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            validate_input=validator,
        )
    )
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, registry.executor)

    with caplog.at_level(logging.DEBUG, logger="worker.execution_loop"):
        loop.run_once()

    [(result, _max_attempts)] = client.result_calls

    assert result.error_code == "invalid_task_input"
    assert EXCEPTION_MARKER not in json.dumps(result.model_dump(mode="json"))
    assert EXCEPTION_MARKER not in repr(result)
    assert EXCEPTION_MARKER not in caplog.text


def test_input_validator_is_not_called_for_an_unsupported_task_type():
    validator_calls = []
    handler_calls = []
    registry = make_registry(
        handler_spec(
            EMBEDDING, ("embedding",),
            handler=recording_handler(handler_calls),
            validate_input=lambda grant: validator_calls.append(grant),
        )
    )
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, registry.executor)

    loop.run_once()

    [(result, _max_attempts)] = client.result_calls

    assert result.error_code == "unsupported_task_type"
    assert validator_calls == []
    assert handler_calls == []


# ======================================
# E. Post-Registration Health Changes
# ======================================


def test_registry_readiness_tracks_declared_handler_health_and_recovers():
    health = {"ready": True}
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )

    assert registry.ready() is True

    health["ready"] = False
    assert registry.ready() is False

    health["ready"] = True
    assert registry.ready() is True


def test_health_loss_after_poll_return_prevents_start():
    health = {"ready": True}
    handler_calls = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(handler_calls),
            health_check=lambda: health["ready"],
        )
    )
    offer = _make_offer()
    client = LoopClient(
        polls=[offer],
        starts=[_make_grant],
        submissions=[_make_receipt],
        on_poll=lambda: health.update(ready=False),
    )
    loop = loop_for(client, registry.executor, ready=registry.ready)

    state = loop.run_once()

    assert client.poll_count == 1
    assert client.start_calls == []
    assert handler_calls == []
    assert state is WorkerExecutionState.IDLE
    assert registry.ready() is False


def test_health_loss_after_start_challenge_prevents_the_signed_start_post():
    health = {"ready": True}
    handler_calls = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(handler_calls),
            health_check=lambda: health["ready"],
        )
    )
    offer = _make_offer()
    transport = FakeTransport()
    transport.on(POLL_PATH, poll_response(offer))

    def challenge_handler(data):
        if data["purpose"] == "worker_start":
            health["ready"] = False
        return transport.default_challenge(data)

    transport.set_challenge_handler(challenge_handler)
    client = WorkerExecutionClient(
        WORKER_ID, "ba" * 32, transport, sleep=lambda _delay: None,
    )
    loop = loop_for(client, registry.executor, ready=registry.ready)

    state = loop.run_once()

    assert transport.paths == [
        CHALLENGE_PATH, POLL_PATH, CHALLENGE_PATH,
    ]
    assert START_PATH not in transport.paths
    assert handler_calls == []
    assert state is WorkerExecutionState.IDLE
    assert registry.ready() is False


def test_registration_retry_loop_waits_for_declared_handler_recovery(monkeypatch):
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    health = {"ready": True}
    registrations = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )

    with TestClient(app) as http:
        post = http_post(http, captured_registrations=registrations)
        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=_NoTransport(),
        )
        pauses = []

        def pause(_delay):
            pauses.append(_delay)
            # Recover the declared handler, then stop after the successful
            # registration + heartbeat cycle.
            health["ready"] = True
            if len(pauses) >= 2:
                agent._heartbeat_stop.set()

        monkeypatch.setattr(agent, "_heartbeat_pause", pause)

        health["ready"] = False

        agent._run_heartbeat()

        assert agent.registered is True
        assert agent._heartbeat_ready.is_set()
        assert len(registrations) == 1
        assert len(pauses) == 2
        assert registrations[0]["identity"]["capabilities"] == ["classification"]


def test_recovered_health_resumes_polling_through_the_agent_gate():
    health = {"ready": True}
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )
    transport = FakeTransport()
    transport.on(POLL_PATH, HttpResponse(204, b""))
    agent = WorkerAgent(
        make_identity(), generate_node_secret(),
        lambda path, body: None, agent_metrics,
        handler_registry=registry,
        capability_policy=CLASSIFICATION_POLICY,
        execution_transport=transport,
    )
    agent._heartbeat_ready.set()

    health["ready"] = False

    assert agent.execution_loop.run_once() is WorkerExecutionState.BACKOFF
    assert transport.requests == []

    health["ready"] = True

    assert agent.execution_loop.run_once() is WorkerExecutionState.IDLE
    assert transport.paths == [CHALLENGE_PATH, POLL_PATH]


def test_authorized_execution_and_result_submission_finish_after_health_loss():
    health = {"ready": True}
    handler_calls = []
    verified_task_types = (CLASSIFICATION,)

    def handler(grant):
        handler_calls.append(grant)
        health["ready"] = False
        return ExecutionOutcome(success=True, output={"marker": OUTPUT_MARKER})

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=handler,
            health_check=lambda: health["ready"],
        )
    )
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )
    loop = loop_for(
        client,
        registry.executor_for_task_types(verified_task_types),
        ready=lambda: registry.ready_for_task_types(verified_task_types),
    )

    loop.run_once()

    assert len(handler_calls) == 1
    assert len(client.result_calls) == 1
    assert client.result_calls[0][0].success is True
    assert loop.last_receipt is not None
    assert loop.last_receipt.status is TaskStatus.COMPLETED
    assert loop.pending_result is None
    assert registry.ready_for_task_types(verified_task_types) is False


def test_pending_result_retransmission_survives_health_loss_without_recompute():
    health = {"ready": True}
    handler_calls = []
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(handler_calls),
            health_check=lambda: health["ready"],
        )
    )
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[WorkerServiceUnavailable(), _make_receipt],
    )
    loop = loop_for(
        client,
        registry.executor,
        ready=registry.ready,
        config=WorkerExecutionConfig(result_max_attempts=2),
    )

    loop.run_once()

    assert len(handler_calls) == 1
    assert len(client.result_calls) == 1
    assert loop.pending_result is not None
    assert loop.state is WorkerExecutionState.RESULT_PENDING
    first_result = client.result_calls[0][0]

    health["ready"] = False

    loop.run_once()

    assert len(handler_calls) == 1
    assert len(client.result_calls) == 2
    assert loop.pending_result is None
    assert loop.last_receipt is not None
    assert loop.state is WorkerExecutionState.IDLE

    second_result, second_attempts = client.result_calls[1]

    assert second_attempts == 1
    assert second_result.model_dump() == first_result.model_dump()
    assert registry.ready() is False


def test_health_check_runtime_exception_is_treated_as_unready():
    health = {"raise": False, "ready": True}

    def health_check():
        if health["raise"]:
            raise RuntimeError(EXCEPTION_MARKER)
        return health["ready"]

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=health_check,
        )
    )
    client = LoopClient(polls=[_make_offer()])
    loop = loop_for(client, registry.executor, ready=registry.ready)

    assert registry.ready() is True

    health["raise"] = True

    assert registry.ready() is False

    state = loop.run_once()

    assert client.poll_count == 0
    assert state is WorkerExecutionState.BACKOFF


def test_recovered_health_allows_polling_again():
    health = {"ready": True}
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )
    client = LoopClient(polls=[None])
    loop = loop_for(client, registry.executor, ready=registry.ready)

    health["ready"] = False

    loop.run_once()
    assert client.poll_count == 0

    health["ready"] = True

    loop.run_once()
    assert client.poll_count == 1


def test_handler_unready_at_construction_stays_undeclared_after_recovery():
    health = {"ready": False}
    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=lambda: health["ready"],
        )
    )

    assert registry.capabilities == ()
    assert registry.snapshot.handlers == {}
    assert registry.ready() is False

    health["ready"] = True

    assert registry.capabilities == ()
    assert registry.snapshot.handlers == {}
    assert registry.ready() is False


def test_health_loss_does_not_re_register_or_change_signed_capabilities():
    identity = make_identity()
    secret = generate_node_secret()
    app = create_app(
        node_secrets={identity.node_id: secret},
        execution_tick_interval=3600.0,
    )
    paths = []
    registrations = []
    handler_calls = []
    transport_calls = []
    health = {"ready": True}

    class NoPollTransport:
        def request(self, path, body, **kwargs):
            transport_calls.append(path)
            raise AssertionError("An unready Worker must not poll")

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            handler=recording_handler(handler_calls),
            health_check=lambda: health["ready"],
        )
    )

    with TestClient(app) as http:
        post = http_post(
            http,
            captured_paths=paths,
            captured_registrations=registrations,
        )
        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=CLASSIFICATION_POLICY,
            execution_transport=NoPollTransport(),
            execution_config=WorkerExecutionConfig(poll_interval=0.05),
        )

        agent.step()
        # The managed heartbeat thread normally sets this; the test drives the
        # execution loop directly, so mark the latest heartbeat as current.
        agent._heartbeat_ready.set()

        registration_count = paths.count("/api/v1/nodes")
        signed_capabilities = list(agent.identity.capabilities)
        controller_node = app.state.node_registry.get(
            identity.node_id, refresh_runtime=False
        )
        controller_capabilities = list(controller_node.identity.capabilities)

        health["ready"] = False

        state = agent.execution_loop.run_once()

        assert state is WorkerExecutionState.BACKOFF
        assert transport_calls == []
        assert handler_calls == []
        assert paths.count("/api/v1/nodes") == registration_count
        assert list(agent.identity.capabilities) == signed_capabilities
        assert signed_capabilities == ["classification"]

        agent.step()

        assert paths.count("/api/v1/nodes") == registration_count
        refreshed_node = app.state.node_registry.get(
            identity.node_id, refresh_runtime=False
        )
        assert list(refreshed_node.identity.capabilities) == (
            controller_capabilities
        )
        assert refreshed_node.identity.capabilities == ["classification"]
        assert registry.ready() is False


def test_health_checks_run_before_poll_start_and_before_sending_start():
    checks = []

    def health_check():
        checks.append("check")
        return True

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            health_check=health_check,
        )
    )
    checks.clear()
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, registry.executor, ready=registry.ready)

    loop.run_once()

    # One readiness gate before Poll, one before the Start transition, and one
    # inside the before_send guard immediately before the signed Start POST.
    assert checks == ["check", "check", "check"]
    assert len(client.start_calls) == 1
    assert loop.last_receipt is not None


# ======================================
# F. Compatibility
# ======================================


def test_handler_executor_direct_injection_remains_supported():
    handler_calls = []
    executor = HandlerExecutor({
        CLASSIFICATION: recording_handler(handler_calls),
    })
    client = LoopClient(
        polls=[_make_offer()],
        starts=[_make_grant],
        submissions=[_make_receipt],
    )
    loop = loop_for(client, executor)

    loop.run_once()

    assert len(handler_calls) == 1
    assert loop.last_receipt is not None
    assert loop.pending_result is None


def test_registry_executor_preserves_unsupported_task_type_contract():
    registry = make_registry(handler_spec())

    with pytest.raises(UnsupportedTaskType):
        registry.executor.execute(
            _make_grant(_make_offer(), task_type=EMBEDDING)
        )


def test_input_validator_failure_is_a_distinct_execution_error():
    def validator(grant):
        raise ValueError("invalid")

    registry = make_registry(
        handler_spec(
            CLASSIFICATION, ("classification",),
            validate_input=validator,
        )
    )

    with pytest.raises(InvalidTaskInput):
        registry.executor.execute(_make_grant(_make_offer()))


# ======================================
# G. Configured Handler Inventory
# ======================================


def test_register_and_lookup_a_handler_by_task_type():
    calls = []
    spec = handler_spec(handler=recording_handler(calls))
    registry = HandlerRegistry()

    registry.register(spec)

    assert registry.get(CLASSIFICATION) == spec
    assert registry.is_registered(CLASSIFICATION)
    assert registry.get(EMBEDDING) is None
    assert not registry.is_registered(EMBEDDING)
    assert calls == []


def test_a_looked_up_handler_accepts_the_grant_and_returns_an_execution_outcome():
    grants = []

    class Classifier:
        def __call__(self, grant: ExecutionRequest) -> ExecutionOutcome:
            grants.append(grant)
            return ExecutionOutcome(success=True, output={"value": grant.request.payload["value"]})

    classify: Handler = Classifier()
    registry = HandlerRegistry()
    registry.register(handler_spec(handler=classify))
    registered = registry.get(CLASSIFICATION)
    assert registered is not None
    executor = HandlerExecutor({registered.task_type: registered.handler})
    grant = _make_grant(_make_offer())

    assert executor.execute(grant) == ExecutionOutcome(success=True, output={"value": INPUT_MARKER})
    assert grants == [grant]
    with pytest.raises(UnsupportedTaskType):
        executor.execute(_make_grant(_make_offer(), task_type=EMBEDDING))
    assert grants == [grant]


def test_a_looked_up_handler_uses_the_existing_execution_error_contract():
    error = ExecutionError("local handler failure")

    def fail(grant: ExecutionRequest) -> ExecutionOutcome:
        raise error

    registry = HandlerRegistry()
    registry.register(handler_spec(handler=fail))
    registered = registry.get(CLASSIFICATION)
    assert registered is not None
    executor = HandlerExecutor({registered.task_type: registered.handler})

    with pytest.raises(ExecutionError) as raised:
        executor.execute(_make_grant(_make_offer()))

    assert raised.value is error


def test_register_rejects_non_specification_without_changing_inventory():
    registry = HandlerRegistry((handler_spec(),))
    before = dict(registry.registered_snapshot())

    with pytest.raises(HandlerConfigurationError):
        registry.register(success_handler)

    assert dict(registry.registered_snapshot()) == before


@pytest.mark.parametrize("task_type", ["classification", None, 123])
def test_lookup_rejects_invalid_task_types(task_type):
    spec = handler_spec()
    registry = HandlerRegistry((spec,))

    with pytest.raises(HandlerConfigurationError):
        registry.get(task_type)
    with pytest.raises(HandlerConfigurationError):
        registry.is_registered(task_type)

    assert registry.get(CLASSIFICATION) == spec


def test_duplicate_registration_preserves_the_original_handler():
    first = handler_spec()
    replacement = handler_spec(capabilities=("replacement",))
    registry = HandlerRegistry((first,))

    with pytest.raises(DuplicateHandlerError):
        registry.register(replacement)

    assert registry.get(CLASSIFICATION) == first
    assert dict(registry.registered_snapshot()) == {CLASSIFICATION: first}


def test_snapshot_order_and_task_type_isolation():
    embedding = handler_spec(EMBEDDING, ("embedding",))
    classification = handler_spec()
    registry = HandlerRegistry((embedding,))

    registry.register(classification)

    for _ in range(2):
        assert tuple(registry.registered_snapshot().items()) == (
            (CLASSIFICATION, classification),
            (EMBEDDING, embedding),
        )
        assert registry.get(EMBEDDING) == embedding
        assert registry.get(CLASSIFICATION) == classification


def test_registered_specification_metadata_is_immutable():
    capabilities = ["embedding"]
    requirements = HandlerResourceRequirements(requires_gpu=True, min_gpu_memory_gb=2.0)
    spec = handler_spec(EMBEDDING, capabilities, resource_requirements=requirements)
    registry = HandlerRegistry((spec,))

    capabilities.append("unexpected capability")
    registered = registry.get(EMBEDDING)
    assert registered is not None
    with pytest.raises(FrozenInstanceError):
        registered.handler = lambda grant: ExecutionOutcome(success=False)
    with pytest.raises(FrozenInstanceError):
        registered.resource_requirements.min_gpu_memory_gb = 7.0

    assert registered.capabilities == ("embedding",)
    assert registered.resource_requirements.min_gpu_memory_gb == 2.0
    assert registered.handler is success_handler


def test_registered_snapshot_is_a_read_only_point_in_time_copy():
    classification = handler_spec()
    embedding = handler_spec(EMBEDDING, ("embedding",))
    registry = HandlerRegistry((classification,))
    before = registry.registered_snapshot()

    with pytest.raises(TypeError):
        before[EMBEDDING] = embedding
    detached = dict(before)
    detached.clear()
    registry.register(embedding)

    assert dict(before) == {CLASSIFICATION: classification}
    assert dict(registry.registered_snapshot()) == {
        CLASSIFICATION: classification, EMBEDDING: embedding,
    }


def test_foundational_registration_leaves_the_startup_ready_snapshot_fixed():
    classification = handler_spec()
    startup_calls = []

    def check_health():
        startup_calls.append("health checked")
        return True

    embedding = handler_spec(
        EMBEDDING,
        ("embedding",),
        initialize=lambda: startup_calls.append("initialized"),
        health_check=check_health,
    )
    registry = HandlerRegistry((classification,))
    ready_snapshot = registry.snapshot

    registry.register(embedding)

    assert registry.get(EMBEDDING) == embedding
    assert registry.snapshot is ready_snapshot
    assert tuple(registry.snapshot.handlers) == (CLASSIFICATION,)
    assert startup_calls == []


def test_configured_inventory_includes_an_initially_unready_handler():
    unavailable = handler_spec(health_check=lambda: False)
    registry = HandlerRegistry((unavailable,))

    assert registry.get(CLASSIFICATION) == unavailable
    assert registry.is_registered(CLASSIFICATION)
    assert dict(registry.registered_snapshot()) == {CLASSIFICATION: unavailable}
    assert not registry.ready()


def test_concurrent_registration_of_distinct_task_types_preserves_all_entries():
    registry = HandlerRegistry()
    specs = (handler_spec(), handler_spec(EMBEDDING, ("embedding",)))
    start = Barrier(2, timeout=EVENT_TIMEOUT)

    def register(spec):
        start.wait()
        registry.register(spec)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(register, spec) for spec in specs]
        for future in futures:
            future.result(timeout=EVENT_TIMEOUT)

    assert dict(registry.registered_snapshot()) == {spec.task_type: spec for spec in specs}


def test_concurrent_duplicate_registration_keeps_exactly_one_winner():
    registry = HandlerRegistry()
    specs = (handler_spec(capabilities=("first",)), handler_spec(capabilities=("second",)))
    start = Barrier(2, timeout=EVENT_TIMEOUT)

    def attempt(spec):
        start.wait()
        try:
            registry.register(spec)
        except DuplicateHandlerError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(attempt, spec) for spec in specs]
        winners = [spec for spec, future in zip(specs, futures) if future.result(timeout=EVENT_TIMEOUT)]

    assert len(winners) == 1
    assert registry.get(CLASSIFICATION) == winners[0]
    assert dict(registry.registered_snapshot()) == {CLASSIFICATION: winners[0]}


def test_concurrent_lookup_and_snapshot_are_consistent_across_publication():
    classification = handler_spec()
    embedding = handler_spec(EMBEDDING, ("embedding",))
    registry = HandlerRegistry((classification,))
    readers_ready = Barrier(3, timeout=EVENT_TIMEOUT)
    registration_complete = Event()

    def read():
        assert registry.get(CLASSIFICATION) == classification
        assert registry.get(EMBEDDING) is None
        before = registry.registered_snapshot()
        readers_ready.wait()
        assert registration_complete.wait(EVENT_TIMEOUT)
        assert dict(before) == {CLASSIFICATION: classification}
        assert registry.get(EMBEDDING) == embedding
        return dict(registry.registered_snapshot())

    def register():
        readers_ready.wait()
        try:
            registry.register(embedding)
        finally:
            registration_complete.set()

    expected = {CLASSIFICATION: classification, EMBEDDING: embedding}
    with ThreadPoolExecutor(max_workers=3) as pool:
        readers = [pool.submit(read) for _ in range(2)]
        publisher = pool.submit(register)
        publisher.result(timeout=EVENT_TIMEOUT)
        assert [reader.result(timeout=EVENT_TIMEOUT) for reader in readers] == [expected, expected]
