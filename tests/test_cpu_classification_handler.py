"""CPU sentiment classification handler and end-to-end Worker integration tests."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.execution import ExecutionResponse
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import DataClassification
from backend.security.execution_body import (
    MAX_EXECUTION_BODY_BYTES,
    canonical_execution_body,
)
from backend.security.identity import generate_node_secret

from worker.agent import WorkerAgent
from worker.capability_validation import (
    CapabilityValidationStatus,
    CapabilityValidator,
    verified_task_types,
)
from worker.execution_client import (
    CHALLENGE_PATH,
    POLL_PATH,
    RESULT_PATH,
    START_PATH,
)
from worker.executor import InvalidTaskInput, UnsupportedTaskType
from worker.handlers import (
    CpuSentimentClassificationHandler,
    create_cpu_capability_policy,
    create_cpu_handler_registry,
)
from worker.handlers.cpu_classification import (
    MAX_INPUT_BYTES,
    MAX_MATCHED_TERMS,
    MAX_TOKEN_COUNT,
    METHOD,
    SCHEMA_VERSION,
)
from worker.transport import HttpResponse
from tests.test_worker_handler_registry import (
    CLASSIFICATION,
    WORKER_ID,
    LoopClient,
    _make_grant,
    _make_offer,
    _make_receipt,
    agent_metrics,
    loop_for,
    make_identity,
)


TEXT_MARKER = "private-cpu-handler-input-marker"
POSITIVE_TEXT = "The service is excellent and reliable."
NEGATIVE_TEXT = "The service is terrible and unreliable."
NEUTRAL_TEXT = "The service is good and bad."
WORKER_INITIAL_CAPABILITIES = ("cpu_compute", "local_processing")


def grant_for(payload, *, task_type=TaskType.CLASSIFICATION):
    return _make_grant(_make_offer(), task_type=task_type, payload=payload)


def valid_payload(text=POSITIVE_TEXT):
    return {"schema_version": 1, "text": text}


def expected_output(
    label, positive, negative, token_count, positive_terms, negative_terms
):
    return {
        "schema_version": SCHEMA_VERSION,
        "label": label,
        "scores": {"positive": positive, "negative": negative},
        "token_count": token_count,
        "matched_terms": {
            "positive": positive_terms,
            "negative": negative_terms,
        },
        "method": METHOD,
    }


# ======================================
# Classification Results
# ======================================


def test_positive_text_is_classified_positive():
    handler = CpuSentimentClassificationHandler()

    outcome = handler(grant_for(valid_payload()))

    assert outcome.success is True
    assert outcome.output == expected_output(
        "positive", 2, 0, 6, ["excellent", "reliable"], [],
    )


def test_negative_text_is_classified_negative():
    handler = CpuSentimentClassificationHandler()

    outcome = handler(grant_for(valid_payload(NEGATIVE_TEXT)))

    assert outcome.success is True
    assert outcome.output == expected_output(
        "negative", 0, 2, 6, [], ["terrible", "unreliable"],
    )


@pytest.mark.parametrize(
    ("text", "positive", "negative"),
    [
        pytest.param("The service is good and bad.", 1, 1, id="equal-scores"),
        pytest.param("Nothing noteworthy happened here.", 0, 0, id="no-matches"),
    ],
)
def test_neutral_text_is_classified_neutral(text, positive, negative):
    handler = CpuSentimentClassificationHandler()

    outcome = handler(grant_for(valid_payload(text)))

    assert outcome.success is True
    assert outcome.output["label"] == "neutral"
    assert outcome.output["scores"] == {
        "positive": positive,
        "negative": negative,
    }


def test_identical_input_is_deterministic_and_does_not_mutate_it():
    handler = CpuSentimentClassificationHandler()
    payload = valid_payload("good great bad")
    grant = grant_for(payload)
    before = json.dumps(payload, sort_keys=True)

    first = handler(grant)
    second = handler(grant)

    assert first == second
    assert json.dumps(payload, sort_keys=True) == before
    assert first.output["matched_terms"]["positive"] == ["good", "great"]
    assert len(first.output["matched_terms"]["positive"]) <= MAX_MATCHED_TERMS


def test_output_is_json_safe_and_never_contains_the_raw_input():
    handler = CpuSentimentClassificationHandler()
    text = f"{POSITIVE_TEXT} {TEXT_MARKER}"

    outcome = handler(grant_for(valid_payload(text)))
    output = outcome.output

    assert set(output) == {
        "schema_version", "label", "scores", "token_count",
        "matched_terms", "method",
    }
    assert TEXT_MARKER not in json.dumps(output)
    assert "sentence" not in output

    wire = canonical_execution_body({"output": output})
    assert len(wire) < MAX_EXECUTION_BODY_BYTES
    ExecutionResponse(
        task_id=grant_for(valid_payload()).request.task_id,
        attempt_id=_make_offer().attempt_id,
        controller_epoch=_make_offer().controller_epoch,
        success=True,
        output=output,
    )


# ======================================
# Input Validation
# ======================================


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not-a-dict", id="not-an-object"),
        pytest.param({"text": POSITIVE_TEXT}, id="missing-schema"),
        pytest.param({"schema_version": 1}, id="missing-text"),
        pytest.param(
            {"schema_version": 1, "text": POSITIVE_TEXT, "extra": True},
            id="unknown-field",
        ),
        pytest.param(
            {"schema_version": True, "text": POSITIVE_TEXT},
            id="bool-schema",
        ),
        pytest.param(
            {"schema_version": 2, "text": POSITIVE_TEXT},
            id="unsupported-schema",
        ),
        pytest.param(
            {"schema_version": "1", "text": POSITIVE_TEXT},
            id="string-schema",
        ),
        pytest.param(
            {"schema_version": 1, "text": ""}, id="empty-text",
        ),
        pytest.param(
            {"schema_version": 1, "text": 7}, id="non-string-text",
        ),
        pytest.param(
            {"schema_version": 1, "text": "x" * (MAX_INPUT_BYTES + 1)},
            id="oversized-bytes",
        ),
        pytest.param(
            {"schema_version": 1, "text": "word " * (MAX_TOKEN_COUNT + 1)},
            id="oversized-tokens",
        ),
        pytest.param(
            {"schema_version": 1, "text": "\ud800"}, id="invalid-unicode",
        ),
    ],
)
def test_invalid_input_is_rejected_without_running_the_classifier(payload):
    handler = CpuSentimentClassificationHandler()

    with pytest.raises(InvalidTaskInput):
        handler(grant_for(payload))


def test_invalid_input_errors_never_echo_the_text():
    handler = CpuSentimentClassificationHandler()

    oversized = TEXT_MARKER + "x" * MAX_INPUT_BYTES

    with pytest.raises(InvalidTaskInput) as error:
        handler(grant_for({"schema_version": 1, "text": oversized}))

    assert TEXT_MARKER not in str(error.value)
    assert TEXT_MARKER not in repr(error.value)

    with pytest.raises(InvalidTaskInput) as error:
        handler(grant_for({
            "schema_version": 1,
            "text": POSITIVE_TEXT,
            "private": TEXT_MARKER,
        }))

    assert TEXT_MARKER not in str(error.value)
    assert TEXT_MARKER not in repr(error.value)


def test_validator_rejects_invalid_input_before_the_handler_runs():
    handler = CpuSentimentClassificationHandler()

    with pytest.raises(InvalidTaskInput):
        handler.validate_input(grant_for({"schema_version": 1, "text": ""}))

    # A valid payload passes the validator.
    handler.validate_input(grant_for(valid_payload()))


# ======================================
# Registry and Capability Verification
# ======================================


def test_cpu_handler_registry_is_verified_with_only_declared_capabilities():
    registry = create_cpu_handler_registry()
    policy = create_cpu_capability_policy()

    verified = CapabilityValidator.validate(registry, policy)

    assert verified.capabilities == ("classification", "cpu_compute")
    assert verified.by_task_type[CLASSIFICATION] == (
        "classification", "cpu_compute",
    )
    assert verified.statuses[CLASSIFICATION] is (
        CapabilityValidationStatus.VERIFIED
    )
    assert verified_task_types(verified) == (CLASSIFICATION,)

    outcome = registry.executor.execute(grant_for(valid_payload()))
    assert outcome.success is True
    assert outcome.output["label"] == "positive"


def test_worker_agent_publishes_only_verified_cpu_capabilities():
    identity = make_identity(capabilities=WORKER_INITIAL_CAPABILITIES)
    registry = create_cpu_handler_registry()
    policy = create_cpu_capability_policy()

    agent = WorkerAgent(
        identity, generate_node_secret(), lambda path, body: None,
        agent_metrics,
        handler_registry=registry,
        capability_policy=policy,
        execution_transport=_FailingTransport(),
    )

    assert agent.identity.capabilities == ["classification", "cpu_compute"]
    assert agent._verified_task_types == (CLASSIFICATION,)
    assert "local_processing" not in agent.identity.capabilities

    outcome = agent.execution_loop._executor.execute(grant_for(valid_payload()))
    assert outcome.output["label"] == "positive"

    with pytest.raises(UnsupportedTaskType):
        agent.execution_loop._executor.execute(
            grant_for(valid_payload(), task_type=TaskType.EMBEDDING)
        )


class _FailingTransport:
    def request(self, *args, **kwargs):
        pytest.fail("Construction-time capability checks must not poll")


# ======================================
# Full HTTP Worker Execution Chain
# ======================================


class _LiveTransport:
    """Adapter routing the real WorkerExecutionClient through TestClient HTTP."""

    def __init__(self, client):
        self.client = client
        self.paths = []

    def request(self, path, body, *, max_response_bytes=None):
        self.paths.append(path)
        response = self.client.post(
            path,
            content=body,
            headers={"Content-Type": "application/json"},
        )
        return HttpResponse(response.status_code, response.content)


def test_cpu_handler_completes_the_full_http_challenge_to_receipt_chain():
    identity = make_identity(capabilities=WORKER_INITIAL_CAPABILITIES)
    secret = generate_node_secret()
    app = create_app(
        node_secrets={WORKER_ID: secret},
        execution_tick_interval=3600.0,
    )
    registry = create_cpu_handler_registry()
    policy = create_cpu_capability_policy()

    with TestClient(app) as http:

        def post(path, body):
            response = http.post(path, json=body)
            return response.status_code, response.json()

        execution_transport = _LiveTransport(http)
        agent = WorkerAgent(
            identity, secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=policy,
            execution_transport=execution_transport,
        )

        # Worker registers, heartbeats, and is approved by the administrator.
        agent.step()
        nodes = app.state.node_registry
        node = nodes.get(WORKER_ID, refresh_runtime=False)
        nodes.approve_node(
            WORKER_ID,
            expected_version=node.trust.version,
            approved_by="cpu-handler-admin",
            allowed_data_classes=[
                DataClassification.PUBLIC,
                DataClassification.INTERNAL,
            ],
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )

        # The signed registration declared only verified capabilities.
        controller_node = nodes.get(WORKER_ID, refresh_runtime=False)
        assert controller_node.identity.capabilities == [
            "classification", "cpu_compute",
        ]

        task = app.state.task_service.submit_task(TaskRequest(
            task_type=TaskType.CLASSIFICATION,
            required_capabilities=["classification"],
            payload=valid_payload(),
        ))
        dispatcher = app.state.execution_dispatcher
        scheduled = dispatcher.schedule_next()
        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        assert scheduled.selected_node_id == WORKER_ID

        agent._heartbeat_ready.set()

        state = agent.execution_loop.run_once()

        assert state.value == "idle"
        assert execution_transport.paths == [
            CHALLENGE_PATH,
            POLL_PATH,
            CHALLENGE_PATH,
            START_PATH,
            CHALLENGE_PATH,
            RESULT_PATH,
        ]

        completed = dispatcher.get_execution_snapshot(task.task_id)
        receipt = completed.receipt

        assert completed.task.status.value == "completed"
        assert completed.attempt is not None
        assert completed.attempt.status.value == "completed"
        assert receipt is not None
        assert receipt.status.value == "completed"
        assert receipt.worker_id == WORKER_ID
        assert receipt.result_digest == (
            agent.execution_loop.last_receipt.result_digest
        )
        assert completed.task.result.output == expected_output(
            "positive", 2, 0, 6, ["excellent", "reliable"], [],
        )


def test_invalid_payload_produces_the_existing_failure_result_protocol():
    registry = create_cpu_handler_registry()
    policy = create_cpu_capability_policy()
    client = LoopClient(
        polls=[_make_offer()],
        starts=[
            lambda offer: _make_grant(
                offer,
                payload={"schema_version": 1, "text": ""},
            )
        ],
        submissions=[_make_receipt],
    )
    loop = loop_for(
        client,
        registry.executor_for_task_types((CLASSIFICATION,)),
        ready=lambda: True,
    )

    loop.run_once()

    [(result, _max_attempts)] = client.result_calls

    assert result.success is False
    assert result.error_code == "invalid_task_input"
    assert result.output is None
    assert loop.pending_result is None
    assert loop.last_receipt is not None
    assert loop.last_receipt.status.value == "failed"
