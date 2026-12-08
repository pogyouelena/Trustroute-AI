"""Real CUDA embedding Handler tests and full HTTP execution-chain tests.

These tests require PyTorch built with CUDA, Transformers, and a CUDA device.
They are skipped when the active interpreter does not provide that stack (the
CPU-only project ``.venv``); run them with the CUDA-enabled interpreter.
"""

import json
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

torch = pytest.importorskip(
    "torch", reason="PyTorch is required for GPU embedding tests"
)
pytest.importorskip(
    "transformers", reason="Transformers is required for GPU embedding tests"
)

if not torch.cuda.is_available():
    pytest.skip(
        "A CUDA device is required for GPU embedding tests",
        allow_module_level=True,
    )

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import DataClassification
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
from worker.executor import ExecutionError, InvalidTaskInput
from worker.handlers import (
    EXPECTED_DIMENSIONS,
    GpuEmbeddingHandler,
    GpuEmbeddingUnavailable,
    create_cpu_capability_policy,
    create_cpu_handler_registry,
    create_gpu_embedding_capability_policy,
    create_gpu_embedding_handler_registry,
)
from worker.handlers.gpu_embedding import (
    MAX_BATCH_SIZE,
    MAX_TEXT_BYTES,
    MAX_TOKENS,
    SCHEMA_VERSION as GPU_SCHEMA_VERSION,
)
from worker.transport import HttpResponse
from tests.test_worker_handler_registry import (
    CLASSIFICATION,
    LoopClient,
    _make_grant,
    _make_offer,
    _make_receipt,
    agent_metrics,
    loop_for,
    make_identity,
)


EMBEDDING = TaskType.EMBEDDING
GPU_WORKER_ID = "gpu-embedding-worker"
CPU_WORKER_ID = "cpu-classification-worker"
TEXT_MARKER = "private-gpu-input-marker"
BILINGUAL_TEXTS = [
    "TrustRoute AI distributes trusted computing tasks.",
    "可信计算节点负责执行 AI 推理任务。",
]


# ======================================
# Fixtures
# ======================================


@pytest.fixture(scope="session")
def gpu_components():
    registry = create_gpu_embedding_handler_registry()
    policy = create_gpu_embedding_capability_policy()
    handler = registry.snapshot.handlers[EMBEDDING]

    yield SimpleNamespace(
        registry=registry,
        policy=policy,
        handler=handler,
    )

    torch.cuda.empty_cache()


def embedding_payload(texts=None):
    return {
        "schema_version": 1,
        "texts": list(BILINGUAL_TEXTS if texts is None else texts),
    }


def embedding_grant(payload):
    return _make_grant(_make_offer(), task_type=EMBEDDING, payload=payload)


# ======================================
# Structural Input Validation
# ======================================


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not-an-object", id="not-an-object"),
        pytest.param({"texts": BILINGUAL_TEXTS}, id="missing-schema"),
        pytest.param({"schema_version": 1}, id="missing-texts"),
        pytest.param(
            {"schema_version": 1, "texts": BILINGUAL_TEXTS, "extra": 1},
            id="unknown-field",
        ),
        pytest.param(
            {"schema_version": True, "texts": BILINGUAL_TEXTS},
            id="bool-schema",
        ),
        pytest.param(
            {"schema_version": 2, "texts": BILINGUAL_TEXTS},
            id="wrong-schema",
        ),
        pytest.param(
            {"schema_version": "1", "texts": BILINGUAL_TEXTS},
            id="string-schema",
        ),
        pytest.param(
            {"schema_version": 1, "texts": []}, id="empty-list",
        ),
        pytest.param(
            {"schema_version": 1, "texts": "text"}, id="not-a-list",
        ),
        pytest.param(
            {"schema_version": 1, "texts": [""]}, id="empty-text",
        ),
        pytest.param(
            {"schema_version": 1, "texts": [7]}, id="non-string-text",
        ),
        pytest.param(
            {
                "schema_version": 1,
                "texts": [f"text-{index}" for index in range(MAX_BATCH_SIZE + 1)],
            },
            id="oversized-batch",
        ),
        pytest.param(
            {"schema_version": 1, "texts": ["x" * (MAX_TEXT_BYTES + 1)]},
            id="oversized-text",
        ),
        pytest.param(
            {"schema_version": 1, "texts": ["\ud800"]}, id="invalid-unicode",
        ),
    ],
)
def test_invalid_input_is_rejected_without_touching_the_gpu(payload):
    handler = GpuEmbeddingHandler()

    with pytest.raises(InvalidTaskInput):
        handler.validate_input(embedding_grant(payload))


def test_cpu_device_configuration_is_rejected():
    with pytest.raises(ValueError, match="CUDA device"):
        GpuEmbeddingHandler(device="cpu")


def test_cuda_unavailable_fails_closed_without_cpu_fallback(monkeypatch):
    import worker.handlers.gpu_embedding as gpu_module

    class _NoCudaTorch:
        class cuda:
            @staticmethod
            def is_available():
                return False

    monkeypatch.setattr(gpu_module, "_load_torch", lambda: _NoCudaTorch())

    handler = GpuEmbeddingHandler()

    with pytest.raises(GpuEmbeddingUnavailable):
        handler.initialize()

    assert handler.health_check() is False

    # A Registry built from a handler whose initialization failed excludes it
    # from the ready startup snapshot: no embedding/gpu_compute capability is
    # advertised and no task can be admitted.
    registry = create_gpu_embedding_handler_registry()
    policy = create_gpu_embedding_capability_policy()

    assert registry.snapshot.handlers == {}
    assert registry.capabilities == ()
    assert registry.ready() is False

    verified = CapabilityValidator.validate(registry, policy)
    assert verified.capabilities == ()
    assert verified.statuses[EMBEDDING] is not (
        CapabilityValidationStatus.VERIFIED
    )
    assert verified_task_types(verified) == ()

    agent = WorkerAgent(
        make_identity(),
        generate_node_secret(),
        lambda path, body: None,
        agent_metrics,
        handler_registry=registry,
        capability_policy=policy,
        execution_transport=_FailingTransport(),
    )
    assert agent.identity.capabilities == []
    assert agent._verified_task_types == ()
    assert agent._execution_ready() is False


class _FailingTransport:
    def request(self, *args, **kwargs):
        pytest.fail("No execution request is allowed while capabilities are absent")


# ======================================
# Real CUDA Inference
# ======================================


def test_gpu_handler_registry_is_verified_with_declared_capabilities(gpu_components):

    verified = CapabilityValidator.validate(
        gpu_components.registry, gpu_components.policy,
    )

    assert verified.capabilities == ("embedding", "gpu_compute")
    assert verified.by_task_type[EMBEDDING] == (
        "embedding", "gpu_compute",
    )
    assert verified.statuses[EMBEDDING] is (
        CapabilityValidationStatus.VERIFIED
    )
    assert verified_task_types(verified) == (EMBEDDING,)
    assert gpu_components.registry.ready() is True


def test_real_cuda_inference_returns_normalized_embeddings(gpu_components):

    outcome = gpu_components.registry.executor.execute(
        embedding_grant(embedding_payload())
    )

    assert outcome.success is True
    output = outcome.output

    assert output["schema_version"] == GPU_SCHEMA_VERSION
    assert output["dimensions"] == EXPECTED_DIMENSIONS
    assert output["dimensions"] == 384
    assert output["normalized"] is True
    assert output["device"] == "cuda"
    assert output["model"] == "paraphrase-multilingual-MiniLM-L12-v2"
    assert len(output["embeddings"]) == len(BILINGUAL_TEXTS)

    for vector in output["embeddings"]:

        assert len(vector) == EXPECTED_DIMENSIONS
        assert all(type(value) is float and math.isfinite(value) for value in vector)
        norm = math.sqrt(sum(value * value for value in vector))
        assert norm == pytest.approx(1.0, abs=1e-4)

    serialized = json.dumps(output)
    assert "TrustRoute AI distributes" not in serialized
    assert "可信计算节点" not in serialized
    assert TEXT_MARKER not in serialized

    # The model really lives on a CUDA device.
    model = gpu_components.handler._model
    assert {parameter.device.type for parameter in model.parameters()} == {"cuda"}


def test_token_limit_is_rejected_instead_of_truncated(gpu_components):

    long_text = "word " * (MAX_TOKENS + 1)

    with pytest.raises(InvalidTaskInput):
        gpu_components.registry.executor.execute(
            embedding_grant(embedding_payload([long_text]))
        )


def test_cuda_oom_is_reported_as_safe_execution_failure(gpu_components, monkeypatch):

    handler = gpu_components.handler
    original_model = handler._model

    class _OomModel:
        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1, device="cuda"))])

        def __call__(self, **inputs):
            raise torch.cuda.OutOfMemoryError("simulated out of memory")

    try:
        handler._model = _OomModel()

        with pytest.raises(ExecutionError) as error:
            handler(embedding_grant(embedding_payload(["one text"])))

        assert "out of memory" in str(error.value).lower()
        assert "one text" not in str(error.value)
    finally:
        handler._model = original_model
        torch.cuda.empty_cache()


# ======================================
# Full HTTP Execution Chain with GPU/CPU Isolation
# ======================================


class _LiveTransport:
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


def test_gpu_worker_completes_http_chain_and_cpu_worker_is_not_selected(
    gpu_components,
):

    gpu_identity = make_identity(node_id=GPU_WORKER_ID)
    cpu_identity = make_identity(node_id=CPU_WORKER_ID)
    gpu_secret = generate_node_secret()
    cpu_secret = generate_node_secret()

    app = create_app(
        node_secrets={
            GPU_WORKER_ID: gpu_secret,
            CPU_WORKER_ID: cpu_secret,
        },
        execution_tick_interval=3600.0,
    )

    with TestClient(app) as http:

        def post_factory():
            def post(path, body):
                response = http.post(path, json=body)
                return response.status_code, response.json()
            return post

        gpu_transport = _LiveTransport(http)
        gpu_agent = WorkerAgent(
            gpu_identity, gpu_secret, post_factory(), agent_metrics,
            handler_registry=gpu_components.registry,
            capability_policy=gpu_components.policy,
            execution_transport=gpu_transport,
        )
        cpu_agent = WorkerAgent(
            cpu_identity, cpu_secret, post_factory(), agent_metrics,
            handler_registry=create_cpu_handler_registry(),
            capability_policy=create_cpu_capability_policy(),
            execution_transport=_FailingTransport(),
        )

        gpu_agent.step()
        cpu_agent.step()

        assert gpu_agent.identity.capabilities == ["embedding", "gpu_compute"]
        assert cpu_agent.identity.capabilities == [
            "classification", "cpu_compute",
        ]
        assert "embedding" not in cpu_agent.identity.capabilities
        assert "gpu_compute" not in cpu_agent.identity.capabilities

        nodes = app.state.node_registry

        for worker_id in (GPU_WORKER_ID, CPU_WORKER_ID):
            node = nodes.get(worker_id, refresh_runtime=False)
            nodes.approve_node(
                worker_id,
                expected_version=node.trust.version,
                approved_by="gpu-handler-admin",
                allowed_data_classes=[
                    DataClassification.PUBLIC,
                    DataClassification.INTERNAL,
                ],
                expires_at=(
                    datetime.now(timezone.utc) + timedelta(hours=1)
                ),
            )

        assert nodes.get(GPU_WORKER_ID, refresh_runtime=False).identity.capabilities == [
            "embedding", "gpu_compute",
        ]

        task = app.state.task_service.submit_task(TaskRequest(
            task_type=EMBEDDING,
            required_capabilities=["embedding", "gpu_compute"],
            payload=embedding_payload(),
        ))
        dispatcher = app.state.execution_dispatcher
        scheduled = dispatcher.schedule_next()

        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        # The CPU-only Worker lacks both required capabilities.
        assert scheduled.selected_node_id == GPU_WORKER_ID

        gpu_agent._heartbeat_ready.set()

        state = gpu_agent.execution_loop.run_once()

        assert state.value == "idle"
        assert gpu_transport.paths == [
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
        assert receipt.worker_id == GPU_WORKER_ID
        assert gpu_agent.execution_loop.pending_result is None

        output = completed.task.result.output
        assert output["dimensions"] == 384
        assert len(output["embeddings"]) == len(BILINGUAL_TEXTS)
        for vector in output["embeddings"]:
            assert len(vector) == 384
            assert all(math.isfinite(value) for value in vector)


def test_gpu_invalid_payload_uses_existing_failure_result_flow(gpu_components):

    client = LoopClient(
        polls=[_make_offer()],
        starts=[
            lambda offer: _make_grant(
                offer,
                task_type=EMBEDDING,
                payload={"schema_version": 1, "texts": []},
            )
        ],
        submissions=[_make_receipt],
    )
    loop = loop_for(
        client,
        gpu_components.registry.executor_for_task_types((EMBEDDING,)),
        ready=lambda: True,
    )

    loop.run_once()

    [(result, _max_attempts)] = client.result_calls

    assert result.success is False
    assert result.error_code == "invalid_task_input"
    assert result.output is None
    assert loop.last_receipt is not None
    assert loop.last_receipt.status.value == "failed"
