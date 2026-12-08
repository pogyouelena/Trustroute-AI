"""Integrated multi-Worker HTTP workflow over the authenticated task API.

This test requires the CUDA PyTorch stack because the GPU embedding Worker and
Handler are real. The Cloud LLM provider is an injected mock so no real API
credits are spent. Run it with the CUDA-enabled Python interpreter.
"""

import math

from datetime import datetime, timedelta, timezone

import pytest

torch = pytest.importorskip(
    "torch", reason="PyTorch is required for the integrated GPU Worker test"
)
pytest.importorskip(
    "transformers", reason="Transformers is required for the GPU Worker test"
)

if not torch.cuda.is_available():
    pytest.skip(
        "A CUDA device is required for the integrated multi-Worker test",
        allow_module_level=True,
    )

from fastapi.testclient import TestClient

from backend.audit.audit_logger import JSONLAuditLogger
from backend.main import create_app
from backend.models.identity import NodeType
from backend.models.task import TaskType
from backend.scheduler.engine import SchedulerEngine
from backend.security.identity import generate_node_secret

from worker.agent import WorkerAgent
from worker.handlers import (
    create_cloud_llm_capability_policy,
    create_cloud_llm_handler_registry,
    create_cpu_capability_policy,
    create_cpu_handler_registry,
    create_gpu_embedding_capability_policy,
    create_gpu_embedding_handler_registry,
)
from worker.transport import HttpResponse
from tests.test_cloud_llm_handler import (
    API_KEY,
    DEFAULT_RESPONSE_TEXT,
    MODEL,
    FakeProvider,
    make_config,
    valid_payload,
)
from tests.test_worker_handler_registry import agent_metrics, make_identity


CPU_WORKER_ID = "integrated-cpu-worker"
GPU_WORKER_ID = "integrated-gpu-worker"
LLM_WORKER_ID = "integrated-cloud-llm-worker"

ADMIN_ID = "integrated-demo-admin"
ADMIN_TOKEN = "integrated-demo-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
TASKS = "/api/v1/tasks"

CLASSIFICATION_PAYLOAD = {
    "schema_version": 1,
    "text": "The service is excellent and reliable.",
}
EMBEDDING_PAYLOAD = {
    "schema_version": 1,
    "texts": [
        "TrustRoute AI distributes trusted computing tasks.",
        "可信计算节点负责执行 AI 推理任务。",
    ],
}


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


def _post(client):
    def post(path, body):
        response = client.post(path, json=body)
        return response.status_code, response.json()
    return post


def _gpu_worker_metrics():
    """Deterministic online GPU metrics for a LOCAL_GPU Worker heartbeat."""

    return {
        "gpu_metrics_available": True,
        "gpu_index": 0,
        "gpu_name": "Test CUDA Device",
        "driver_version": "test",
        "gpu_usage": 5.0,
        "gpu_memory_total_mib": 8151.0,
        "gpu_memory_used_mib": 1024.0,
        "gpu_memory_usage": 12.56,
        "gpu_temperature": 40.0,
        "gpu_error": None,
        "cpu_usage": 10.0,
        "memory_usage": 20.0,
        "latency_ms": 5.0,
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def _approve_trust(client, node_id, *, expected_version=0):
    response = client.post(
        f"/api/trust/nodes/{node_id}/approve",
        json={
            "expected_version": expected_version,
            "allowed_data_classes": ["public", "internal"],
            "expires_at": (
                datetime.now(timezone.utc) + timedelta(hours=1)
            ).isoformat(),
            "reason": "integrated multi-worker demo approval",
        },
        headers=AUTH,
    )
    assert response.status_code == 200, response.text
    return response.json()


def _submit(client, task_type, payload):
    response = client.post(
        TASKS,
        json={"task_type": task_type.value, "payload": payload},
        headers=AUTH,
    )
    assert response.status_code == 201, response.text
    return response.json()


def _scheduler_reasons(app, task_id):
    record = app.state.task_service.get_task(task_id)
    nodes = app.state.node_registry.list_nodes()
    evaluated = SchedulerEngine().evaluate(nodes, record.request)
    return {
        decision.node_id: decision.reason_code
        for decision in evaluated.decisions
    }


def test_three_workers_route_and_complete_their_own_tasks(
    monkeypatch, tmp_path,
):
    secrets = {
        CPU_WORKER_ID: generate_node_secret(),
        GPU_WORKER_ID: generate_node_secret(),
        LLM_WORKER_ID: generate_node_secret(),
    }
    cloud_provider = FakeProvider()

    for name in (
        "TRUSTROUTE_NODE_SECRETS", "WORKER_NODE_SECRET", "LLM_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)

    app = create_app(
        node_secrets=secrets,
        audit_logger=JSONLAuditLogger(
            tmp_path / "audit.jsonl",
            fsync=False,
            env_file=tmp_path / ".env",
            sensitive_values=tuple(secrets.values()) + (ADMIN_TOKEN,),
        ),
        execution_tick_interval=3600.0,
    )

    with TestClient(app) as client:

        cpu_agent = WorkerAgent(
            make_identity(node_id=CPU_WORKER_ID),
            secrets[CPU_WORKER_ID],
            _post(client),
            agent_metrics,
            handler_registry=create_cpu_handler_registry(),
            capability_policy=create_cpu_capability_policy(),
            execution_transport=_LiveTransport(client),
        )
        gpu_agent = WorkerAgent(
            make_identity(
                node_id=GPU_WORKER_ID, node_type=NodeType.LOCAL_GPU,
            ),
            secrets[GPU_WORKER_ID],
            _post(client),
            _gpu_worker_metrics,
            handler_registry=create_gpu_embedding_handler_registry(),
            capability_policy=create_gpu_embedding_capability_policy(),
            execution_transport=_LiveTransport(client),
        )
        llm_agent = WorkerAgent(
            make_identity(
                node_id=LLM_WORKER_ID, node_type=NodeType.CLOUD_LLM,
            ),
            secrets[LLM_WORKER_ID],
            _post(client),
            agent_metrics,
            handler_registry=create_cloud_llm_handler_registry(
                config=make_config(), provider=cloud_provider,
            ),
            capability_policy=create_cloud_llm_capability_policy(),
            execution_transport=_LiveTransport(client),
        )

        for agent in (cpu_agent, gpu_agent, llm_agent):
            agent.step()
            agent._heartbeat_ready.set()

        assert cpu_agent.identity.capabilities == [
            "classification", "cpu_compute",
        ]
        assert gpu_agent.identity.capabilities == [
            "embedding", "gpu_compute",
        ]
        assert llm_agent.identity.capabilities == [
            "cloud_llm", "llm_generation",
        ]

        dispatcher = app.state.execution_dispatcher
        nodes = app.state.node_registry

        # Trust is still pending: no Worker is eligible.
        untrusted = _submit(
            client, TaskType.CLASSIFICATION, CLASSIFICATION_PAYLOAD,
        )
        assert dispatcher.schedule_next().task_id == untrusted["task_id"]
        untrusted_status = client.get(
            f"{TASKS}/{untrusted['task_id']}", headers=AUTH,
        ).json()
        assert untrusted_status["status"] == "rejected"
        assert set(_scheduler_reasons(app, untrusted["task_id"]).values()) == {
            "trust_status_not_trusted",
        }

        # Approve all three through the existing administrative Trust API.
        for worker_id in (CPU_WORKER_ID, GPU_WORKER_ID, LLM_WORKER_ID):
            node = nodes.get(worker_id, refresh_runtime=False)
            approved = _approve_trust(
                client, worker_id, expected_version=node.trust.version,
            )
            assert approved["trust_status"] == "trusted"

        # Runtime offline must not receive assignments either.
        original_clock = nodes._clock
        nodes._clock = lambda: original_clock() + 20.0
        try:
            offline = _submit(
                client, TaskType.CLASSIFICATION, CLASSIFICATION_PAYLOAD,
            )
            assert dispatcher.schedule_next().task_id == offline["task_id"]
            offline_status = client.get(
                f"{TASKS}/{offline['task_id']}", headers=AUTH,
            ).json()
            assert offline_status["status"] == "rejected"
            assert set(
                _scheduler_reasons(app, offline["task_id"]).values()
            ) == {"runtime_status_offline"}
        finally:
            nodes._clock = original_clock

        # Refresh runtime through a new signed heartbeat after the clock probe.
        for agent in (cpu_agent, gpu_agent, llm_agent):
            agent.step()
            agent._heartbeat_ready.set()

        classification = _submit(
            client, TaskType.CLASSIFICATION, CLASSIFICATION_PAYLOAD,
        )
        embedding = _submit(client, TaskType.EMBEDDING, EMBEDDING_PAYLOAD)
        llm = _submit(client, TaskType.LLM_INFERENCE, valid_payload())

        scheduled_classification = dispatcher.schedule_next()
        scheduled_embedding = dispatcher.schedule_next()
        scheduled_llm = dispatcher.schedule_next()

        assert scheduled_classification.task_id == classification["task_id"]
        assert scheduled_classification.selected_node_id == CPU_WORKER_ID
        assert scheduled_embedding.task_id == embedding["task_id"]
        assert scheduled_embedding.selected_node_id == GPU_WORKER_ID
        assert scheduled_llm.task_id == llm["task_id"]
        assert scheduled_llm.selected_node_id == LLM_WORKER_ID

        for agent in (cpu_agent, gpu_agent, llm_agent):
            assert agent.execution_loop.run_once().value == "idle"
            assert agent.execution_loop.pending_result is None

        results = {}

        for label, task in (
            ("classification", classification),
            ("embedding", embedding),
            ("llm", llm),
        ):
            status = client.get(
                f"{TASKS}/{task['task_id']}", headers=AUTH,
            ).json()
            assert status["status"] == "completed", status

            result = client.get(
                f"{TASKS}/{task['task_id']}/result", headers=AUTH,
            )
            assert result.status_code == 200
            results[label] = result.json()
            assert results[label]["receipt"]["status"] == "completed"

            attempt = client.get(
                f"{TASKS}/{task['task_id']}/attempt", headers=AUTH,
            ).json()
            assert attempt["attempt"]["worker_id"] == (
                status["selected_node_id"]
            )
            assert attempt["receipt"]["attempt_id"] == (
                attempt["attempt"]["attempt_id"]
            )

        assert results["classification"]["result"]["output"]["label"] == (
            "positive"
        )

        embedding_output = results["embedding"]["result"]["output"]
        assert embedding_output["dimensions"] == 384
        assert len(embedding_output["embeddings"]) == len(
            EMBEDDING_PAYLOAD["texts"]
        )
        assert all(
            math.isfinite(value)
            for vector in embedding_output["embeddings"]
            for value in vector
        )

        assert results["llm"]["result"]["output"]["text"] == (
            DEFAULT_RESPONSE_TEXT
        )
        assert results["llm"]["result"]["output"]["model"] == MODEL
        assert len(cloud_provider.requests) == 1
        request, _timeout = cloud_provider.requests[0]
        assert request["model"] == MODEL

        # No Worker credential or Cloud LLM key leaks through the task API.
        for response_body in results.values():
            text = str(response_body)
            assert all(secret not in text for secret in secrets.values())
            assert API_KEY not in text
            assert ADMIN_TOKEN not in text
