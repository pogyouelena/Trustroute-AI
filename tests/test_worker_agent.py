
from datetime import datetime, timezone

import pytest

from fastapi.testclient import TestClient

from backend.main import create_app

from backend.security.identity import generate_node_secret

from scripts.register_node import create_local_identity

from worker.agent import (
    WorkerAgent,
    HTTPStatusError,
    IdentityMismatch
)

from worker.config import load_worker_config

from worker.transport import HttpTransport


NODE_ID = "LOCAL-GPU-01"


@pytest.fixture
def setup():

    secret = generate_node_secret()

    app = create_app(
        node_secrets={NODE_ID: secret}
    )

    with TestClient(app) as client:

        yield client, secret


def sample_metrics():

    return {
        "cpu_usage": 12.1,
        "cpu_count": 18,
        "memory_usage": 69.0,
        "gpu_metrics_available": True,
        "gpu_name": "Test NVIDIA GPU",
        "gpu_usage": 8.0,
        "gpu_memory_total_mib": 8151,
        "gpu_memory_used_mib": 2251,
        "gpu_temperature": 46,
        "collected_at": datetime.now(
            timezone.utc
        ).isoformat()
    }


def api_post(client, path, payload):

    response = client.post(
        path,
        json=payload
    )

    return (
        response.status_code,
        response.json()
    )


def make_agent(secret, post, **kwargs):

    return WorkerAgent(
        identity=kwargs.pop(
            "identity",
            create_local_identity()
        ),
        secret=secret,
        post=post,
        collect=sample_metrics,
        **kwargs
    )


# ======================================
# Test 1: Registration and signed RTT
# ======================================

def test_worker_registers_and_sends_latency(setup):

    client, secret = setup

    clock = [100.0]

    def post(path, payload):

        if path == "/api/v1/runtime/challenge":
            clock[0] += 0.012

        return api_post(
            client,
            path,
            payload
        )

    agent = make_agent(
        secret,
        post,
        clock=lambda: clock[0]
    )

    node = agent.step()

    assert node.runtime.status.value == "online"

    assert node.trust.status.value == "pending"

    assert node.runtime.latency_ms == pytest.approx(12.0)


# ======================================
# Test 2: Controller restart
# ======================================

def test_worker_recovers_after_controller_restart(setup):

    client, secret = setup

    current = [client]

    def post(path, payload):

        return api_post(
            current[0],
            path,
            payload
        )

    agent = make_agent(secret, post)

    agent.step()

    new_app = create_app(
        node_secrets={NODE_ID: secret}
    )

    with TestClient(new_app) as new_client:

        current[0] = new_client

        with pytest.raises(HTTPStatusError):

            agent.step()

        assert agent.registered is False

        node = agent.step()

        assert node.runtime.status.value == "online"


# ======================================
# Test 3: Connection lost and restored
# ======================================

def test_worker_connection_recovery(setup):

    client, secret = setup

    connected = [True]

    def post(path, payload):

        if not connected[0]:
            raise OSError("Connection lost")

        return api_post(
            client,
            path,
            payload
        )

    agent = make_agent(secret, post)

    agent.step()

    connected[0] = False

    with pytest.raises(OSError):

        agent.step()

    assert agent.registered is False

    connected[0] = True

    node = agent.step()

    assert node.runtime.status.value == "online"

    assert len(
        client.get("/api/v1/nodes").json()
    ) == 1


# ======================================
# Test 4: Wrong secret
# ======================================

def test_worker_wrong_secret(setup):

    client, _ = setup

    agent = make_agent(
        "incorrect-secret",
        lambda path, payload: api_post(
            client,
            path,
            payload
        )
    )

    with pytest.raises(HTTPStatusError) as error:

        agent.step()

    assert error.value.status == 401

    assert client.get(
        "/api/v1/nodes"
    ).json() == []


# ======================================
# Test 5: Conflicting node identity
# ======================================

def test_worker_identity_mismatch(setup):

    client, secret = setup

    def post(path, payload):

        return api_post(
            client,
            path,
            payload
        )

    original = make_agent(secret, post)

    original.step()

    changed_identity = create_local_identity().model_copy(
        update={"name": "Different Worker"}
    )

    changed = make_agent(
        secret,
        post,
        identity=changed_identity
    )

    with pytest.raises(IdentityMismatch):

        changed.step()


# ======================================
# Test 6: Exponential backoff
# ======================================

def test_worker_backoff_resets(setup, monkeypatch):

    client, secret = setup

    delays = []

    agent = make_agent(
        secret,
        lambda path, payload: api_post(
            client,
            path,
            payload
        ),
        clock=lambda: 100.0,
        sleep=delays.append
    )

    successful_node = agent.step()

    events = iter([
        OSError(),
        OSError(),
        successful_node,
        OSError(),
        KeyboardInterrupt()
    ])

    def fake_step():

        event = next(events)

        if isinstance(event, BaseException):
            raise event

        return event

    monkeypatch.setattr(
        agent,
        "step",
        fake_step
    )

    with pytest.raises(KeyboardInterrupt):

        agent.run_forever()

    assert delays == [
        1, 2, 5.0, 1
    ]


# ======================================
# Test 7: Latency integrity
# ======================================

def test_signed_latency_tampering(setup):

    client, secret = setup

    def post(path, payload):

        if path == "/api/v1/runtime/heartbeat":

            payload["metrics"]["latency_ms"] += 100

        return api_post(
            client,
            path,
            payload
        )

    agent = make_agent(secret, post)

    with pytest.raises(HTTPStatusError) as error:

        agent.step()

    assert error.value.status == 401


# ======================================
# Test 8: Independent configuration
# ======================================

def test_worker_config(tmp_path):

    secret = generate_node_secret()

    config_file = tmp_path / ".env.worker"

    config_file.write_text(
        "\n".join([
            "WORKER_NODE_ID=EDGE-CPU-01",
            "WORKER_NODE_NAME=Edge CPU",
            "WORKER_NODE_TYPE=edge_worker",
            "WORKER_CONTROLLER_URL=http://127.0.0.1:8000",
            "WORKER_ENDPOINT=http://127.0.0.1:8001",
            f"WORKER_NODE_SECRET={secret}",
            "WORKER_GPU_INDEX=0",
            "WORKER_HEARTBEAT_INTERVAL=5",
            "WORKER_HTTP_TIMEOUT=5"
        ]),
        encoding="utf-8"
    )

    config = load_worker_config(
        config_file
    )

    assert config.identity.node_id == "EDGE-CPU-01"

    assert "cpu_compute" in (
        config.identity.capabilities
    )

    assert config.secret == secret

    assert secret not in repr(config)


def test_cloud_llm_worker_config(tmp_path):

    secret = generate_node_secret()

    config_file = tmp_path / ".env.worker.cloud-llm"

    config_file.write_text(
        "\n".join([
            "WORKER_NODE_ID=CLOUD-LLM-01",
            "WORKER_NODE_NAME=Cloud LLM",
            "WORKER_NODE_TYPE=cloud_llm",
            "WORKER_CONTROLLER_URL=https://controller.example.com",
            "WORKER_ENDPOINT=https://cloud-llm-01.example.com",
            f"WORKER_NODE_SECRET={secret}",
            "WORKER_GPU_INDEX=0",
            "WORKER_HEARTBEAT_INTERVAL=5",
            "WORKER_HTTP_TIMEOUT=5"
        ]),
        encoding="utf-8"
    )

    config = load_worker_config(config_file)

    assert config.identity.node_id == "CLOUD-LLM-01"

    assert config.identity.node_type.value == "cloud_llm"

    assert set(config.identity.capabilities) == {
        "cloud_llm",
        "llm_generation",
    }

    assert secret not in repr(config)


# ======================================
# Test 9: Transport security
# ======================================

def test_remote_plain_http_rejected():

    with pytest.raises(ValueError):

        HttpTransport(
            "http://192.168.1.100:8000"
        )

    transport = HttpTransport(
        "https://controller.example.com"
    )

    assert transport.scheme == "https"

    assert transport.port == 443
