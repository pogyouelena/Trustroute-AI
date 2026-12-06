
from datetime import datetime, timezone

import pytest

from fastapi.testclient import TestClient

from backend.main import create_app

from backend.nodes.registry import NodeRegistry

from backend.models.runtime_state import ResourceSnapshot

from backend.security.identity import generate_node_secret

from backend.monitoring.heartbeat import create_heartbeat

from scripts.register_node import (
    create_local_identity,
    register_node
)


NODE_ID = "LOCAL-GPU-01"


@pytest.fixture
def setup():

    secret = generate_node_secret()

    clock = [100.0]

    app = create_app(
        node_secrets={NODE_ID: secret}
    )

    app.state.node_registry = NodeRegistry(
        heartbeat_timeout=15,
        clock=lambda: clock[0]
    )

    with TestClient(app) as client:

        def post(path, payload):

            response = client.post(
                path,
                json=payload
            )

            return (
                response.status_code,
                response.json()
            )

        register_node(
            create_local_identity(),
            secret,
            post=post
        )

        yield client, secret, clock


def sample_metrics(gpu_usage=8.0):

    return ResourceSnapshot(
        cpu_usage=12.1,
        cpu_count=18,
        memory_usage=69.0,
        memory_total_gb=23.68,
        memory_available_gb=7.35,
        gpu_metrics_available=True,
        gpu_index=0,
        gpu_name="Test NVIDIA GPU",
        gpu_usage=gpu_usage,
        gpu_memory_total_mib=8151,
        gpu_memory_used_mib=2251,
        gpu_memory_usage=27.62,
        gpu_temperature=46,
        collected_at=datetime.now(timezone.utc)
    )


def signed_payload(client, secret, metrics):

    response = client.post(
        "/api/v1/runtime/challenge",
        json={"node_id": NODE_ID}
    )

    assert response.status_code == 200

    nonce = response.json()["nonce"]

    heartbeat = create_heartbeat(
        node_id=NODE_ID,
        nonce=nonce,
        secret=secret,
        metrics=metrics
    )

    return heartbeat.model_dump(mode="json")


def send_heartbeat(client, secret, metrics):

    return client.post(
        "/api/v1/runtime/heartbeat",
        json=signed_payload(
            client,
            secret,
            metrics
        )
    )


def get_node(client):

    return client.get(
        f"/api/v1/nodes/{NODE_ID}"
    ).json()


def test_runtime_online(setup):

    client, secret, _ = setup

    previous_trust = get_node(client)["trust"]

    response = send_heartbeat(
        client,
        secret,
        sample_metrics()
    )

    assert response.status_code == 200

    node = response.json()

    assert node["runtime"]["status"] == "online"

    assert node["runtime"]["gpu_usage"] == 8.0

    assert node["runtime"]["last_heartbeat"] is not None

    assert node["trust"] == previous_trust


def test_tampered_heartbeat_rejected(setup):

    client, secret, _ = setup

    payload = signed_payload(
        client,
        secret,
        sample_metrics()
    )

    payload["metrics"]["gpu_usage"] = 99

    response = client.post(
        "/api/v1/runtime/heartbeat",
        json=payload
    )

    assert response.status_code == 401

    assert get_node(client)["runtime"]["status"] == (
        "offline"
    )


def test_heartbeat_replay_rejected(setup):

    client, secret, clock = setup

    payload = signed_payload(
        client,
        secret,
        sample_metrics()
    )

    first = client.post(
        "/api/v1/runtime/heartbeat",
        json=payload
    )

    assert first.status_code == 200

    last_heartbeat = first.json()["runtime"][
        "last_heartbeat"
    ]

    clock[0] += 5

    second = client.post(
        "/api/v1/runtime/heartbeat",
        json=payload
    )

    assert second.status_code == 401

    assert get_node(client)["runtime"][
        "last_heartbeat"
    ] == last_heartbeat


def test_unknown_node_challenge(setup):

    client, _, _ = setup

    response = client.post(
        "/api/v1/runtime/challenge",
        json={"node_id": "UNKNOWN-NODE"}
    )

    assert response.status_code == 401


def test_busy_and_recovery(setup):

    client, secret, _ = setup

    for usage, expected in [
        (95, "busy"),
        (85, "busy"),
        (75, "online")
    ]:

        response = send_heartbeat(
            client,
            secret,
            sample_metrics(usage)
        )

        assert response.status_code == 200

        assert response.json()["runtime"][
            "status"
        ] == expected


def test_timeout_and_reconnection(setup):

    client, secret, clock = setup

    send_heartbeat(
        client,
        secret,
        sample_metrics()
    )

    original_trust = get_node(client)["trust"]

    # Simulate 16 seconds without heartbeat
    clock[0] += 16

    offline_node = get_node(client)

    assert offline_node["runtime"]["status"] == (
        "offline"
    )

    assert offline_node["trust"] == original_trust

    # Receive a fresh authenticated heartbeat
    response = send_heartbeat(
        client,
        secret,
        sample_metrics()
    )

    assert response.status_code == 200

    assert response.json()["runtime"][
        "status"
    ] == "online"

    assert response.json()["trust"] == original_trust


def test_gpu_monitoring_failure(setup):

    client, secret, _ = setup

    metrics = sample_metrics()

    metrics.gpu_metrics_available = False

    metrics.gpu_usage = None

    response = send_heartbeat(
        client,
        secret,
        metrics
    )

    assert response.status_code == 200

    assert response.json()["runtime"][
        "status"
    ] == "degraded"


def test_heartbeat_cannot_set_trust(setup):

    client, secret, _ = setup

    payload = signed_payload(
        client,
        secret,
        sample_metrics()
    )

    payload["trust"] = {
        "status": "trusted"
    }

    response = client.post(
        "/api/v1/runtime/heartbeat",
        json=payload
    )

    assert response.status_code == 422

    assert get_node(client)["trust"]["status"] == (
        "pending"
    )
