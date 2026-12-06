
import pytest

from fastapi.testclient import TestClient

from backend.main import create_app

from backend.models.identity import NodeIdentity

from backend.security.identity import (
    create_signature,
    generate_node_secret,
    registration_digest
)


NODE_ID = "LOCAL-GPU-01"

TEST_SECRET = generate_node_secret()


@pytest.fixture
def client():

    app = create_app(
        node_secrets={
            NODE_ID: TEST_SECRET
        }
    )

    with TestClient(app) as test_client:
        yield test_client


def sample_node():

    return {
        "node_id": NODE_ID,
        "name": "Local NVIDIA GPU",
        "node_type": "local_gpu",
        "endpoint": "http://127.0.0.1:8001",
        "capabilities": [
            "gpu_compute",
            "embedding"
        ]
    }


def signed_payload(
    client,
    signing_secret=TEST_SECRET
):

    identity = sample_node()

    response = client.post(
        "/api/v1/nodes/challenge",
        json={"node_id": NODE_ID}
    )

    assert response.status_code == 200

    nonce = response.json()["nonce"]

    digest = registration_digest(
        NodeIdentity(**identity)
    )

    signature = create_signature(
        node_id=NODE_ID,
        nonce=nonce,
        secret=signing_secret,
        purpose="register",
        payload_digest=digest
    )

    return {
        "identity": identity,
        "nonce": nonce,
        "signature": signature
    }


# ======================================
# Original API tests
# ======================================

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_register_node(client):

    response = client.post(
        "/api/v1/nodes",
        json=signed_payload(client)
    )

    assert response.status_code == 201

    data = response.json()

    assert data["trust"]["status"] == "pending"
    assert data["runtime"]["status"] == "offline"


def test_list_nodes(client):

    registered = client.post(
        "/api/v1/nodes",
        json=signed_payload(client)
    )

    assert registered.status_code == 201

    response = client.get("/api/v1/nodes")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_node(client):

    registered = client.post(
        "/api/v1/nodes",
        json=signed_payload(client)
    )

    assert registered.status_code == 201

    response = client.get(
        f"/api/v1/nodes/{NODE_ID}"
    )

    assert response.status_code == 200

    assert (
        response.json()["identity"]["node_id"]
        == NODE_ID
    )


def test_duplicate_node(client):

    first = client.post(
        "/api/v1/nodes",
        json=signed_payload(client)
    )

    assert first.status_code == 201

    second = client.post(
        "/api/v1/nodes",
        json=signed_payload(client)
    )

    assert second.status_code == 409


def test_node_not_found(client):

    response = client.get(
        "/api/v1/nodes/UNKNOWN-NODE"
    )

    assert response.status_code == 404


def test_registration_cannot_set_trust(client):

    payload = signed_payload(client)

    payload["identity"]["trust"] = {
        "status": "trusted"
    }

    response = client.post(
        "/api/v1/nodes",
        json=payload
    )

    assert response.status_code == 422


# ======================================
# New security tests
# ======================================

def test_registration_without_authentication(client):

    response = client.post(
        "/api/v1/nodes",
        json=sample_node()
    )

    assert response.status_code == 422

    assert client.get(
        "/api/v1/nodes"
    ).json() == []


def test_registration_with_wrong_secret(client):

    payload = signed_payload(
        client,
        signing_secret="incorrect-secret"
    )

    response = client.post(
        "/api/v1/nodes",
        json=payload
    )

    assert response.status_code == 401

    assert client.get(
        "/api/v1/nodes"
    ).json() == []


def test_registration_tampered_endpoint(client):

    payload = signed_payload(client)

    # Modify registration data after signing
    payload["identity"]["endpoint"] = (
        "http://127.0.0.1:9999"
    )

    response = client.post(
        "/api/v1/nodes",
        json=payload
    )

    assert response.status_code == 401

    assert client.get(
        "/api/v1/nodes"
    ).json() == []


def test_registration_replay(client):

    payload = signed_payload(client)

    first = client.post(
        "/api/v1/nodes",
        json=payload
    )

    assert first.status_code == 201

    # Reuse the same nonce and signature
    second = client.post(
        "/api/v1/nodes",
        json=payload
    )

    assert second.status_code == 401

    assert len(
        client.get("/api/v1/nodes").json()
    ) == 1


def test_unknown_node_challenge(client):

    response = client.post(
        "/api/v1/nodes/challenge",
        json={"node_id": "UNKNOWN-NODE"}
    )

    assert response.status_code == 401


def test_registration_wrong_challenge_purpose(client):

    authenticator = (
        client.app.state.identity_authenticator
    )

    # Issue a normal identity challenge,
    # not a registration challenge.
    challenge = authenticator.issue_challenge(
        NODE_ID,
        purpose="identity"
    )

    identity = sample_node()

    digest = registration_digest(
        NodeIdentity(**identity)
    )

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        TEST_SECRET,
        purpose="register",
        payload_digest=digest
    )

    response = client.post(
        "/api/v1/nodes",
        json={
            "identity": identity,
            "nonce": challenge.nonce,
            "signature": signature
        }
    )

    assert response.status_code == 401


def test_registration_cannot_set_runtime(client):

    payload = signed_payload(client)

    payload["identity"]["runtime"] = {
        "status": "online",
        "gpu_usage": 0
    }

    response = client.post(
        "/api/v1/nodes",
        json=payload
    )

    assert response.status_code == 422
