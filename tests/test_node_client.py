
import pytest

from fastapi.testclient import TestClient

from backend.main import create_app

from backend.security.identity import (
    generate_node_secret
)

from scripts.register_node import (
    NODE_ID,
    RegistrationError,
    create_local_identity,
    register_node
)


@pytest.fixture
def client_setup():

    secret = generate_node_secret()

    app = create_app(
        node_secrets={
            NODE_ID: secret
        }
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

        yield client, secret, post


def test_client_registration_success(client_setup):

    client, secret, post = client_setup

    result = register_node(
        create_local_identity(),
        secret,
        post=post
    )

    assert result["identity"]["node_id"] == NODE_ID

    assert result["trust"]["status"] == "pending"

    assert result["runtime"]["status"] == "offline"

    response = client.get("/api/v1/nodes")

    assert len(response.json()) == 1


def test_client_wrong_secret(client_setup):

    client, secret, post = client_setup

    with pytest.raises(
        RegistrationError,
        match="HTTP 401"
    ):

        register_node(
            create_local_identity(),
            "wrong-secret",
            post=post
        )

    assert client.get(
        "/api/v1/nodes"
    ).json() == []


def test_client_duplicate_registration(client_setup):

    client, secret, post = client_setup

    register_node(
        create_local_identity(),
        secret,
        post=post
    )

    with pytest.raises(
        RegistrationError,
        match="HTTP 409"
    ):

        register_node(
            create_local_identity(),
            secret,
            post=post
        )

    assert len(
        client.get("/api/v1/nodes").json()
    ) == 1


def test_client_invalid_challenge():

    secret = generate_node_secret()

    def fake_post(path, payload):

        assert path == "/api/v1/nodes/challenge"

        return 200, {
            "node_id": "WRONG-NODE",
            "nonce": "a" * 64,
            "purpose": "register"
        }

    with pytest.raises(
        RegistrationError,
        match="Invalid registration challenge"
    ):

        register_node(
            create_local_identity(),
            secret,
            post=fake_post
        )
