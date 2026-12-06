
import json
import pytest

from backend.core.config import load_node_secrets

from backend.main import create_app

from backend.security.identity import (
    generate_node_secret,
    create_signature
)


NODE_ID = "LOCAL-GPU-01"


def test_missing_config(tmp_path):

    env_file = tmp_path / ".env"

    result = load_node_secrets(
        env_file=env_file,
        environ={}
    )

    assert result == {}


def test_load_valid_node_secret(tmp_path):

    secret = generate_node_secret()

    env_file = tmp_path / ".env"

    env_file.write_text(
        "TRUSTROUTE_NODE_SECRETS="
        + json.dumps({NODE_ID: secret}),
        encoding="utf-8"
    )

    result = load_node_secrets(
        env_file=env_file,
        environ={}
    )

    assert result[NODE_ID] == secret


def test_environment_override(tmp_path):

    file_secret = generate_node_secret()
    env_secret = generate_node_secret()

    env_file = tmp_path / ".env"

    env_file.write_text(
        "TRUSTROUTE_NODE_SECRETS="
        + json.dumps({NODE_ID: file_secret}),
        encoding="utf-8"
    )

    result = load_node_secrets(
        env_file=env_file,
        environ={
            "TRUSTROUTE_NODE_SECRETS":
                json.dumps({NODE_ID: env_secret})
        }
    )

    assert result[NODE_ID] == env_secret


def test_invalid_secret(tmp_path):

    with pytest.raises(ValueError):

        load_node_secrets(
            env_file=tmp_path / ".env",
            environ={
                "TRUSTROUTE_NODE_SECRETS":
                    json.dumps({
                        NODE_ID: "weak-secret"
                    })
            }
        )


def test_controller_authenticator():

    secret = generate_node_secret()

    app = create_app(
        node_secrets={
            NODE_ID: secret
        }
    )

    authenticator = app.state.identity_authenticator

    challenge = authenticator.issue_challenge(
        NODE_ID
    )

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is True


def test_controller_without_credentials():

    app = create_app(node_secrets={})

    authenticator = app.state.identity_authenticator

    with pytest.raises(ValueError):

        authenticator.issue_challenge(
            NODE_ID
        )
