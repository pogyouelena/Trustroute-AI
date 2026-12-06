
import json
import pytest

from backend.core.config import SECRET_CONFIG_KEY, load_node_secrets

from backend.main import create_app

from backend.security.identity import (
    generate_node_secret,
    create_signature
)


NODE_ID = "LOCAL-GPU-01"
OTHER_NODE_ID = "EDGE-GPU-02"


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


@pytest.mark.parametrize("source", ["file", "environment"])
def test_rejects_shared_effective_node_secret(tmp_path, source):
    secret = generate_node_secret()
    repeated = json.dumps({NODE_ID: secret, OTHER_NODE_ID: secret})
    env_file = tmp_path / ".env"
    environ = {}
    if source == "file":
        env_file.write_text(f"{SECRET_CONFIG_KEY}={repeated}", encoding="utf-8")
    else:
        environ[SECRET_CONFIG_KEY] = repeated

    with pytest.raises(ValueError, match=r"^Worker secrets must be unique per node$"):
        load_node_secrets(env_file=env_file, environ=environ)


def test_unique_environment_override_ignores_shared_file_secret(tmp_path):
    shared_secret = generate_node_secret()
    repeated = json.dumps({NODE_ID: shared_secret, OTHER_NODE_ID: shared_secret})
    env_file = tmp_path / ".env"
    env_file.write_text(f"{SECRET_CONFIG_KEY}={repeated}", encoding="utf-8")
    distinct = {NODE_ID: generate_node_secret(), OTHER_NODE_ID: generate_node_secret()}

    assert load_node_secrets(
        env_file=env_file,
        environ={SECRET_CONFIG_KEY: json.dumps(distinct)},
    ) == distinct


def test_controller_rejects_injected_shared_node_secret():
    secret = generate_node_secret()

    with pytest.raises(ValueError, match=r"^Worker secrets must be unique per node$"):
        create_app(node_secrets={NODE_ID: secret, OTHER_NODE_ID: secret})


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
