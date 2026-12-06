
import pytest

from backend.security.identity import (
    IdentityAuthenticator,
    create_signature,
    generate_node_secret
)


NODE_ID = "LOCAL-GPU-01"


@pytest.fixture
def credentials():

    secret = generate_node_secret()

    authenticator = IdentityAuthenticator(
        node_secrets={
            NODE_ID: secret
        }
    )

    return authenticator, secret


def test_valid_identity(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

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


def test_invalid_secret(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        "incorrect-secret"
    )

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is False


def test_unknown_node(credentials):

    authenticator, secret = credentials

    with pytest.raises(ValueError):

        authenticator.issue_challenge(
            "UNKNOWN-NODE"
        )


def test_replay_attack(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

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

    # Reuse the same authentication message
    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is False


def test_node_impersonation(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    assert authenticator.verify(
        "FAKE-NODE-01",
        challenge.nonce,
        signature
    ) is False


def test_expired_challenge():

    current_time = [100.0]

    secret = generate_node_secret()

    authenticator = IdentityAuthenticator(
        node_secrets={NODE_ID: secret},
        challenge_ttl=30,
        clock=lambda: current_time[0]
    )

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    current_time[0] += 31

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is False
