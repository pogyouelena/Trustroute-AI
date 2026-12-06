
import pytest

from datetime import datetime, timezone

from pydantic import ValidationError

from backend.models.runtime_state import ResourceSnapshot

from backend.security.identity import (
    IdentityAuthenticator,
    generate_node_secret
)

from backend.monitoring.heartbeat import (
    create_heartbeat,
    verify_heartbeat
)


NODE_ID = "LOCAL-GPU-01"


@pytest.fixture
def setup():

    secret = generate_node_secret()

    authenticator = IdentityAuthenticator(
        node_secrets={NODE_ID: secret}
    )

    metrics = ResourceSnapshot(
        cpu_usage=12.1,
        cpu_count=18,
        memory_usage=69.0,
        memory_total_gb=23.68,
        memory_available_gb=7.35,
        gpu_metrics_available=True,
        gpu_index=0,
        gpu_name="Test GPU",
        gpu_usage=8.0,
        gpu_memory_total_mib=8151,
        gpu_memory_used_mib=2251,
        gpu_memory_usage=27.62,
        gpu_temperature=46,
        collected_at=datetime.now(timezone.utc)
    )

    return authenticator, secret, metrics


def signed_heartbeat(setup):

    authenticator, secret, metrics = setup

    challenge = authenticator.issue_challenge(
        NODE_ID,
        purpose="heartbeat"
    )

    return create_heartbeat(
        node_id=NODE_ID,
        nonce=challenge.nonce,
        secret=secret,
        metrics=metrics
    )


def test_available_gpu_memory(setup):

    _, _, metrics = setup

    assert metrics.gpu_memory_available_gib == (
        pytest.approx(5900 / 1024)
    )


def test_invalid_metrics(setup):

    _, _, metrics = setup

    with pytest.raises(ValidationError):

        metrics.gpu_usage = 120


def test_metrics_cannot_set_trust(setup):

    _, _, metrics = setup

    payload = metrics.model_dump()

    payload["trust"] = "trusted"

    with pytest.raises(ValidationError):

        ResourceSnapshot.model_validate(payload)


def test_valid_heartbeat(setup):

    authenticator, _, _ = setup

    heartbeat = signed_heartbeat(setup)

    assert verify_heartbeat(
        heartbeat,
        authenticator
    ) is True


def test_tampered_heartbeat(setup):

    authenticator, _, _ = setup

    heartbeat = signed_heartbeat(setup)

    heartbeat.metrics.gpu_usage = 99

    assert verify_heartbeat(
        heartbeat,
        authenticator
    ) is False


def test_heartbeat_replay(setup):

    authenticator, _, _ = setup

    heartbeat = signed_heartbeat(setup)

    assert verify_heartbeat(
        heartbeat,
        authenticator
    ) is True

    assert verify_heartbeat(
        heartbeat,
        authenticator
    ) is False


def test_wrong_challenge_purpose(setup):

    authenticator, secret, metrics = setup

    challenge = authenticator.issue_challenge(
        NODE_ID,
        purpose="register"
    )

    heartbeat = create_heartbeat(
        node_id=NODE_ID,
        nonce=challenge.nonce,
        secret=secret,
        metrics=metrics
    )

    assert verify_heartbeat(
        heartbeat,
        authenticator
    ) is False


def test_expired_heartbeat(setup):

    _, secret, metrics = setup

    clock = [100.0]

    authenticator = IdentityAuthenticator(
        node_secrets={NODE_ID: secret},
        challenge_ttl=30,
        clock=lambda: clock[0]
    )

    challenge = authenticator.issue_challenge(
        NODE_ID,
        purpose="heartbeat"
    )

    heartbeat = create_heartbeat(
        node_id=NODE_ID,
        nonce=challenge.nonce,
        secret=secret,
        metrics=metrics
    )

    clock[0] += 31

    assert verify_heartbeat(
        heartbeat,
        authenticator
    ) is False
