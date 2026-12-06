
import pytest
from pydantic import ValidationError

from backend.models import (
    NodeIdentity,
    NodeType,
    ComputeNode,
    TrustStatus,
    RuntimeStatus
)


def create_test_node():

    return ComputeNode(
        identity=NodeIdentity(
            node_id="LOCAL-GPU-01",
            name="Local NVIDIA GPU",
            node_type=NodeType.LOCAL_GPU,
            endpoint="http://127.0.0.1:8001",
            capabilities=[
                "gpu_compute",
                "embedding"
            ]
        )
    )


def test_default_states():

    node = create_test_node()

    assert node.trust.status == TrustStatus.PENDING

    assert node.runtime.status == RuntimeStatus.OFFLINE


def test_offline_does_not_change_trust():

    node = create_test_node()

    node.trust.status = TrustStatus.TRUSTED

    node.runtime.status = RuntimeStatus.OFFLINE

    assert node.trust.status == TrustStatus.TRUSTED


def test_busy_does_not_change_trust():

    node = create_test_node()

    node.trust.status = TrustStatus.TRUSTED

    node.runtime.gpu_usage = 96

    node.runtime.status = RuntimeStatus.BUSY

    assert node.trust.status == TrustStatus.TRUSTED


def test_revocation_does_not_change_runtime():

    node = create_test_node()

    node.runtime.status = RuntimeStatus.ONLINE

    node.trust.status = TrustStatus.REVOKED

    assert node.runtime.status == RuntimeStatus.ONLINE


def test_reconnection_does_not_restore_trust():

    node = create_test_node()

    node.trust.status = TrustStatus.REVOKED

    node.runtime.status = RuntimeStatus.OFFLINE

    node.runtime.status = RuntimeStatus.ONLINE

    assert node.trust.status == TrustStatus.REVOKED


def test_gpu_usage_validation():

    node = create_test_node()

    with pytest.raises(ValidationError):

        node.runtime.gpu_usage = 120
