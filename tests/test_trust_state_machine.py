
from datetime import datetime, timezone, timedelta

import pytest

from backend.models.trust_state import (
    NodeTrust,
    TrustStatus,
    DataClassification
)

from backend.models.node import ComputeNode

from backend.security.trust_manager import (
    TrustManager,
    TrustTransitionError
)

from scripts.register_node import create_local_identity


NOW = datetime(
    2026, 12, 6, 12, 0,
    tzinfo=timezone.utc
)

manager = TrustManager()


def future_expiry():

    return NOW + timedelta(hours=24)


def make_trusted():

    return manager.approve(
        NodeTrust(),
        approved_by="admin_01",
        allowed_data_classes=[
            DataClassification.PUBLIC,
            DataClassification.INTERNAL
        ],
        expires_at=future_expiry(),
        now=NOW
    )


# =====================================
# Test 1: Default State
# =====================================

def test_new_node_starts_pending():

    trust = NodeTrust()

    assert trust.status == TrustStatus.PENDING

    assert trust.allowed_data_classes == []

    assert trust.version == 0


# =====================================
# Test 2: Approve
# =====================================

def test_approve_pending_with_scoped_access():

    trust = NodeTrust()

    approved = manager.approve(
        trust,
        approved_by="admin_01",
        allowed_data_classes=[
            "public",
            "internal"
        ],
        expires_at=future_expiry(),
        now=NOW
    )

    assert approved.status == TrustStatus.TRUSTED

    assert approved.verified_by == "admin_01"

    assert approved.verified_at == NOW

    assert approved.expires_at == future_expiry()

    assert approved.allowed_data_classes == [
        DataClassification.PUBLIC,
        DataClassification.INTERNAL
    ]

    assert approved.version == 1

    # Original object remains unchanged
    assert trust.status == TrustStatus.PENDING


# =====================================
# Test 3: Empty Permission Rejected
# =====================================

def test_approve_requires_data_class():

    with pytest.raises(TrustTransitionError):

        manager.approve(
            NodeTrust(),
            approved_by="admin_01",
            allowed_data_classes=[],
            expires_at=future_expiry(),
            now=NOW
        )


# =====================================
# Test 4: Expired Authorization
# =====================================

def test_approve_rejects_expired_expiry():

    with pytest.raises(TrustTransitionError):

        manager.approve(
            NodeTrust(),
            approved_by="admin_01",
            allowed_data_classes=["public"],
            expires_at=NOW - timedelta(hours=1),
            now=NOW
        )


# =====================================
# Test 5: Naive Datetime
# =====================================

def test_approve_rejects_naive_expiry():

    naive_expiry = datetime(
        2026, 12, 7, 12, 0
    )

    with pytest.raises(TrustTransitionError):

        manager.approve(
            NodeTrust(),
            approved_by="admin_01",
            allowed_data_classes=["public"],
            expires_at=naive_expiry,
            now=NOW
        )


# =====================================
# Test 6: Reject
# =====================================

def test_reject_pending_node():

    rejected = manager.reject(
        NodeTrust(),
        rejected_by="admin_01",
        reason="Identity verification failed",
        now=NOW
    )

    assert rejected.status == TrustStatus.UNTRUSTED

    assert rejected.allowed_data_classes == []

    assert rejected.updated_by == "admin_01"

    assert rejected.reason == "Identity verification failed"

    assert rejected.version == 1


# =====================================
# Test 7: Re-review
# =====================================

def test_untrusted_can_request_review():

    rejected = manager.reject(
        NodeTrust(),
        rejected_by="admin_01",
        reason="Initial verification failed",
        now=NOW
    )

    pending = manager.request_review(
        rejected,
        requested_by="admin_02",
        reason="New verification submitted",
        now=NOW + timedelta(hours=1)
    )

    assert pending.status == TrustStatus.PENDING

    assert pending.allowed_data_classes == []

    assert pending.version == 2

    assert pending.updated_by == "admin_02"


# =====================================
# Test 8: Revoke
# =====================================

def test_revoke_trusted_node():

    trusted = make_trusted()

    revoked = manager.revoke(
        trusted,
        revoked_by="admin_02",
        reason="Security violation detected",
        now=NOW + timedelta(hours=2)
    )

    assert revoked.status == TrustStatus.REVOKED

    assert revoked.revoked_by == "admin_02"

    assert revoked.revoked_at == NOW + timedelta(hours=2)

    assert revoked.verified_by == "admin_01"

    # Preserve previous scope for audit
    assert revoked.allowed_data_classes == (
        trusted.allowed_data_classes
    )

    assert revoked.version == 2


# =====================================
# Test 9: Revoked Is Terminal
# =====================================

def test_revoked_node_cannot_be_reapproved():

    revoked = manager.revoke(
        make_trusted(),
        revoked_by="admin_02",
        reason="Security violation",
        now=NOW
    )

    with pytest.raises(TrustTransitionError):

        manager.approve(
            revoked,
            approved_by="admin_03",
            allowed_data_classes=["public"],
            expires_at=future_expiry(),
            now=NOW
        )

    with pytest.raises(TrustTransitionError):

        manager.request_review(
            revoked,
            requested_by="admin_03",
            now=NOW
        )


# =====================================
# Test 10: Invalid Transition
# =====================================

def test_already_trusted_node_cannot_be_approved_again():

    trusted = make_trusted()

    with pytest.raises(TrustTransitionError):

        manager.approve(
            trusted,
            approved_by="admin_02",
            allowed_data_classes=["public"],
            expires_at=future_expiry(),
            now=NOW
        )


# =====================================
# Test 11: Invalid Classification
# =====================================

def test_unknown_data_class_rejected():

    with pytest.raises(TrustTransitionError):

        manager.approve(
            NodeTrust(),
            approved_by="admin_01",
            allowed_data_classes=["top_secret"],
            expires_at=future_expiry(),
            now=NOW
        )


# =====================================
# Test 12: Runtime Independence
# =====================================

def test_trust_transition_does_not_change_runtime():

    node = ComputeNode(
        identity=create_local_identity()
    )

    original_runtime = node.runtime.model_dump()

    node.trust = manager.approve(
        node.trust,
        approved_by="admin_01",
        allowed_data_classes=["public"],
        expires_at=future_expiry(),
        now=NOW
    )

    assert node.trust.status == TrustStatus.TRUSTED

    assert node.runtime.model_dump() == original_runtime
