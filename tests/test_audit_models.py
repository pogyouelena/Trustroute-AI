import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from backend.audit.audit_models import (
    AuditAction,
    AuditActorType,
    AuditErrorCode,
    AuditEvent,
    AuditOutcome,
    AuditReason,
)
from backend.models.trust_state import TrustStatus


@pytest.fixture
def approve_event_fields():
    return {
        "actor_type": AuditActorType.ADMIN,
        "actor_id": "verified-admin",
        "action": AuditAction.TRUST_APPROVE,
        "node_id": "worker-01",
        "previous_status": TrustStatus.PENDING,
        "new_status": TrustStatus.TRUSTED,
        "previous_version": 0,
        "new_version": 1,
        "reason": AuditReason.VERIFICATION_PASSED,
        "outcome": AuditOutcome.SUCCESS,
    }


def test_create_and_serialize_audit_event(approve_event_fields):
    request_id = uuid4()
    timestamp = datetime(2026, 12, 6, 12, tzinfo=timezone.utc)
    event = AuditEvent(**approve_event_fields, request_id=request_id, timestamp=timestamp)

    payload = json.loads(event.model_dump_json())

    assert payload["action"] == "trust.approve"
    assert payload["actor_type"] == "admin"
    assert payload["outcome"] == "SUCCESS"
    assert payload["previous_status"] == "pending"
    assert payload["new_status"] == "trusted"
    assert payload["previous_version"] == 0
    assert payload["new_version"] == 1
    assert payload["reason"] == AuditReason.VERIFICATION_PASSED.value
    assert payload["request_id"] == str(request_id)
    reparsed = AuditEvent.model_validate_json(event.model_dump_json())
    assert reparsed == event
    assert reparsed.timestamp == timestamp


def test_event_ids_are_unique_uuid4_values(approve_event_fields):
    first = AuditEvent(**approve_event_fields)
    second = AuditEvent(**approve_event_fields)

    assert isinstance(first.event_id, UUID)
    assert first.event_id.version == second.event_id.version == 4
    assert first.event_id != second.event_id
    assert first.timestamp.utcoffset() == second.timestamp.utcoffset() == timedelta(0)


def test_event_rejects_non_uuid4_event_id(approve_event_fields):
    uuid1_value = UUID("12345678-1234-1234-9234-123456789abc")

    with pytest.raises(ValidationError, match="event_id"):
        AuditEvent(**approve_event_fields, event_id=uuid1_value)


@pytest.mark.parametrize(
    "timestamp",
    [
        datetime(2026, 12, 6, 12),
        datetime(2026, 12, 6, 12, tzinfo=timezone(timedelta(hours=8))),
        1700000000,
        "1700000000",
    ],
    ids=["naive", "non-utc-offset", "unix-number", "unix-string"],
)
def test_audit_timestamp_requires_explicit_utc(approve_event_fields, timestamp):
    with pytest.raises(ValidationError, match="timestamp"):
        AuditEvent(**approve_event_fields, timestamp=timestamp)


def test_audit_event_is_frozen(approve_event_fields):
    event = AuditEvent(**approve_event_fields)

    with pytest.raises(ValidationError, match="frozen"):
        event.actor_id = "other-admin"


@pytest.mark.parametrize("version", [-1, "0", False])
def test_trust_version_requires_a_nonnegative_integer(approve_event_fields, version):
    approve_event_fields["previous_version"] = version

    with pytest.raises(ValidationError, match="previous_version"):
        AuditEvent(**approve_event_fields)


def test_system_actor_can_record_a_trust_decision(approve_event_fields):
    event = AuditEvent(**(approve_event_fields | {
        "actor_type": AuditActorType.SYSTEM,
        "actor_id": "controller",
        "reason": AuditReason.SYSTEM_POLICY,
    }))

    assert event.actor_id == "controller"
    assert event.actor_type is AuditActorType.SYSTEM


@pytest.mark.parametrize("field", ["actor_id", "node_id"])
def test_trust_decision_requires_actor_and_node(approve_event_fields, field):
    del approve_event_fields[field]

    with pytest.raises(ValidationError):
        AuditEvent(**approve_event_fields)


def test_authentication_events_distinguish_verified_and_anonymous_actors():
    success = AuditEvent(
        action=AuditAction.ADMIN_SUCCESS,
        actor_type=AuditActorType.ADMIN,
        actor_id="verified-admin",
        outcome=AuditOutcome.SUCCESS,
    )
    failure = AuditEvent(
        action=AuditAction.ADMIN_FAILURE,
        actor_type=AuditActorType.ANONYMOUS,
        outcome=AuditOutcome.FAILURE,
        error_code=AuditErrorCode.INVALID_ADMIN_CREDENTIALS,
    )

    assert success.actor_id == "verified-admin"
    assert failure.actor_id is None
    assert failure.error_code is AuditErrorCode.INVALID_ADMIN_CREDENTIALS


def test_authentication_failure_rejects_a_claimed_actor():
    with pytest.raises(ValidationError):
        AuditEvent(
            action=AuditAction.ADMIN_FAILURE,
            actor_type=AuditActorType.ANONYMOUS,
            actor_id="claimed-admin",
            outcome=AuditOutcome.FAILURE,
            error_code=AuditErrorCode.INVALID_ADMIN_CREDENTIALS,
        )


def test_failed_event_requires_error_code(approve_event_fields):
    with pytest.raises(ValidationError):
        AuditEvent(**(approve_event_fields | {"outcome": AuditOutcome.FAILURE}))


def test_successful_event_rejects_error_code(approve_event_fields):
    with pytest.raises(ValidationError):
        AuditEvent(**approve_event_fields, error_code=AuditErrorCode.VERSION_CONFLICT)


@pytest.mark.parametrize("field", ["authorization", "headers", "token"])
def test_schema_excludes_raw_authentication_fields(approve_event_fields, field):
    with pytest.raises(ValidationError, match=field):
        AuditEvent(**approve_event_fields, **{field: "synthetic-credential"})


@pytest.mark.parametrize(
    "reason",
    ["fake-admin-token-extra-characters", "1a" * 32, "fake-llm-api-key-sample"],
    ids=["bearer-token", "worker-secret", "api-key"],
)
def test_reason_rejects_credential_carrying_free_text(approve_event_fields, reason):
    approve_event_fields["reason"] = reason

    with pytest.raises(ValidationError, match="reason"):
        AuditEvent(**approve_event_fields)
