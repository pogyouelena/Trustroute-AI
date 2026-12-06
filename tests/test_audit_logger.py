import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from backend.audit.audit_logger import AuditWriteError, JSONLAuditLogger
from backend.audit.audit_models import AuditAction, AuditActorType, AuditEvent, AuditOutcome


@pytest.fixture(autouse=True)
def isolated_credential_environment(monkeypatch):
    for key in (
        "TRUSTROUTE_ADMIN_TOKEN",
        "TRUSTROUTE_NODE_SECRETS",
        "WORKER_NODE_SECRET",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def audit_path(tmp_path):
    return tmp_path / "logs" / "security" / "audit.jsonl"


@pytest.fixture
def logger(audit_path, tmp_path):
    return JSONLAuditLogger(audit_path, env_file=tmp_path / ".env", fsync=False)


def admin_event(actor_id="verified-admin"):
    return AuditEvent(
        actor_id=actor_id,
        actor_type=AuditActorType.ADMIN,
        action=AuditAction.ADMIN_SUCCESS,
        outcome=AuditOutcome.SUCCESS,
    )


def read_events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_write_creates_parent_directories_and_writes_a_single_utf8_record(logger, audit_path):
    event = admin_event("管理员-01")
    assert not audit_path.parent.exists()

    logger.write(event)

    assert audit_path.read_bytes().endswith(b"\n")
    assert read_events(audit_path) == [json.loads(event.model_dump_json())]


def test_write_appends_in_order_and_preserves_existing_bytes(logger, audit_path):
    prior, first, second = (admin_event() for _ in range(3))
    audit_path.parent.mkdir(parents=True)
    original = (prior.model_dump_json() + "\n").encode("utf-8")
    audit_path.write_bytes(original)

    logger.write(first)
    logger.write(second)

    assert audit_path.read_bytes().startswith(original)
    assert [record["event_id"] for record in read_events(audit_path)] == [
        str(event.event_id) for event in (prior, first, second)
    ]


def test_multiple_logger_instances_append_complete_records_concurrently(audit_path, tmp_path):
    thread_count = 6
    start = Barrier(thread_count, timeout=5)
    groups = [[admin_event() for _ in range(8)] for _ in range(thread_count)]
    loggers = [
        JSONLAuditLogger(audit_path, env_file=tmp_path / ".env", fsync=False)
        for _ in groups
    ]

    def write_group(writer, events):
        start.wait()
        for event in events:
            writer.write(event)

    with ThreadPoolExecutor(max_workers=thread_count) as workers:
        futures = [
            workers.submit(write_group, writer, events)
            for writer, events in zip(loggers, groups, strict=True)
        ]
        for future in futures:
            future.result(timeout=10)

    records = read_events(audit_path)
    expected_ids = {str(event.event_id) for events in groups for event in events}
    assert len(records) == len(expected_ids)
    assert {record["event_id"] for record in records} == expected_ids


def test_write_error_for_a_directory_used_as_log_file(audit_path, tmp_path):
    audit_path.mkdir(parents=True)
    writer = JSONLAuditLogger(audit_path, env_file=tmp_path / ".env", fsync=False)

    with pytest.raises(AuditWriteError):
        writer.write(admin_event())

    assert audit_path.is_dir()


def test_default_sync_runs_after_flush_and_reports_failure(audit_path, tmp_path, monkeypatch):
    writer = JSONLAuditLogger(audit_path, env_file=tmp_path / ".env")
    event = admin_event()

    def fail_sync(file_descriptor):
        assert read_events(audit_path)[0]["event_id"] == str(event.event_id)
        raise OSError("Simulated sync failure")

    monkeypatch.setattr(os, "fsync", fail_sync)

    with pytest.raises(AuditWriteError):
        writer.write(event)

    assert len(read_events(audit_path)) == 1


def test_unterminated_tail_is_not_overwritten_or_extended(logger, audit_path):
    audit_path.parent.mkdir(parents=True)
    original = b'{"event_id":"unterminated'
    audit_path.write_bytes(original)

    with pytest.raises(AuditWriteError):
        logger.write(admin_event())

    assert audit_path.read_bytes() == original


@pytest.mark.parametrize(
    ("key", "secret", "env_value"),
    [
        ("TRUSTROUTE_ADMIN_TOKEN", "fake-admin-bearer-token-0123456789", None),
        ("TRUSTROUTE_NODE_SECRETS", "1a" * 32, json.dumps({"worker-01": "1a" * 32})),
        ("LLM_API_KEY", "fake-llm-api-key-not-a-real-secret", None),
    ],
    ids=["admin-token", "worker-secret", "api-key"],
)
def test_configured_credentials_cannot_be_written_to_log(
    key, secret, env_value, audit_path, tmp_path, monkeypatch,
):
    monkeypatch.setenv(key, env_value or secret)
    writer = JSONLAuditLogger(audit_path, env_file=tmp_path / ".env", fsync=False)
    writer.write(admin_event())
    original = audit_path.read_bytes()

    with pytest.raises(AuditWriteError) as error:
        writer.write(admin_event(secret))

    assert secret not in str(error.value)
    assert secret.encode("utf-8") not in audit_path.read_bytes()
    assert audit_path.read_bytes() == original


def test_credential_in_local_environment_file_is_blocked(audit_path, tmp_path):
    secret = "fake-llm-api-key-from-test-dotenv"
    env_file = tmp_path / ".env"
    env_file.write_text(f"LLM_API_KEY={secret}\n", encoding="utf-8")
    writer = JSONLAuditLogger(audit_path, env_file=env_file, fsync=False)

    with pytest.raises(AuditWriteError):
        writer.write(admin_event(secret))

    assert not audit_path.exists()


def test_supplied_sensitive_value_is_blocked_inside_text_field(audit_path, tmp_path):
    secret = "synthetic-service-key-0123456789"
    writer = JSONLAuditLogger(
        audit_path, env_file=tmp_path / ".env", fsync=False, sensitive_values=(secret,),
    )

    with pytest.raises(AuditWriteError) as error:
        writer.write(admin_event(f"actor-{secret}-suffix"))

    assert secret not in str(error.value)
    assert not audit_path.exists()


def test_uuid_formatting_does_not_allow_a_protected_token(audit_path, tmp_path):
    request_id = uuid4()
    writer = JSONLAuditLogger(
        audit_path, env_file=tmp_path / ".env", fsync=False,
        sensitive_values=(request_id.hex,),
    )

    with pytest.raises(AuditWriteError):
        writer.write(admin_event().model_copy(update={"request_id": request_id}))

    assert not audit_path.exists()


def test_write_rejects_unvalidated_events_without_extending_file(logger, audit_path, recwarn):
    valid = admin_event()
    logger.write(valid)
    original = audit_path.read_bytes()
    secret = "synthetic-bearer-token-from-an-invalid-event"
    forged = valid.model_copy(update={"reason": secret})

    with pytest.raises(AuditWriteError):
        logger.write(valid.model_dump())
    with pytest.raises(AuditWriteError) as error:
        logger.write(forged)

    assert secret not in str(error.value)
    assert all(secret not in str(warning.message) for warning in recwarn)
    assert audit_path.read_bytes() == original
