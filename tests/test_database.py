"""Focused tests for the Stage 4.6.1 SQLite database foundation."""

import sqlite3

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from backend.core.config import DATABASE_URL_CONFIG_KEY, load_database_url
from backend.database.db import (
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseInitializationError,
    DatabaseSchemaError,
    DatabaseTransactionError,
    parse_database_url,
)
from backend.database.repository import SQLiteRepository


MEMORY_URL = "sqlite:///:memory:"
EXPECTED_TABLES = {
    "controller_state",
    "nodes",
    "tasks",
    "queue_entries",
    "attempts",
    "receipts",
    "audit_events",
}
EXPECTED_INDEXES = {
    "idx_tasks_status",
    "idx_tasks_created",
    "idx_queue_order",
    "idx_attempts_task",
    "idx_attempts_status",
    "idx_attempts_epoch",
    "idx_receipts_task",
    "idx_audit_timestamp",
    "idx_audit_action",
    "idx_audit_node",
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


def insert_node(database: Database, node_id: str = "worker-001") -> None:
    now = timestamp()
    database.execute(
        """
        INSERT INTO nodes (
            node_id, identity_json, trust_json, runtime_json, runtime_status,
            trust_version, registered_at, updated_at, last_heartbeat_at
        ) VALUES (?, '{}', '{}', '{}', 'offline', 0, ?, ?, NULL)
        """,
        (node_id, now, now),
    )


def insert_task(
    database: Database,
    task_id: str,
    *,
    status: str = "queued",
    priority: int = 5,
) -> None:
    now = timestamp()
    database.execute(
        """
        INSERT INTO tasks (
            task_id, request_json, status, task_version, priority,
            created_at, updated_at, started_at, finished_at,
            selected_node_id, selected_trust_version, result_json, error_code
        ) VALUES (?, '{}', ?, 0, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL)
        """,
        (task_id, status, priority, now, now),
    )


def insert_attempt(
    database: Database,
    attempt_id: str,
    task_id: str,
    *,
    worker_id: str = "worker-001",
) -> None:
    now = timestamp()
    database.execute(
        """
        INSERT INTO attempts (
            attempt_id, task_id, worker_id, controller_epoch,
            selected_trust_version, status, created_at, started_at,
            finished_at, expires_at, result_digest
        ) VALUES (?, ?, ?, ?, 0, 'offered', ?, NULL, NULL, ?, NULL)
        """,
        (attempt_id, task_id, worker_id, str(uuid4()), now, now),
    )


def insert_receipt(database: Database, attempt_id: str, task_id: str) -> None:
    database.execute(
        """
        INSERT INTO receipts (
            attempt_id, task_id, worker_id, controller_epoch, status,
            task_version, result_digest, accepted_at
        ) VALUES (?, ?, 'worker-001', ?, 'completed', 1, ?, ?)
        """,
        (attempt_id, task_id, str(uuid4()), "a" * 64, timestamp()),
    )


def insert_audit_event(database: Database, event_id: str) -> None:
    database.execute(
        """
        INSERT INTO audit_events (
            event_id, timestamp, actor_id, actor_type, action,
            attempted_action, node_id, previous_status, new_status,
            previous_version, new_version, reason, outcome, error_code,
            request_id
        ) VALUES (?, ?, NULL, 'system', 'trust.list', NULL, NULL,
                  NULL, NULL, NULL, NULL, NULL, 'SUCCESS', NULL, NULL)
        """,
        (event_id, timestamp()),
    )


# ======================================
# Connection lifecycle and URLs
# ======================================


def test_file_database_creation_and_connection_closure(tmp_path):
    target = tmp_path / "trustroute.db"
    database = Database.from_url(file_url(target))

    assert database.connected is False
    assert not target.exists()

    database.initialize()

    assert target.exists()
    assert database.connected is True
    assert database.schema_version == SCHEMA_VERSION

    database.close()
    database.close()  # idempotent

    assert database.connected is False
    with pytest.raises(DatabaseConnectionError):
        database.execute("SELECT 1")


def test_in_memory_database_is_isolated_and_not_a_file(tmp_path):
    database = Database.from_url(MEMORY_URL)

    assert database.is_memory is True
    assert database.path == ":memory:"

    database.initialize()
    try:
        tables = {
            row[0]
            for row in database.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert EXPECTED_TABLES.issubset(tables)
        assert database.schema_version == SCHEMA_VERSION
        assert not (tmp_path / "trustroute.db").exists()
    finally:
        database.close()


def test_relative_paths_resolve_against_base_dir_without_creating_files(tmp_path):
    url = "sqlite:///./relative/trustroute.db"

    location = parse_database_url(url, base_dir=tmp_path)
    database = Database.from_url(url, base_dir=tmp_path)

    expected = (tmp_path / "relative" / "trustroute.db").resolve()
    assert Path(location.path) == expected
    assert Path(database.path) == expected
    assert not expected.exists()

    database.initialize()
    try:
        assert expected.exists()
    finally:
        database.close()


def test_absolute_sqlite_paths_are_supported(tmp_path):
    target = tmp_path / "absolute.db"
    database = Database.from_url(file_url(target))

    assert Path(database.path) == target.resolve()

    database.initialize()
    try:
        assert target.exists()
    finally:
        database.close()


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("postgresql://localhost/trustroute", id="postgresql"),
        pytest.param("mysql://localhost/trustroute", id="mysql"),
        pytest.param("file:///tmp/trustroute.db", id="file-scheme"),
        pytest.param("trustroute.db", id="plain-path"),
        pytest.param("sqlite:./trustroute.db", id="missing-slashes"),
    ],
)
def test_unsupported_database_urls_are_rejected(url):
    with pytest.raises(DatabaseConfigurationError):
        Database.from_url(url)


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="blank"),
        pytest.param(None, id="none"),
        pytest.param("sqlite://", id="no-path"),
        pytest.param("sqlite://relative.db", id="authority"),
        pytest.param("sqlite:///", id="empty-path"),
        pytest.param("sqlite:///db.sqlite?mode=ro", id="query"),
        pytest.param("sqlite:///db.sqlite#fragment", id="fragment"),
        pytest.param("sqlite:///:memory:?cache=shared", id="memory-query"),
    ],
)
def test_malformed_database_urls_are_rejected(url):
    with pytest.raises(DatabaseConfigurationError):
        Database.from_url(url)


def test_database_url_configuration_is_opt_in(tmp_path):
    env_file = tmp_path / ".env"

    assert load_database_url(env_file=env_file, environ={}) is None

    env_file.write_text(f"{DATABASE_URL_CONFIG_KEY} = sqlite:///./from-file.db\n", encoding="utf-8")
    assert load_database_url(env_file=env_file, environ={}) == "sqlite:///./from-file.db"

    assert load_database_url(
        env_file=env_file,
        environ={DATABASE_URL_CONFIG_KEY: MEMORY_URL},
    ) == MEMORY_URL

    env_file.write_text(f"{DATABASE_URL_CONFIG_KEY} =\n", encoding="utf-8")
    assert load_database_url(env_file=env_file, environ={}) is None
    assert not (tmp_path / "from-file.db").exists()


# ======================================
# Schema and migrations
# ======================================


def test_schema_creation_is_idempotent_and_reusable(tmp_path):
    target = tmp_path / "persistent.db"
    url = file_url(target)

    first = Database.from_url(url)
    first.initialize()
    first.initialize()  # idempotent on the same connection
    with first.transaction():
        first.execute(
            "INSERT INTO controller_state (id, epoch, started_at, previous_epoch) "
            "VALUES (1, ?, ?, NULL)",
            (str(uuid4()), timestamp()),
        )
    first.close()

    second = Database.from_url(url)
    second.initialize()
    try:
        row = second.fetchone(
            "SELECT epoch FROM controller_state WHERE id = 1"
        )
        assert row is not None
        tables = {
            item[0]
            for item in second.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert EXPECTED_TABLES.issubset(tables)
    finally:
        second.close()


def test_schema_version_and_indexes_are_created(tmp_path):
    database = Database.from_url(file_url(tmp_path / "schema.db"))
    database.initialize()
    try:
        assert database.fetchone("PRAGMA user_version")[0] == SCHEMA_VERSION
        tables = {
            row[0]
            for row in database.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        indexes = {
            row[0]
            for row in database.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert EXPECTED_TABLES.issubset(tables)
        assert EXPECTED_INDEXES.issubset(indexes)
    finally:
        database.close()


def test_unsupported_schema_version_fails_closed(tmp_path):
    target = tmp_path / "future-schema.db"
    database = Database.from_url(file_url(target))
    database.initialize()
    database.close()

    raw = sqlite3.connect(target)
    raw.execute("PRAGMA user_version = 2")
    raw.commit()
    raw.close()

    database = Database.from_url(file_url(target))
    with pytest.raises(DatabaseSchemaError):
        database.initialize()
    assert database.connected is True
    database.close()

    raw = sqlite3.connect(target)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 2
    raw.close()


def test_incomplete_schema_is_detected(tmp_path):
    target = tmp_path / "incomplete.db"
    database = Database.from_url(file_url(target))
    database.initialize()
    database.close()

    raw = sqlite3.connect(target)
    raw.execute("DROP TABLE queue_entries")
    raw.commit()
    raw.close()

    database = Database.from_url(file_url(target))
    with pytest.raises(DatabaseSchemaError):
        database.initialize()
    database.close()


def test_file_database_uses_wal_and_configured_timeouts(tmp_path):
    database = Database.from_url(
        file_url(tmp_path / "wal.db"),
        busy_timeout_ms=7500,
    )
    database.initialize()
    try:
        assert database.fetchone("PRAGMA journal_mode")[0].lower() == "wal"
        assert database.fetchone("PRAGMA foreign_keys")[0] == 1
        assert database.fetchone("PRAGMA busy_timeout")[0] == 7500
        assert database.fetchone("PRAGMA synchronous")[0] == 2
    finally:
        database.close()


def test_foreign_keys_are_enforced_and_rejected_rows_are_not_written():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        assert database.fetchone("PRAGMA foreign_keys")[0] == 1

        with pytest.raises(sqlite3.IntegrityError):
            database.execute(
                """
                INSERT INTO attempts (
                    attempt_id, task_id, worker_id, controller_epoch,
                    selected_trust_version, status, created_at, started_at,
                    finished_at, expires_at, result_digest
                ) VALUES ('missing-references', 'missing-task', 'missing-node',
                          ?, 0, 'offered', ?, NULL, NULL, ?, NULL)
                """,
                (str(uuid4()), timestamp(), timestamp()),
            )

        assert database.fetchone("SELECT COUNT(*) FROM attempts")[0] == 0
    finally:
        database.close()


# ======================================
# Transactions and concurrency
# ======================================


def test_transaction_commit_publishes_changes():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        with database.transaction():
            database.execute(
                "INSERT INTO controller_state (id, epoch, started_at, previous_epoch) "
                "VALUES (1, ?, ?, NULL)",
                (str(uuid4()), timestamp()),
            )

        assert database.in_transaction is False
        assert database.fetchone("SELECT COUNT(*) FROM controller_state")[0] == 1
    finally:
        database.close()


def test_transaction_rollback_discards_changes():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        with pytest.raises(RuntimeError):
            with database.transaction():
                database.execute(
                    "INSERT INTO controller_state (id, epoch, started_at, previous_epoch) "
                    "VALUES (1, ?, ?, NULL)",
                    (str(uuid4()), timestamp()),
                )
                raise RuntimeError("simulated failure")

        assert database.in_transaction is False
        assert database.fetchone("SELECT COUNT(*) FROM controller_state")[0] == 0
    finally:
        database.close()


def test_nested_transactions_are_rejected_safely():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        with database.transaction():
            database.execute(
                "INSERT INTO controller_state (id, epoch, started_at, previous_epoch) "
                "VALUES (1, ?, ?, NULL)",
                (str(uuid4()), timestamp()),
            )
            with pytest.raises(DatabaseTransactionError):
                with database.transaction():
                    pytest.fail("nested transaction must not start")

        assert database.fetchone("SELECT COUNT(*) FROM controller_state")[0] == 1
    finally:
        database.close()


def test_concurrent_transactions_are_serialized_safely():
    database = Database.from_url(MEMORY_URL)
    database.initialize()

    def write_event(_index: int) -> None:
        with database.transaction():
            insert_audit_event(database, str(uuid4()))

    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(write_event, range(40)))

        assert database.fetchone("SELECT COUNT(*) FROM audit_events")[0] == 40
    finally:
        database.close()


def test_initialization_failure_fails_closed_without_memory_fallback(tmp_path):
    parent = tmp_path / "not-a-directory"
    parent.write_text("blocking file", encoding="utf-8")
    url = file_url(parent / "trustroute.db")

    database = Database.from_url(url)
    with pytest.raises(DatabaseInitializationError):
        database.initialize()

    assert database.connected is False
    assert not (parent / "trustroute.db").exists()
    with pytest.raises(DatabaseConnectionError):
        database.execute("SELECT 1")


# ======================================
# Schema constraints and repository foundation
# ======================================


def test_audit_event_ids_are_unique():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        event_id = str(uuid4())
        with database.transaction():
            insert_audit_event(database, event_id)

        with pytest.raises(sqlite3.IntegrityError):
            insert_audit_event(database, event_id)
    finally:
        database.close()


def test_attempt_and_receipt_uniqueness_constraints():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        with database.transaction():
            insert_node(database)
            insert_task(database, "task-001")
            insert_attempt(database, "attempt-001", "task-001")

        with pytest.raises(sqlite3.IntegrityError):
            insert_attempt(database, "attempt-001", "task-001")

        with database.transaction():
            insert_receipt(database, "attempt-001", "task-001")

        with pytest.raises(sqlite3.IntegrityError):
            insert_receipt(database, "attempt-001", "task-001")
    finally:
        database.close()


def test_queue_entries_order_by_priority_then_sequence():
    database = Database.from_url(MEMORY_URL)
    database.initialize()
    try:
        with database.transaction():
            for task_id, priority in (
                ("low", 1), ("first-high", 9), ("second-high", 9),
            ):
                insert_task(database, task_id, priority=priority)
            database.executemany(
                "INSERT INTO queue_entries (task_id, priority, sequence, enqueued_at) "
                "VALUES (?, ?, ?, ?)",
                [
                    ("low", 1, 3, timestamp()),
                    ("first-high", 9, 1, timestamp()),
                    ("second-high", 9, 2, timestamp()),
                ],
            )

        rows = database.fetchall(
            "SELECT task_id FROM queue_entries "
            "ORDER BY priority DESC, sequence ASC"
        )
        assert [row[0] for row in rows] == [
            "first-high", "second-high", "low",
        ]
    finally:
        database.close()


def test_repository_foundation_exposes_transactions_and_version():
    repository = SQLiteRepository.from_url(MEMORY_URL)

    assert repository.is_initialized is False
    repository.initialize()

    try:
        assert repository.is_initialized is True
        assert repository.schema_version == SCHEMA_VERSION

        with repository.transaction():
            repository.execute(
                "INSERT INTO controller_state (id, epoch, started_at, previous_epoch) "
                "VALUES (1, ?, ?, NULL)",
                (str(uuid4()), timestamp()),
            )

        assert repository.fetchone(
            "SELECT COUNT(*) FROM controller_state"
        )[0] == 1
    finally:
        repository.close()

    assert repository.database.connected is False


def test_repository_from_config_requires_an_explicit_database_url(monkeypatch):
    monkeypatch.delenv(DATABASE_URL_CONFIG_KEY, raising=False)

    with pytest.raises(DatabaseConfigurationError):
        SQLiteRepository.from_config()
