"""Tests for the SQLite v1 Controller epoch repository contract."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from uuid import UUID, uuid4

import pytest

from backend.database.db import Database, DatabaseSchemaError, DatabaseTransactionError
from backend.database.repository import (
    PersistedControllerState,
    RepositoryControllerStateConflict,
    RepositoryDataError,
    RepositoryError,
    SQLiteRepository,
)


_STATE_SELECT = "SELECT id, epoch, started_at, previous_epoch FROM controller_state"


@pytest.fixture
def repository():
    with SQLiteRepository.from_url("sqlite:///:memory:") as repo:
        yield repo


def test_missing_state_reads_do_not_initialize_an_epoch(repository):
    assert repository.get_controller_state() is None
    assert repository.get_controller_epoch() is None
    assert repository.get_previous_controller_epoch() is None
    assert repository.fetchall(_STATE_SELECT) == []


def test_first_epoch_initialization_persists_a_new_uuid_and_utc_time(repository):
    before = datetime.now(timezone.utc)
    state = repository.initialize_controller_epoch()
    after = datetime.now(timezone.utc)

    assert isinstance(state, PersistedControllerState)
    assert state.id == 1
    assert isinstance(state.epoch, UUID)
    assert state.previous_epoch is None
    assert state.started_at.utcoffset() == timedelta(0)
    assert before <= state.started_at <= after
    assert repository.get_controller_state() == state
    assert repository.get_controller_epoch() == state.epoch
    assert repository.get_previous_controller_epoch() is None
    assert repository.schema_version == 1


def test_rotation_persists_a_new_epoch_and_the_previous_epoch(repository):
    first = repository.initialize_controller_epoch()
    before = datetime.now(timezone.utc)
    rotated = repository.rotate_controller_epoch()
    after = datetime.now(timezone.utc)

    assert rotated.id == first.id
    assert rotated.epoch != first.epoch
    assert rotated.previous_epoch == first.epoch
    assert rotated.started_at.utcoffset() == timedelta(0)
    assert before <= rotated.started_at <= after
    assert repository.get_controller_state() == rotated
    assert repository.get_controller_epoch() == rotated.epoch
    assert repository.get_previous_controller_epoch() == first.epoch


def test_repeated_rotations_use_distinct_uuids_and_keep_one_row(repository):
    state = repository.initialize_controller_epoch()
    epochs = {state.epoch}
    for _ in range(12):
        next_state = repository.rotate_controller_epoch()
        assert next_state.previous_epoch == state.epoch
        assert next_state.epoch not in epochs
        epochs.add(next_state.epoch)
        state = next_state

    assert repository.get_controller_state() == state
    assert len(repository.fetchall(_STATE_SELECT)) == 1
    assert repository.schema_version == 1


def test_initializing_an_existing_epoch_rejects_without_rotation(repository):
    state = repository.initialize_controller_epoch()

    with pytest.raises(RepositoryControllerStateConflict):
        repository.initialize_controller_epoch()

    assert repository.get_controller_state() == state


def test_rotating_a_missing_epoch_rejects_without_inserting(repository):
    with pytest.raises(RepositoryControllerStateConflict):
        repository.rotate_controller_epoch()

    assert repository.get_controller_state() is None


@pytest.mark.parametrize("collision", ["epoch", "previous_epoch"])
def test_uuid_collision_does_not_replace_the_current_state(repository, monkeypatch, collision):
    repository.initialize_controller_epoch()
    state = repository.rotate_controller_epoch()
    monkeypatch.setattr("backend.database.repository.uuid4", lambda: getattr(state, collision))

    with pytest.raises(RepositoryControllerStateConflict):
        repository.rotate_controller_epoch()

    assert repository.get_controller_state() == state


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("epoch", "invalid-current-uuid"),
        ("previous_epoch", "invalid-previous-uuid"),
        ("started_at", "invalid-start-timestamp"),
        ("started_at", "2026-12-08T12:30:00"),
        ("started_at", "2026-12-08T12:30:00+08:00"),
        ("id", 2),
    ],
    ids=["epoch", "previous-epoch", "timestamp", "naive-time", "non-utc-time", "non-singleton-id"],
)
def test_malformed_state_is_rejected_and_never_repaired(repository, column, value):
    repository.initialize_controller_epoch()
    repository.execute("PRAGMA ignore_check_constraints = ON")
    repository.execute(f"UPDATE controller_state SET {column} = ?", (value,))
    persisted = repository.fetchall(_STATE_SELECT)

    for operation in (
        repository.get_controller_state,
        repository.get_controller_epoch,
        repository.get_previous_controller_epoch,
        repository.initialize_controller_epoch,
        repository.rotate_controller_epoch,
    ):
        with pytest.raises(RepositoryDataError) as raised:
            operation()
        assert str(value) not in str(raised.value)

    assert repository.fetchall(_STATE_SELECT) == persisted


def test_current_epoch_cannot_equal_the_previous_epoch(repository):
    state = repository.initialize_controller_epoch()
    repository.execute("UPDATE controller_state SET previous_epoch = epoch")

    with pytest.raises(RepositoryDataError):
        repository.get_controller_state()
    with pytest.raises(RepositoryDataError):
        repository.rotate_controller_epoch()

    assert repository.fetchone("SELECT epoch, previous_epoch FROM controller_state") == (
        str(state.epoch), str(state.epoch),
    )


def test_duplicate_controller_rows_fail_closed(repository):
    repository.execute("DROP TABLE controller_state")
    repository.execute(
        "CREATE TABLE controller_state ("
        "id INTEGER PRIMARY KEY, epoch TEXT NOT NULL, "
        "started_at TEXT NOT NULL, previous_epoch TEXT)"
    )
    for state_id in (1, 2):
        repository.execute(
            "INSERT INTO controller_state VALUES (?, ?, ?, NULL)",
            (state_id, str(uuid4()), datetime.now(timezone.utc).isoformat()),
        )
    persisted = repository.fetchall(_STATE_SELECT)

    with pytest.raises(RepositoryDataError):
        repository.get_controller_state()
    with pytest.raises(RepositoryDataError):
        repository.rotate_controller_epoch()

    assert repository.fetchall(_STATE_SELECT) == persisted


def test_missing_controller_state_column_fails_closed(repository):
    repository.execute("ALTER TABLE controller_state DROP COLUMN previous_epoch")

    with pytest.raises(DatabaseSchemaError):
        repository.initialize()
    with pytest.raises(RepositoryError) as raised:
        repository.get_controller_state()

    assert "no such column" not in str(raised.value).lower()


def test_incompatible_controller_state_column_type_fails_closed(repository):
    repository.execute("DROP TABLE controller_state")
    repository.execute(
        """
        CREATE TABLE controller_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            epoch BLOB NOT NULL,
            started_at TEXT NOT NULL,
            previous_epoch TEXT
        )
        """
    )

    with pytest.raises(RepositoryError):
        repository.get_controller_state()
    with pytest.raises(RepositoryError):
        repository.initialize_controller_epoch()

    assert repository.fetchall(_STATE_SELECT) == []


def test_public_epoch_writes_reject_nested_transactions(repository):
    with repository.transaction():
        with pytest.raises(DatabaseTransactionError):
            repository.initialize_controller_epoch()
        assert repository.get_controller_state() is None

    state = repository.initialize_controller_epoch()
    with repository.transaction():
        with pytest.raises(DatabaseTransactionError):
            repository.rotate_controller_epoch()
        assert repository.get_controller_state() == state

    assert repository.get_controller_state() == state


def test_internal_epoch_helper_participates_in_the_callers_transaction(repository):
    with repository.transaction():
        first = repository._advance_controller_epoch(initialize=True)
        assert repository.database.in_transaction
        assert repository.get_controller_epoch() == first.epoch

    with repository.transaction():
        rotated = repository._advance_controller_epoch(initialize=False)
        assert repository.database.in_transaction
        assert rotated.previous_epoch == first.epoch
        assert repository.get_controller_state() == rotated

    assert repository.get_controller_state() == rotated


def test_internal_epoch_helper_requires_a_transaction(repository):
    with pytest.raises(DatabaseTransactionError):
        repository._advance_controller_epoch(initialize=True)

    assert repository.get_controller_state() is None


def test_outer_transaction_rollback_preserves_the_persisted_epoch(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'controller.db').as_posix()}"
    with SQLiteRepository.from_url(database_url) as repository:
        first = repository.initialize_controller_epoch()

        with pytest.raises(RuntimeError, match="abort recovery"):
            with repository.transaction():
                rotated = repository._advance_controller_epoch(initialize=False)
                assert repository.get_controller_state() == rotated
                raise RuntimeError("abort recovery")

    with SQLiteRepository.from_url(database_url) as reopened:
        assert reopened.get_controller_state() == first


def test_sqlite_failure_during_update_leaves_the_epoch_unchanged(repository):
    first = repository.initialize_controller_epoch()
    repository.execute(
        """
        CREATE TRIGGER fail_controller_update BEFORE UPDATE ON controller_state
        BEGIN
            SELECT RAISE(ABORT, 'private failure at C:/private/controller.db');
        END
        """
    )

    with pytest.raises(RepositoryError) as raised:
        repository.rotate_controller_epoch()

    assert "C:/private/controller.db" not in str(raised.value)
    assert repository.get_controller_state() == first
    assert not repository.database.in_transaction


def test_ignored_sqlite_update_does_not_report_a_new_epoch(repository):
    first = repository.initialize_controller_epoch()
    repository.execute(
        """
        CREATE TRIGGER ignore_controller_update BEFORE UPDATE ON controller_state
        BEGIN
            SELECT RAISE(IGNORE);
        END
        """
    )

    with pytest.raises(RepositoryControllerStateConflict):
        repository.rotate_controller_epoch()

    assert repository.get_controller_state() == first


def test_sqlite_commit_failure_rolls_back_the_epoch_update(repository):
    first = repository.initialize_controller_epoch()
    repository.execute("CREATE TABLE rotation_parent (id INTEGER PRIMARY KEY)")
    repository.execute(
        """
        CREATE TABLE rotation_child (
            parent_id INTEGER REFERENCES rotation_parent(id) DEFERRABLE INITIALLY DEFERRED
        )
        """
    )
    repository.execute(
        """
        CREATE TRIGGER fail_controller_commit AFTER UPDATE ON controller_state
        BEGIN
            INSERT INTO rotation_child VALUES (1);
        END
        """
    )

    with pytest.raises(DatabaseTransactionError):
        repository.rotate_controller_epoch()

    assert repository.get_controller_state() == first
    assert repository.fetchall("SELECT parent_id FROM rotation_child") == []
    assert not repository.database.in_transaction


def test_repository_reads_a_preexisting_v1_epoch_without_migrating(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'existing-v1.db').as_posix()}"
    current_epoch = uuid4()
    previous_epoch = uuid4()
    started_at = datetime(2026, 12, 8, 4, 30, tzinfo=timezone.utc)
    with Database.from_url(database_url) as database:
        database.execute(
            "INSERT INTO controller_state VALUES (1, ?, ?, ?)",
            (str(current_epoch), started_at.isoformat(), str(previous_epoch)),
        )
        assert database.schema_version == 1

    with SQLiteRepository.from_url(database_url) as repository:
        state = repository.get_controller_state()
        assert state == PersistedControllerState(
            id=1, epoch=current_epoch, started_at=started_at, previous_epoch=previous_epoch,
        )
        rotated = repository.rotate_controller_epoch()
        assert rotated.previous_epoch == current_epoch
        assert repository.schema_version == 1


def test_concurrent_rotations_on_separate_connections_form_one_chain(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'concurrent.db').as_posix()}"
    ready = Barrier(2)

    def rotate(repository):
        ready.wait(timeout=5)
        return repository.rotate_controller_epoch()

    with (
        SQLiteRepository.from_url(database_url) as first_connection,
        SQLiteRepository.from_url(database_url) as second_connection,
    ):
        original = first_connection.initialize_controller_epoch()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(rotate, first_connection)
            second = pool.submit(rotate, second_connection)
            states = [first.result(timeout=10), second.result(timeout=10)]

        final = first_connection.get_controller_state()
        assert final in states
        intermediate = next(state for state in states if state != final)
        assert final.previous_epoch == intermediate.epoch
        assert intermediate.previous_epoch == original.epoch
        assert second_connection.get_controller_state() == final
