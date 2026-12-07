from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event, Lock

import pytest

import backend.nodes.registry as node_registry_module
from backend.models.identity import NodeIdentity, NodeType
from backend.models.runtime_state import ResourceSnapshot, RuntimeStatus
from backend.models.trust_state import DataClassification, TrustStatus
from backend.nodes.registry import NodeNotFound, NodeRegistry, VersionConflict
from backend.security.trust_manager import (
    InvalidTrustConfiguration,
    InvalidTrustTransition,
    TrustManager,
)


NODE_ID = "worker-01"
OTHER_NODE_ID = "worker-02"
THREAD_TIMEOUT = 5


def register_worker(registry, node_id):
    return registry.register(NodeIdentity(
        node_id=node_id,
        name="Test worker",
        node_type=NodeType.EDGE_WORKER,
        endpoint="http://127.0.0.1:8001",
    ))


@pytest.fixture
def registry():
    registry = NodeRegistry(clock=lambda: 0)
    register_worker(registry, NODE_ID)
    return registry


@pytest.fixture
def approval():
    return {
        "expected_version": 0,
        "approved_by": "admin-one",
        "allowed_data_classes": [DataClassification.INTERNAL],
        "expires_at": datetime.now(timezone.utc) + timedelta(days=1),
    }


def heartbeat(cpu_usage):
    return ResourceSnapshot(
        gpu_metrics_available=False,
        collected_at=datetime.now(timezone.utc),
        cpu_usage=cpu_usage,
        memory_usage=20,
    )


def test_approve_with_matching_version(registry, approval):
    node = registry.approve_node(NODE_ID, **approval)

    assert node.trust.status is TrustStatus.TRUSTED
    assert node.trust.version == 1
    assert node.trust.verified_by == "admin-one"
    assert node.trust.allowed_data_classes == [DataClassification.INTERNAL]
    assert node.trust.expires_at == approval["expires_at"]
    assert registry.get(NODE_ID) == node


def test_reject_with_matching_version(registry):
    node = registry.reject_node(
        NODE_ID, expected_version=0, rejected_by="admin-one", reason="Check failed",
    )

    assert node.trust.status is TrustStatus.UNTRUSTED
    assert node.trust.version == 1
    assert node.trust.reason == "Check failed"
    assert node.trust.updated_by == "admin-one"
    assert registry.get(NODE_ID) == node


def test_request_review_with_matching_version(registry):
    rejected = registry.reject_node(
        NODE_ID, expected_version=0, rejected_by="admin-one", reason="Check failed",
    )

    node = registry.request_review(
        NODE_ID, expected_version=1, requested_by="admin-two",
    )

    assert node.trust.status is TrustStatus.PENDING
    assert node.trust.version == rejected.trust.version + 1
    assert node.trust.reason == "Re-review requested"
    assert node.trust.updated_by == "admin-two"
    assert registry.get(NODE_ID) == node


def test_revoke_with_matching_version(registry, approval):
    approved = registry.approve_node(NODE_ID, **approval)

    node = registry.revoke_node(
        NODE_ID, expected_version=1, revoked_by="admin-two", reason="Access withdrawn",
    )

    assert node.trust.status is TrustStatus.REVOKED
    assert node.trust.version == approved.trust.version + 1
    assert node.trust.revoked_by == "admin-two"
    assert node.trust.allowed_data_classes == approved.trust.allowed_data_classes
    assert registry.get(NODE_ID) == node


def test_stale_version_is_rejected_before_transition(registry, approval):
    approved = registry.approve_node(NODE_ID, **approval)

    with pytest.raises(VersionConflict) as error:
        registry.reject_node(
            NODE_ID, expected_version=0, rejected_by="admin-two", reason="Old decision",
        )

    assert error.value.node_id == NODE_ID
    assert error.value.expected_version == 0
    assert error.value.actual_version == 1
    assert registry.get(NODE_ID) == approved


def test_missing_node_raises_node_not_found(registry, approval):
    before = registry.list_nodes()

    with pytest.raises(NodeNotFound) as error:
        registry.approve_node("missing-worker", **approval)

    assert error.value.node_id == "missing-worker"
    assert registry.list_nodes() == before


def test_invalid_transition_preserves_snapshot(registry):
    before = registry.get(NODE_ID)

    with pytest.raises(InvalidTrustTransition):
        registry.revoke_node(
            NODE_ID, expected_version=0, revoked_by="admin-one", reason="Invalid revoke",
        )

    assert registry.get(NODE_ID) == before


@pytest.mark.parametrize(
    "overrides",
    [
        {"allowed_data_classes": []},
        {"expires_at": None},
        {"expires_at": datetime.max.replace(tzinfo=timezone(-timedelta(hours=1)))},
        {"reason": " "},
        {"expected_version": -1},
        {"expected_version": False},
        {"expected_version": 0.0},
        {"expected_version": "0"},
    ],
    ids=[
        "empty-scope", "missing-expiry", "unrepresentable-expiry", "blank-reason",
        "negative", "boolean", "float", "string",
    ],
)
def test_invalid_configuration_preserves_snapshot(registry, approval, overrides):
    before = registry.get(NODE_ID)

    with pytest.raises(InvalidTrustConfiguration):
        registry.approve_node(NODE_ID, **(approval | overrides))

    assert registry.get(NODE_ID) == before


def test_failed_manager_call_discards_changes_to_working_copy(registry, approval, monkeypatch):
    before = registry.get(NODE_ID)

    def mutate_and_fail(self, trust, **kwargs):
        trust.allowed_data_classes.append(DataClassification.RESTRICTED)
        trust.reason = "Partial update"
        trust.version += 1
        raise InvalidTrustConfiguration("Simulated validation failure")

    monkeypatch.setattr(TrustManager, "approve", mutate_and_fail)

    with pytest.raises(InvalidTrustConfiguration):
        registry.approve_node(NODE_ID, **approval)

    assert registry.get(NODE_ID) == before


def test_successful_update_returns_a_detached_snapshot(registry, approval):
    node = registry.approve_node(NODE_ID, **approval)
    committed = node.model_copy(deep=True)

    node.trust.allowed_data_classes.clear()
    node.runtime.cpu_usage = 99

    assert registry.get(NODE_ID) == committed


def test_trust_and_runtime_updates_preserve_each_other(registry, approval):
    online = registry.update_runtime(NODE_ID, heartbeat(10))
    approved = registry.approve_node(NODE_ID, **approval)
    busy = registry.update_runtime(NODE_ID, heartbeat(99))

    assert online.runtime.status is RuntimeStatus.ONLINE
    assert approved.runtime == online.runtime
    assert busy.runtime.status is RuntimeStatus.BUSY
    assert busy.trust == approved.trust
    assert registry.get(NODE_ID) == busy


def test_live_snapshot_reflects_heartbeat_timeout_without_publishing_it(approval):
    now = [0.0]
    registry = NodeRegistry(heartbeat_timeout=15.0, clock=lambda: now[0])
    register_worker(registry, NODE_ID)
    registry.approve_node(NODE_ID, **approval)
    online = registry.update_runtime(NODE_ID, heartbeat(10))

    now[0] = 14.0
    assert registry.get_live_snapshot(NODE_ID) == online

    now[0] = 15.0
    snapshot = registry.get_live_snapshot(NODE_ID)
    assert snapshot.runtime.status is RuntimeStatus.OFFLINE
    assert snapshot.trust == online.trust

    snapshot.trust.allowed_data_classes.clear()
    snapshot.runtime.cpu_usage = 99
    assert registry.get_live_snapshot(NODE_ID).runtime.status is RuntimeStatus.OFFLINE
    assert registry.get(NODE_ID, refresh_runtime=False) == online


def test_live_snapshot_returns_none_for_unknown_node(registry):
    assert registry.get_live_snapshot("missing-worker") is None


def test_same_version_concurrent_decisions_have_exactly_one_winner(registry, approval):
    start = Barrier(2, timeout=THREAD_TIMEOUT)

    def attempt(action, status):
        start.wait()
        try:
            return status, action()
        except VersionConflict as error:
            return status, error

    def approve():
        return registry.approve_node(NODE_ID, **approval)

    def reject():
        return registry.reject_node(
            NODE_ID, expected_version=0, rejected_by="admin-two", reason="Reject decision",
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [
            workers.submit(attempt, approve, TrustStatus.TRUSTED),
            workers.submit(attempt, reject, TrustStatus.UNTRUSTED),
        ]
        results = [future.result(timeout=THREAD_TIMEOUT * 2) for future in futures]

    winners = [(status, result) for status, result in results if not isinstance(result, VersionConflict)]
    conflicts = [result for _, result in results if isinstance(result, VersionConflict)]
    assert len(winners) == len(conflicts) == 1
    status, winner = winners[0]
    assert winner.trust.status is status
    assert winner.trust.version == conflicts[0].actual_version == 1
    assert conflicts[0].expected_version == 0
    assert registry.get(NODE_ID) == winner


def test_different_nodes_can_transform_concurrently(registry, approval, monkeypatch):
    register_worker(registry, OTHER_NODE_ID)
    both_transforming = Barrier(2, timeout=THREAD_TIMEOUT)
    original_approve = TrustManager.approve

    def overlapping_approve(self, *args, **kwargs):
        both_transforming.wait()
        return original_approve(self, *args, **kwargs)

    monkeypatch.setattr(TrustManager, "approve", overlapping_approve)
    other_approval = approval | {
        "approved_by": "admin-two",
        "allowed_data_classes": [DataClassification.PUBLIC],
    }

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(registry.approve_node, NODE_ID, **approval)
        second = workers.submit(registry.approve_node, OTHER_NODE_ID, **other_approval)
        first_node = first.result(timeout=THREAD_TIMEOUT * 2)
        second_node = second.result(timeout=THREAD_TIMEOUT * 2)

    assert first_node.trust.version == second_node.trust.version == 1
    assert first_node.trust.verified_by == "admin-one"
    assert second_node.trust.verified_by == "admin-two"
    assert first_node.trust.allowed_data_classes == [DataClassification.INTERNAL]
    assert second_node.trust.allowed_data_classes == [DataClassification.PUBLIC]
    assert registry.get(NODE_ID) == first_node
    assert registry.get(OTHER_NODE_ID) == second_node


def test_runtime_update_during_approval_is_preserved(registry, approval, monkeypatch):
    entered = Event()
    finish = Event()
    original_approve = TrustManager.approve

    def paused_approve(self, *args, **kwargs):
        entered.set()
        assert finish.wait(timeout=THREAD_TIMEOUT * 2)
        return original_approve(self, *args, **kwargs)

    monkeypatch.setattr(TrustManager, "approve", paused_approve)

    with ThreadPoolExecutor(max_workers=2) as workers:
        approving = workers.submit(registry.approve_node, NODE_ID, **approval)
        try:
            assert entered.wait(timeout=THREAD_TIMEOUT)
            updating = workers.submit(registry.update_runtime, NODE_ID, heartbeat(99))
            runtime_updated = updating.result(timeout=THREAD_TIMEOUT)
        finally:
            finish.set()
        approved = approving.result(timeout=THREAD_TIMEOUT)

    assert runtime_updated.trust.version == 0
    assert runtime_updated.runtime.status is RuntimeStatus.BUSY
    assert approved.trust.version == 1
    assert approved.runtime == runtime_updated.runtime
    assert registry.get(NODE_ID) == approved


@pytest.fixture
def registry_with_observed_trust_locks(monkeypatch):
    waiting_for_trust = Event()

    class ObservedTrustLock:
        def __init__(self):
            self._lock = Lock()

        def __enter__(self):
            if not self._lock.acquire(blocking=False):
                waiting_for_trust.set()
                assert self._lock.acquire(timeout=THREAD_TIMEOUT * 2), "Trust lock timed out"

        def __exit__(self, *exc):
            self._lock.release()

    monkeypatch.setattr(node_registry_module, "Lock", ObservedTrustLock)
    observed = NodeRegistry(clock=lambda: 0)
    register_worker(observed, NODE_ID)
    register_worker(observed, OTHER_NODE_ID)
    return observed, waiting_for_trust


def test_waiting_authorization_reads_completed_revocation_without_blocking_other_node(
    registry_with_observed_trust_locks, approval, monkeypatch,
):
    registry, waiting_for_trust = registry_with_observed_trust_locks
    registry.approve_node(NODE_ID, **approval)
    revocation_entered = Event()
    finish_revocation = Event()
    original_revoke = TrustManager.revoke
    observed_snapshots = []

    def pause_revocation(self, *args, **kwargs):
        revocation_entered.set()
        assert finish_revocation.wait(timeout=THREAD_TIMEOUT * 2)
        return original_revoke(self, *args, **kwargs)

    monkeypatch.setattr(TrustManager, "revoke", pause_revocation)
    with ThreadPoolExecutor(max_workers=3) as workers:
        revocation = workers.submit(
            registry.revoke_node, NODE_ID, expected_version=1,
            revoked_by="admin-two", reason="Access withdrawn",
        )
        try:
            assert revocation_entered.wait(timeout=THREAD_TIMEOUT)
            authorization = workers.submit(
                registry.authorize_execution, NODE_ID, observed_snapshots.append,
            )
            assert waiting_for_trust.wait(timeout=THREAD_TIMEOUT)
            other_node_update = workers.submit(registry.approve_node, OTHER_NODE_ID, **approval)
            assert other_node_update.result(timeout=THREAD_TIMEOUT).trust.status is TrustStatus.TRUSTED
        finally:
            finish_revocation.set()

        revoked = revocation.result(timeout=THREAD_TIMEOUT)
        authorization.result(timeout=THREAD_TIMEOUT)

    assert revoked.trust.status is TrustStatus.REVOKED
    assert revoked.trust.version == 2
    assert observed_snapshots == [revoked]


def test_authorization_callback_is_detached_and_an_exception_releases_trust_lock(
    registry_with_observed_trust_locks, approval,
):
    registry, _ = registry_with_observed_trust_locks
    approved = registry.approve_node(NODE_ID, **approval)
    callback_entered = Event()
    finish_callback = Event()

    def reject_authorization(node):
        node.trust.allowed_data_classes.clear()
        callback_entered.set()
        assert finish_callback.wait(timeout=THREAD_TIMEOUT * 2)
        raise ValueError("Grant denied")

    with ThreadPoolExecutor(max_workers=2) as workers:
        authorization = workers.submit(registry.authorize_execution, NODE_ID, reject_authorization)
        try:
            assert callback_entered.wait(timeout=THREAD_TIMEOUT)
            other_node_update = workers.submit(registry.approve_node, OTHER_NODE_ID, **approval)
            assert other_node_update.result(timeout=THREAD_TIMEOUT).trust.status is TrustStatus.TRUSTED
        finally:
            finish_callback.set()

        with pytest.raises(ValueError, match="Grant denied"):
            authorization.result(timeout=THREAD_TIMEOUT)

    assert registry.get(NODE_ID) == approved
    revoked = registry.revoke_node(
        NODE_ID, expected_version=1, revoked_by="admin-two", reason="Access withdrawn",
    )
    assert revoked.trust.status is TrustStatus.REVOKED


def test_authorize_execution_on_missing_node_does_not_invoke_callback(registry):
    with pytest.raises(NodeNotFound) as error:
        registry.authorize_execution("missing-worker", lambda _: pytest.fail("Unexpected authorization"))

    assert error.value.node_id == "missing-worker"
