
import time

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from threading import Lock, RLock

from backend.database.repository import (
    RepositoryDuplicateNode,
    RepositoryVersionConflict,
    SQLiteRepository,
)
from backend.models.identity import NodeIdentity
from backend.models.node import ComputeNode

from backend.models.runtime_state import (
    ResourceSnapshot,
    RuntimeStatus,
)
from backend.models.trust_state import DataClassification, NodeTrust, TrustStatus
from backend.security.identity import registration_digest

from backend.monitoring.runtime_manager import (
    RuntimeManager
)
from backend.security.trust_manager import InvalidTrustConfiguration, TrustManager


class NodeNotFound(KeyError):
    """The trust update targets an unregistered node."""

    def __init__(self, node_id: str):
        super().__init__(node_id)
        self.node_id = node_id


class VersionConflict(ValueError):
    """The expected trust version no longer matches the stored version."""

    def __init__(self, node_id: str, expected_version: int, actual_version: int):
        super().__init__(
            f"Trust version conflict for {node_id}: "
            f"expected {expected_version}, current {actual_version}"
        )
        self.node_id = node_id
        self.expected_version = expected_version
        self.actual_version = actual_version


@dataclass
class TrustUpdateObservation:
    """The pre-update trust state observed under the node lock for one operation."""

    previous_status: TrustStatus | None = None
    previous_version: int | None = None


class NodeRegistry:
    """Thread-safe in-memory compute node registry."""

    def __init__(
        self,
        heartbeat_timeout: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        *,
        repository: SQLiteRepository | None = None,
    ):

        if repository is not None and not isinstance(repository, SQLiteRepository):
            raise TypeError("repository must be a SQLiteRepository")

        self._nodes: dict[str, ComputeNode] = {}
        self._trust_locks: dict[str, Lock] = {}

        self._heartbeat_times: dict[str, float] = {}

        self._lock = RLock()

        self._clock = clock

        self._heartbeat_timeout = heartbeat_timeout

        self._runtime_manager = RuntimeManager()
        self._trust_manager = TrustManager()
        self._repository = repository
        self._recovered_node_ids: set[str] = set()

    @property
    def repository(self) -> SQLiteRepository | None:
        return self._repository

    def hydrate(self) -> list[ComputeNode]:
        """Restore persisted nodes with Runtime forced OFFLINE.

        Trust (including status, version, expiration, and allowed classes) is
        restored exactly. Runtime metrics are retained only as diagnostics;
        heartbeat timers are reset and no recovered node is executable until a
        fresh authenticated heartbeat.
        """

        if self._repository is None:
            return []

        persisted = self._repository.load_nodes()
        recovered: dict[str, ComputeNode] = {}

        for node in persisted:
            offline_runtime = node.runtime.model_copy(update={
                "status": RuntimeStatus.OFFLINE,
                "reason": "Controller restart; awaiting heartbeat",
                "updated_at": datetime.now(timezone.utc),
            })
            recovered[node.identity.node_id] = node.model_copy(update={
                "runtime": offline_runtime,
            })

        # Persist the forced-OFFLINE diagnostics before publishing them in
        # memory, so a failed write cannot result in stale ONLINE state being
        # treated as durable.
        for node in recovered.values():
            self._repository.save_runtime(
                node.identity.node_id,
                node.runtime,
                last_heartbeat_at=node.runtime.last_heartbeat,
            )

        with self._lock:
            self._nodes = recovered
            self._trust_locks = {
                node_id: Lock() for node_id in recovered
            }
            self._heartbeat_times.clear()
            self._recovered_node_ids = set(recovered)

        return [
            node.model_copy(deep=True) for node in recovered.values()
        ]

    def register(
        self,
        identity: NodeIdentity
    ) -> ComputeNode:

        with self._lock:

            node_id = identity.node_id
            existing = self._nodes.get(node_id)

            if existing is not None:
                # After a Controller restart, a Worker with the same signed
                # registration digest reconnects once without a new trust
                # decision. A duplicate registration in the same Controller
                # lifetime remains rejected, as before.
                if (
                    self._repository is not None
                    and node_id in self._recovered_node_ids
                    and registration_digest(existing.identity)
                    == registration_digest(identity)
                ):
                    self._recovered_node_ids.discard(node_id)
                    return existing.model_copy(deep=True)

                raise ValueError(
                    f"Node already exists: {node_id}"
                )

            node = ComputeNode(
                identity=identity.model_copy(deep=True)
            )

            if self._repository is not None:
                try:
                    self._repository.save_node(node)
                except RepositoryDuplicateNode:
                    raise ValueError(
                        f"Node already exists: {node_id}"
                    ) from None

            self._trust_locks[node_id] = Lock()
            self._nodes[node_id] = node
            self._recovered_node_ids.discard(node_id)

            return node.model_copy(deep=True)

    def approve_node(
        self,
        node_id: str,
        *,
        expected_version: int,
        approved_by: str,
        allowed_data_classes: Iterable[DataClassification | str],
        expires_at: datetime,
        reason: str = "Node approved",
        observation: TrustUpdateObservation | None = None,
    ) -> ComputeNode:
        return self._update_trust(
            node_id,
            expected_version,
            partial(
                self._trust_manager.approve,
                approved_by=approved_by,
                allowed_data_classes=allowed_data_classes,
                expires_at=expires_at,
                reason=reason,
            ),
            observation=observation,
        )

    def reject_node(
        self,
        node_id: str,
        *,
        expected_version: int,
        rejected_by: str,
        reason: str,
        observation: TrustUpdateObservation | None = None,
    ) -> ComputeNode:
        return self._update_trust(
            node_id,
            expected_version,
            partial(self._trust_manager.reject, rejected_by=rejected_by, reason=reason),
            observation=observation,
        )

    def request_review(
        self,
        node_id: str,
        *,
        expected_version: int,
        requested_by: str,
        reason: str = "Re-review requested",
        observation: TrustUpdateObservation | None = None,
    ) -> ComputeNode:
        return self._update_trust(
            node_id,
            expected_version,
            partial(
                self._trust_manager.request_review,
                requested_by=requested_by,
                reason=reason,
            ),
            observation=observation,
        )

    def revoke_node(
        self,
        node_id: str,
        *,
        expected_version: int,
        revoked_by: str,
        reason: str,
        observation: TrustUpdateObservation | None = None,
    ) -> ComputeNode:
        return self._update_trust(
            node_id,
            expected_version,
            partial(self._trust_manager.revoke, revoked_by=revoked_by, reason=reason),
            observation=observation,
        )

    def authorize_execution(
        self,
        node_id: str,
        authorize: Callable[[ComputeNode], None],
        *,
        refresh_runtime: bool = True,
    ) -> None:
        """Run a bounded internal authorization against a fresh snapshot.

        The callback runs with the node's trust lock held. The Dispatcher may
        commit the grant in memory and perform a short SQLite transaction before
        releasing the lock. A concurrent revocation can only take effect before
        the check or after publication of the grant. The callback must avoid
        network or model work and reentry into trust operations.

        Start holds AttemptRegistry coordination before entering this method.
        The callback acquires TaskService and the per-task lock before SQLite.
        Repository transactions do not acquire application locks.
        """
        with self._lock:
            trust_lock = self._trust_locks.get(node_id)
            if trust_lock is None:
                raise NodeNotFound(node_id)

        with trust_lock:
            node = self.get(node_id) if refresh_runtime else self.get_live_snapshot(node_id)
            if node is None:
                raise NodeNotFound(node_id)
            authorize(node)

    def _update_trust(
        self,
        node_id: str,
        expected_version: int,
        transition: Callable[[NodeTrust], NodeTrust],
        *,
        observation: TrustUpdateObservation | None = None,
    ) -> ComputeNode:
        if observation is not None:
            observation.previous_status = None
            observation.previous_version = None
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                raise NodeNotFound(node_id)
            trust_lock = self._trust_locks[node_id]

        # Wait for the node lock without holding the registry lock.
        with trust_lock:
            with self._lock:
                current_trust = node.trust

            if observation is not None:
                observation.previous_status = current_trust.status
                observation.previous_version = current_trust.version

            if type(expected_version) is not int or expected_version < 0:
                raise InvalidTrustConfiguration(
                    "expected_version must be a non-negative integer"
                )
            if current_trust.version != expected_version:
                raise VersionConflict(node_id, expected_version, current_trust.version)

            updated_trust = transition(current_trust.model_copy(deep=True))

            if self._repository is not None:
                try:
                    self._repository.save_trust(
                        node_id,
                        updated_trust,
                        expected_version=current_trust.version,
                    )
                except RepositoryVersionConflict as error:
                    raise VersionConflict(
                        node_id,
                        error.expected_version,
                        error.actual_version,
                    ) from None

            with self._lock:
                # Build the detached response using the latest runtime before committing.
                snapshot = node.model_copy(deep=True)
                snapshot.trust = updated_trust.model_copy(deep=True)
                node.trust = updated_trust
                return snapshot

    def _heartbeat_timed_out(self, node_id: str) -> bool:
        last_seen = self._heartbeat_times.get(node_id)
        return last_seen is not None and self._clock() - last_seen >= self._heartbeat_timeout

    def _refresh_runtime(self, node_id: str):
        node = self._nodes.get(node_id)
        if node is not None and self._heartbeat_timed_out(node_id):
            node.runtime = self._runtime_manager.mark_offline(node.runtime)

    def update_runtime(
        self,
        node_id: str,
        metrics: ResourceSnapshot
    ) -> ComputeNode:

        with self._lock:

            node = self._nodes.get(node_id)

            if node is None:
                raise KeyError(node_id)

            original_runtime = node.runtime.model_copy(deep=True)

            try:
                self._refresh_runtime(node_id)

                updated_runtime = self._runtime_manager.update(
                    current=node.runtime,
                    metrics=metrics,
                    node_type=node.identity.node_type
                )

                if self._repository is not None:
                    self._repository.save_runtime(
                        node_id,
                        updated_runtime,
                        last_heartbeat_at=datetime.now(timezone.utc),
                    )
            except Exception:
                node.runtime = original_runtime
                raise

            node.runtime = updated_runtime

            self._heartbeat_times[node_id] = (
                self._clock()
            )

            return node.model_copy(deep=True)

    def get(
        self,
        node_id: str,
        *,
        refresh_runtime: bool = True,
    ) -> ComputeNode | None:

        with self._lock:

            if refresh_runtime:
                self._refresh_runtime(node_id)

            node = self._nodes.get(node_id)

            if node is None:
                return None

            return node.model_copy(deep=True)

    def get_live_snapshot(self, node_id: str) -> ComputeNode | None:
        """Read a detached snapshot with heartbeat expiry applied only to the copy."""
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return None
            snapshot = node.model_copy(deep=True)
            heartbeat_timed_out = self._heartbeat_timed_out(node_id)

        if heartbeat_timed_out:
            snapshot.runtime = self._runtime_manager.mark_offline(snapshot.runtime)
        return snapshot

    def list_nodes(self, *, refresh_runtime: bool = True) -> list[ComputeNode]:

        with self._lock:

            if refresh_runtime:
                for node_id in self._nodes:
                    self._refresh_runtime(node_id)

            return [
                node.model_copy(deep=True)
                for node in self._nodes.values()
            ]

    def count(self) -> int:

        with self._lock:
            return len(self._nodes)
