
import time

from threading import RLock
from typing import Callable

from backend.models.identity import NodeIdentity
from backend.models.node import ComputeNode

from backend.models.runtime_state import (
    ResourceSnapshot
)

from backend.monitoring.runtime_manager import (
    RuntimeManager
)


class NodeRegistry:
    """Thread-safe in-memory compute node registry."""

    def __init__(
        self,
        heartbeat_timeout: float = 15.0,
        clock: Callable[[], float] = time.monotonic
    ):

        self._nodes: dict[str, ComputeNode] = {}

        self._heartbeat_times: dict[str, float] = {}

        self._lock = RLock()

        self._clock = clock

        self._heartbeat_timeout = heartbeat_timeout

        self._runtime_manager = RuntimeManager()

    def register(
        self,
        identity: NodeIdentity
    ) -> ComputeNode:

        with self._lock:

            node_id = identity.node_id

            if node_id in self._nodes:
                raise ValueError(
                    f"Node already exists: {node_id}"
                )

            node = ComputeNode(
                identity=identity.model_copy(deep=True)
            )

            self._nodes[node_id] = node

            return node.model_copy(deep=True)

    def _refresh_runtime(self, node_id: str):

        node = self._nodes.get(node_id)

        if node is None:
            return

        last_seen = self._heartbeat_times.get(node_id)

        if last_seen is None:
            return

        elapsed = self._clock() - last_seen

        if elapsed >= self._heartbeat_timeout:

            node.runtime = (
                self._runtime_manager.mark_offline(
                    node.runtime
                )
            )

    def update_runtime(
        self,
        node_id: str,
        metrics: ResourceSnapshot
    ) -> ComputeNode:

        with self._lock:

            node = self._nodes.get(node_id)

            if node is None:
                raise KeyError(node_id)

            self._refresh_runtime(node_id)

            node.runtime = self._runtime_manager.update(
                current=node.runtime,
                metrics=metrics,
                node_type=node.identity.node_type
            )

            self._heartbeat_times[node_id] = (
                self._clock()
            )

            return node.model_copy(deep=True)

    def get(
        self,
        node_id: str
    ) -> ComputeNode | None:

        with self._lock:

            self._refresh_runtime(node_id)

            node = self._nodes.get(node_id)

            if node is None:
                return None

            return node.model_copy(deep=True)

    def list_nodes(self) -> list[ComputeNode]:

        with self._lock:

            for node_id in self._nodes:

                self._refresh_runtime(node_id)

            return [
                node.model_copy(deep=True)
                for node in self._nodes.values()
            ]

    def count(self) -> int:

        with self._lock:
            return len(self._nodes)
