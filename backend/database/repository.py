"""Typed SQLite repository foundation for TrustRoute AI.

Stage 4.6.2 adds Node, Trust, and Runtime persistence. Task, Attempt, Receipt,
and Audit persistence are intentionally out of scope.

The repository never accepts or stores Worker secrets, HMAC material, API
keys, or administrator tokens. It serializes only the canonical Pydantic
models already used by the in-memory registries.
"""

import sqlite3

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.core.config import load_database_url
from backend.database.db import (
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
    DatabaseError,
)
from backend.models.identity import NodeIdentity
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime
from backend.models.trust_state import NodeTrust


class RepositoryError(DatabaseError):
    """Base class for typed repository failures."""


class RepositoryDataError(RepositoryError):
    """A persisted record is corrupt or incompatible with current models."""


class RepositoryNodeNotFound(RepositoryError):
    """The requested node is not persisted."""

    def __init__(self, node_id: str):
        super().__init__(f"Persisted node not found: {node_id}")
        self.node_id = node_id


class RepositoryDuplicateNode(RepositoryError):
    """A node with this ID already has a persisted record."""

    def __init__(self, node_id: str):
        super().__init__(f"Persisted node already exists: {node_id}")
        self.node_id = node_id


class RepositoryVersionConflict(RepositoryError):
    """An optimistic Trust-version update lost a race or observed stale data."""

    def __init__(self, node_id: str, expected_version: int, actual_version: int):
        super().__init__(
            f"Persisted trust version conflict for {node_id}: "
            f"expected {expected_version}, current {actual_version}"
        )
        self.node_id = node_id
        self.expected_version = expected_version
        self.actual_version = actual_version


def _utc_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise RepositoryDataError("Timestamp must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat()


def _validate_model_instance(value: object, expected_type, label: str):
    if not isinstance(value, expected_type):
        raise RepositoryDataError(f"Invalid {label} model")
    return value


class SQLiteRepository:
    """Minimal repository facade over one ``Database`` instance."""

    def __init__(self, database: Database):
        if not isinstance(database, Database):
            raise TypeError("A Database instance is required")
        self._database = database

    @classmethod
    def from_url(
        cls,
        url: object,
        *,
        base_dir: Path | None = None,
        busy_timeout_ms: int = 5000,
        synchronous: str = "FULL",
    ) -> "SQLiteRepository":
        return cls(Database.from_url(
            url,
            base_dir=base_dir,
            busy_timeout_ms=busy_timeout_ms,
            synchronous=synchronous,
        ))

    @classmethod
    def from_config(
        cls,
        *,
        base_dir: Path | None = None,
        busy_timeout_ms: int = 5000,
        synchronous: str = "FULL",
    ) -> "SQLiteRepository":
        """Create a repository only when DATABASE_URL is explicitly configured."""

        url = load_database_url()
        if url is None:
            raise DatabaseConfigurationError("Database persistence is not configured")
        return cls.from_url(
            url,
            base_dir=base_dir,
            busy_timeout_ms=busy_timeout_ms,
            synchronous=synchronous,
        )

    @property
    def database(self) -> Database:
        return self._database

    @property
    def schema_version(self) -> int:
        return self._database.schema_version

    @property
    def is_initialized(self) -> bool:
        try:
            return (
                self._database.connected
                and self._database.schema_version == SCHEMA_VERSION
            )
        except Exception:
            return False

    def initialize(self) -> "SQLiteRepository":
        self._database.initialize()
        return self

    def close(self) -> None:
        self._database.close()

    @contextmanager
    def transaction(self) -> Iterator["SQLiteRepository"]:
        """Expose one safe database transaction to typed methods."""

        with self._database.transaction():
            yield self

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> sqlite3.Cursor:
        return self._database.execute(sql, parameters)

    def executemany(
        self,
        sql: str,
        parameters: Sequence[Sequence[Any]],
    ) -> sqlite3.Cursor:
        return self._database.executemany(sql, parameters)

    def fetchone(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> tuple[Any, ...] | None:
        return self._database.fetchone(sql, parameters)

    def fetchall(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[tuple[Any, ...]]:
        return self._database.fetchall(sql, parameters)

    # ==================================
    # Node persistence (Stage 4.6.2)
    # ==================================

    def save_node(
        self,
        node: ComputeNode,
        *,
        last_heartbeat_at: datetime | None = None,
    ) -> ComputeNode:
        """Insert one complete non-secret node snapshot.

        The initial Runtime is normally OFFLINE. Duplicate node IDs raise
        ``RepositoryDuplicateNode`` rather than overwriting existing state.
        """

        node = _validate_model_instance(node, ComputeNode, "node")
        node_id = node.identity.node_id
        now = datetime.now(timezone.utc)

        try:
            with self.transaction():
                self.execute(
                    """
                    INSERT INTO nodes (
                        node_id, identity_json, trust_json, runtime_json,
                        runtime_status, trust_version, registered_at,
                        updated_at, last_heartbeat_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node_id,
                        node.identity.model_dump_json(),
                        node.trust.model_dump_json(),
                        node.runtime.model_dump_json(),
                        node.runtime.status.value,
                        node.trust.version,
                        _utc_timestamp(node.identity.created_at),
                        _utc_timestamp(now),
                        _utc_timestamp(last_heartbeat_at),
                    ),
                )
        except sqlite3.IntegrityError:
            raise RepositoryDuplicateNode(node_id) from None

        return node.model_copy(deep=True)

    def get_node(self, node_id: str) -> ComputeNode | None:
        row = self.fetchone(
            """
            SELECT node_id, identity_json, trust_json, runtime_json,
                   runtime_status, trust_version
            FROM nodes
            WHERE node_id = ?
            """,
            (node_id,),
        )
        if row is None:
            return None
        return self._node_from_row(row)

    def list_nodes(self) -> list[ComputeNode]:
        rows = self.fetchall(
            """
            SELECT node_id, identity_json, trust_json, runtime_json,
                   runtime_status, trust_version
            FROM nodes
            ORDER BY node_id ASC
            """
        )
        return [self._node_from_row(row) for row in rows]

    def load_nodes(self) -> list[ComputeNode]:
        """Alias for the startup hydration path."""

        return self.list_nodes()

    def save_trust(
        self,
        node_id: str,
        trust: NodeTrust,
        *,
        expected_version: int,
    ) -> NodeTrust:
        """Persist Trust conditionally on the expected optimistic version."""

        _validate_model_instance(trust, NodeTrust, "trust")
        if type(expected_version) is not int or expected_version < 0:
            raise RepositoryDataError("Invalid expected trust version")

        now = datetime.now(timezone.utc)

        with self.transaction():
            row = self.fetchone(
                "SELECT trust_version FROM nodes WHERE node_id = ?",
                (node_id,),
            )
            if row is None:
                raise RepositoryNodeNotFound(node_id)

            actual_version = row[0]
            if type(actual_version) is not int or actual_version < 0:
                raise RepositoryDataError("Invalid persisted trust version")

            if actual_version != expected_version:
                raise RepositoryVersionConflict(
                    node_id, expected_version, actual_version,
                )

            cursor = self.execute(
                """
                UPDATE nodes
                SET trust_json = ?, trust_version = ?, updated_at = ?
                WHERE node_id = ? AND trust_version = ?
                """,
                (
                    trust.model_dump_json(),
                    trust.version,
                    _utc_timestamp(now),
                    node_id,
                    expected_version,
                ),
            )

            if cursor.rowcount != 1:
                row = self.fetchone(
                    "SELECT trust_version FROM nodes WHERE node_id = ?",
                    (node_id,),
                )
                if row is None:
                    raise RepositoryNodeNotFound(node_id)
                raise RepositoryVersionConflict(
                    node_id, expected_version, row[0],
                )

        return trust.model_copy(deep=True)

    def save_runtime(
        self,
        node_id: str,
        runtime: NodeRuntime,
        *,
        last_heartbeat_at: datetime | None = None,
    ) -> NodeRuntime:
        """Persist a Runtime snapshot without touching Trust state or version."""

        _validate_model_instance(runtime, NodeRuntime, "runtime")
        now = datetime.now(timezone.utc)

        with self.transaction():
            cursor = self.execute(
                """
                UPDATE nodes
                SET runtime_json = ?, runtime_status = ?, updated_at = ?,
                    last_heartbeat_at = ?
                WHERE node_id = ?
                """,
                (
                    runtime.model_dump_json(),
                    runtime.status.value,
                    _utc_timestamp(now),
                    _utc_timestamp(last_heartbeat_at),
                    node_id,
                ),
            )

            if cursor.rowcount != 1:
                raise RepositoryNodeNotFound(node_id)

        return runtime.model_copy(deep=True)

    @staticmethod
    def _node_from_row(row) -> ComputeNode:
        node_id, identity_json, trust_json, runtime_json, runtime_status, trust_version = row

        try:
            identity = NodeIdentity.model_validate_json(identity_json)
            trust = NodeTrust.model_validate_json(trust_json)
            runtime = NodeRuntime.model_validate_json(runtime_json)
        except (ValueError, TypeError):
            raise RepositoryDataError("Persisted node record is invalid") from None

        if identity.node_id != node_id:
            raise RepositoryDataError("Persisted node identity does not match its key")
        if type(trust_version) is not int or trust.version != trust_version:
            raise RepositoryDataError("Persisted trust version is inconsistent")
        if trust.version < 0:
            raise RepositoryDataError("Persisted trust version is invalid")
        if (
            not isinstance(runtime_status, str)
            or runtime.status.value != runtime_status
        ):
            raise RepositoryDataError("Persisted runtime status is inconsistent")

        try:
            return ComputeNode(
                identity=identity,
                trust=trust,
                runtime=runtime,
            )
        except ValueError:
            raise RepositoryDataError("Persisted node record is incompatible") from None

    def __enter__(self) -> "SQLiteRepository":
        return self.initialize()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
