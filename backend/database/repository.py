"""Foundation for typed SQLite repositories.

This stage exposes only infrastructure: initialization, schema/version
access, safe transaction access, and thin statement helpers. Business-state
repository methods are added in later stages.
"""

import sqlite3

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backend.database.db import (
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
)
from backend.core.config import load_database_url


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
        """Create a repository only when DATABASE_URL is explicitly configured.

        Persistence remains opt-in. An absent/blank DATABASE_URL raises
        ``DatabaseConfigurationError`` instead of silently choosing a database.
        """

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
        """Expose one safe database transaction to future typed methods."""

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

    def __enter__(self) -> "SQLiteRepository":
        return self.initialize()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
