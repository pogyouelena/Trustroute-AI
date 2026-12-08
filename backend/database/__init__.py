"""SQLite database foundation for TrustRoute AI (Stage 4.6.1)."""

from backend.database.db import (
    MEMORY_PATH,
    SCHEMA_VERSION,
    Database,
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseInitializationError,
    DatabaseLocation,
    DatabaseSchemaError,
    DatabaseTransactionError,
    parse_database_url,
)
from backend.database.repository import SQLiteRepository


__all__ = [
    "Database",
    "DatabaseConfigurationError",
    "DatabaseConnectionError",
    "DatabaseError",
    "DatabaseInitializationError",
    "DatabaseLocation",
    "DatabaseSchemaError",
    "DatabaseTransactionError",
    "MEMORY_PATH",
    "SCHEMA_VERSION",
    "SQLiteRepository",
    "parse_database_url",
]
