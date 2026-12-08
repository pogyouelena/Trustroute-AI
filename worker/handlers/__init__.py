"""Explicitly configured local computation handlers.

Handlers are opt-in building blocks. Importing this package performs no
registration and enables no capability; a Worker must construct a Registry and
CapabilityPolicy and inject them explicitly.
"""

from worker.handlers.cpu_classification import (
    MAX_INPUT_BYTES,
    MAX_MATCHED_TERMS,
    MAX_TOKEN_COUNT,
    METHOD,
    SCHEMA_VERSION,
    CpuSentimentClassificationHandler,
    create_cpu_capability_policy,
    create_cpu_handler_registry,
)


__all__ = [
    "CpuSentimentClassificationHandler",
    "MAX_INPUT_BYTES",
    "MAX_MATCHED_TERMS",
    "MAX_TOKEN_COUNT",
    "METHOD",
    "SCHEMA_VERSION",
    "create_cpu_capability_policy",
    "create_cpu_handler_registry",
]
