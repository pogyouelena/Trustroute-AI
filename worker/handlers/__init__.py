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
from worker.handlers.gpu_embedding import (
    DEFAULT_MODEL_NAME,
    EXPECTED_DIMENSIONS,
    GpuEmbeddingHandler,
    GpuEmbeddingUnavailable,
    MAX_BATCH_SIZE,
    MAX_TEXT_BYTES,
    MIN_GPU_MEMORY_GB,
    create_gpu_embedding_capability_policy,
    create_gpu_embedding_handler_registry,
)


__all__ = [
    "CpuSentimentClassificationHandler",
    "DEFAULT_MODEL_NAME",
    "EXPECTED_DIMENSIONS",
    "GpuEmbeddingHandler",
    "GpuEmbeddingUnavailable",
    "MAX_BATCH_SIZE",
    "MAX_INPUT_BYTES",
    "MAX_MATCHED_TERMS",
    "MAX_TEXT_BYTES",
    "MAX_TOKEN_COUNT",
    "METHOD",
    "MIN_GPU_MEMORY_GB",
    "SCHEMA_VERSION",
    "create_cpu_capability_policy",
    "create_cpu_handler_registry",
    "create_gpu_embedding_capability_policy",
    "create_gpu_embedding_handler_registry",
]
