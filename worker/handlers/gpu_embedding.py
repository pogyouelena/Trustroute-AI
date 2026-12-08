"""Real NVIDIA CUDA sentence-embedding handler for ``TaskType.EMBEDDING``.

The handler runs the multilingual ``paraphrase-multilingual-MiniLM-L12-v2``
Transformer encoder on a CUDA device. PyTorch and Transformers are imported
lazily inside ``initialize()``; importing this module never downloads or loads
a model and does not require the GPU dependencies to be installed.

There is no CPU fallback. If CUDA or the model cannot be initialized, the
handler fails closed: the HandlerRegistry excludes it from the ready startup
snapshot, CapabilityValidator marks the task type not ready, and the Worker
advertises no embedding/gpu_compute capability.

The embedding computation is the sentence-transformers contract for this
model: mean pooling over token embeddings with the attention mask, followed by
L2 normalization. It is not an LLM prompt/response flow.
"""

import math
import os

from backend.models.execution import ExecutionRequest
from backend.models.task import TaskType

from worker.capability_validation import CapabilityPolicy
from worker.executor import ExecutionError, ExecutionOutcome, InvalidTaskInput
from worker.handler_registry import (
    HandlerRegistry,
    HandlerResourceRequirements,
    HandlerSpec,
)


SCHEMA_VERSION = 1
METHOD = "cuda_transformers_mean_pool_v1"

DEFAULT_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
MODEL_NAME_ENV = "TRUSTROUTE_GPU_EMBEDDING_MODEL"
CACHE_DIR_ENV = "TRUSTROUTE_GPU_MODEL_CACHE"

EXPECTED_DIMENSIONS = 384
MAX_BATCH_SIZE = 8
MAX_TEXT_BYTES = 8192
MAX_TOKENS = 128
MIN_GPU_MEMORY_GB = 2.0

_INPUT_FIELDS = frozenset({"schema_version", "texts"})


class GpuEmbeddingUnavailable(ExecutionError):
    """CUDA or the embedding model could not be initialized."""


def _load_torch():
    import torch

    return torch


def _load_transformers():
    from transformers import AutoModel, AutoTokenizer

    return AutoModel, AutoTokenizer


def _configured_model_name(model_name):
    if model_name is not None:
        return model_name
    configured = os.environ.get(MODEL_NAME_ENV)
    if configured is not None and configured.strip():
        return configured.strip()
    return DEFAULT_MODEL_NAME


def _configured_cache_dir(cache_dir):
    if cache_dir is not None:
        return str(cache_dir)
    configured = os.environ.get(CACHE_DIR_ENV)
    if configured is not None and configured.strip():
        return configured.strip()
    return None


class GpuEmbeddingHandler:
    """CUDA-only batch embedding handler with one-time model initialization."""

    def __init__(
        self,
        *,
        model_name=None,
        cache_dir=None,
        device="cuda",
        max_batch_size=MAX_BATCH_SIZE,
        max_text_bytes=MAX_TEXT_BYTES,
        max_tokens=MAX_TOKENS,
    ):
        if type(device) is not str or not (
            device == "cuda" or device.startswith("cuda:")
        ):
            raise ValueError(
                "GPU embedding handler requires an explicit CUDA device"
            )

        if (
            type(max_batch_size) is not int
            or not 1 <= max_batch_size <= MAX_BATCH_SIZE
        ):
            raise ValueError("Invalid GPU embedding batch limit")

        if (
            type(max_text_bytes) is not int
            or not 1 <= max_text_bytes <= MAX_TEXT_BYTES
        ):
            raise ValueError("Invalid GPU embedding text size limit")

        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Invalid GPU embedding token limit")

        resolved_model_name = _configured_model_name(model_name)

        if not isinstance(resolved_model_name, str) or not resolved_model_name.strip():
            raise ValueError("Invalid GPU embedding model name")

        self._model_name = resolved_model_name.strip()
        self._display_model_name = self._model_name.rsplit("/", 1)[-1]
        self._cache_dir = _configured_cache_dir(cache_dir)
        self._device = device
        self._max_batch_size = max_batch_size
        self._max_text_bytes = max_text_bytes
        self._max_tokens = max_tokens

        self._torch = None
        self._tokenizer = None
        self._model = None
        self._device_object = None
        self._dimensions = None

    # ==================================
    # Handler Lifecycle
    # ==================================

    def initialize(self) -> None:
        """Load the model onto CUDA exactly once, or fail closed."""

        if self._model is not None and self.health_check():
            return

        self._reset()

        try:
            torch = _load_torch()
        except Exception:
            raise GpuEmbeddingUnavailable(
                "PyTorch is unavailable for GPU embedding"
            ) from None

        if not torch.cuda.is_available():
            raise GpuEmbeddingUnavailable(
                "CUDA is unavailable for GPU embedding"
            )

        try:
            device = torch.device(self._device)
        except Exception:
            raise GpuEmbeddingUnavailable(
                "Invalid GPU embedding device"
            ) from None

        if device.type != "cuda":
            raise GpuEmbeddingUnavailable(
                "GPU embedding requires a CUDA device"
            )

        try:
            AutoModel, AutoTokenizer = _load_transformers()
            tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                cache_dir=self._cache_dir,
            )
            model = AutoModel.from_pretrained(
                self._model_name,
                cache_dir=self._cache_dir,
            )
        except Exception:
            raise GpuEmbeddingUnavailable(
                "GPU embedding model initialization failed"
            ) from None

        try:
            model = model.to(device)
            model.eval()
        except Exception:
            raise GpuEmbeddingUnavailable(
                "GPU embedding model could not be moved to CUDA"
            ) from None

        if not self._model_is_entirely_on_cuda(model):
            raise GpuEmbeddingUnavailable(
                "GPU embedding model is not running on CUDA"
            )

        try:
            dimensions = int(model.config.hidden_size)
        except Exception:
            dimensions = 0

        if dimensions <= 0:
            raise GpuEmbeddingUnavailable(
                "GPU embedding model has no usable dimensions"
            )

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._device_object = device
        self._dimensions = dimensions

    def health_check(self) -> bool:
        """Cheap check that the loaded model still lives on a working CUDA device."""

        if (
            self._torch is None
            or self._tokenizer is None
            or self._model is None
        ):
            return False

        try:
            if not self._torch.cuda.is_available():
                return False
            return self._model_is_entirely_on_cuda(self._model)
        except Exception:
            return False

    def validate_input(self, grant: ExecutionRequest) -> None:
        """Validate the batch shape and text limits without running inference."""

        self._validated_texts(grant)

    # ==================================
    # Computation
    # ==================================

    def __call__(self, grant: ExecutionRequest) -> ExecutionOutcome:
        texts = self._validated_texts(grant)

        if self._model is None or not self.health_check():
            raise GpuEmbeddingUnavailable(
                "GPU embedding handler is not ready"
            )

        encoded = self._encode(texts)
        vectors = self._infer(encoded)

        return ExecutionOutcome(
            success=True,
            output={
                "schema_version": SCHEMA_VERSION,
                "model": self._display_model_name,
                "dimensions": self._dimensions,
                "normalized": True,
                "device": self._device,
                "embeddings": vectors,
            },
        )

    # ==================================
    # Input Validation
    # ==================================

    def _validated_texts(self, grant: ExecutionRequest) -> tuple[str, ...]:

        try:
            payload = grant.request.payload
        except AttributeError:
            raise InvalidTaskInput(
                "Task input must be a JSON object"
            ) from None

        if type(payload) is not dict:
            raise InvalidTaskInput("Task input must be a JSON object")

        if set(payload) != _INPUT_FIELDS:
            raise InvalidTaskInput(
                "Task input has unsupported or missing fields"
            )

        version = payload["schema_version"]

        if type(version) is not int or version != SCHEMA_VERSION:
            raise InvalidTaskInput(
                "Unsupported task input schema version"
            )

        texts = payload["texts"]

        if type(texts) is not list or not texts:
            raise InvalidTaskInput(
                "Task input texts must be a non-empty list"
            )

        if len(texts) > self._max_batch_size:
            raise InvalidTaskInput(
                "Task input exceeds the batch size limit"
            )

        checked = []

        for text in texts:

            if type(text) is not str or not text:
                raise InvalidTaskInput(
                    "Task input texts must be non-empty strings"
                )

            try:
                encoded = text.encode("utf-8")
            except UnicodeEncodeError:
                raise InvalidTaskInput(
                    "Task input contains invalid Unicode"
                ) from None

            if len(encoded) > self._max_text_bytes:
                raise InvalidTaskInput(
                    "Task input text exceeds the UTF-8 size limit"
                )

            checked.append(text)

        return tuple(checked)

    # ==================================
    # Tokenization and Inference
    # ==================================

    def _encode(self, texts: tuple[str, ...]) -> dict:

        try:
            encoded = self._tokenizer(
                texts,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
        except Exception:
            raise ExecutionError(
                "GPU embedding execution failed"
            ) from None

        token_count = encoded["input_ids"].shape[-1]

        if token_count > self._max_tokens:
            # Explicitly reject instead of silently truncating the input.
            raise InvalidTaskInput(
                "Task input exceeds the model token limit"
            )

        return encoded

    def _infer(self, encoded: dict) -> list[list[float]]:
        torch = self._torch

        try:
            inputs = {
                name: value.to(self._device_object)
                for name, value in encoded.items()
            }

            with torch.inference_mode():
                outputs = self._model(**inputs)
                hidden = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(
                    hidden.dtype
                )
                pooled = (
                    hidden * mask
                ).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normalized = torch.nn.functional.normalize(
                    pooled, p=2, dim=1
                )

            vectors = normalized.detach().to(
                "cpu", dtype=torch.float32
            ).tolist()
        except torch.cuda.OutOfMemoryError:
            self._release_gpu_memory()
            raise ExecutionError(
                "GPU execution failed: out of memory"
            ) from None
        except Exception:
            raise ExecutionError("GPU execution failed") from None

        self._validate_vectors(vectors, expected_count=len(encoded["input_ids"]))
        return vectors

    def _validate_vectors(self, vectors, *, expected_count: int) -> None:

        if len(vectors) != expected_count:
            raise ExecutionError("GPU embedding output is incomplete")

        for vector in vectors:

            if len(vector) != self._dimensions:
                raise ExecutionError(
                    "GPU embedding output has an unexpected dimension"
                )

            if not all(
                type(value) is float and math.isfinite(value)
                for value in vector
            ):
                raise ExecutionError(
                    "GPU embedding output contains a non-finite value"
                )

    # ==================================
    # Internal Helpers
    # ==================================

    @staticmethod
    def _model_is_entirely_on_cuda(model) -> bool:
        try:
            devices = {
                parameter.device.type for parameter in model.parameters()
            }
        except Exception:
            return False
        return devices == {"cuda"}

    def _release_gpu_memory(self) -> None:
        try:
            if self._torch is not None:
                self._torch.cuda.empty_cache()
        except Exception:
            pass

    def _reset(self) -> None:
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._device_object = None
        self._dimensions = None


def create_gpu_embedding_handler_registry(
    *,
    model_name=None,
    cache_dir=None,
    device="cuda",
    max_batch_size=MAX_BATCH_SIZE,
    max_tokens=MAX_TOKENS,
) -> HandlerRegistry:
    """Build an explicit Registry containing only the CUDA embedding handler.

    Constructing the Registry runs the handler's initialization immediately,
    so an unavailable CUDA environment fails closed: the handler is excluded
    from the ready startup snapshot and no capability can be advertised.
    Model options can also come from ``TRUSTROUTE_GPU_EMBEDDING_MODEL`` and
    ``TRUSTROUTE_GPU_MODEL_CACHE`` when not passed explicitly.
    """

    handler = GpuEmbeddingHandler(
        model_name=model_name,
        cache_dir=cache_dir,
        device=device,
        max_batch_size=max_batch_size,
        max_tokens=max_tokens,
    )

    return HandlerRegistry((
        HandlerSpec(
            task_type=TaskType.EMBEDDING,
            capabilities=("embedding", "gpu_compute"),
            handler=handler,
            resource_requirements=HandlerResourceRequirements(
                requires_gpu=True,
                min_gpu_memory_gb=MIN_GPU_MEMORY_GB,
            ),
            initialize=handler.initialize,
            health_check=handler.health_check,
            validate_input=handler.validate_input,
        ),
    ))


def create_gpu_embedding_capability_policy() -> CapabilityPolicy:
    """Build the explicit capability policy for the CUDA embedding handler."""

    return CapabilityPolicy(
        task_capabilities={
            TaskType.EMBEDDING: ("embedding",),
        },
        resource_capabilities={
            TaskType.EMBEDDING: ("gpu_compute",),
        },
    )
