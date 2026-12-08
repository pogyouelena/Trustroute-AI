"""Deterministic CPU text-sentiment classification handler.

The handler is a local rule-based lexicon classifier. It uses only the Python
standard library, performs no file, network, subprocess, or dynamic-code
access, and never logs or returns the original input text.

Input schema (version 1)::

    {"schema_version": 1, "text": "The service is excellent and reliable."}

Output schema (version 1)::

    {
        "schema_version": 1,
        "label": "positive",
        "scores": {"positive": 2, "negative": 0},
        "token_count": 7,
        "matched_terms": {"positive": ["excellent", "reliable"], "negative": []},
        "method": "cpu_lexicon_v1"
    }
"""

import re

from backend.models.execution import ExecutionRequest
from backend.models.task import TaskType

from worker.capability_validation import CapabilityPolicy
from worker.executor import ExecutionOutcome, InvalidTaskInput
from worker.handler_registry import HandlerRegistry, HandlerSpec


SCHEMA_VERSION = 1
METHOD = "cpu_lexicon_v1"

MAX_INPUT_BYTES = 16 * 1024
MAX_TOKEN_COUNT = 512
MAX_MATCHED_TERMS = 10

POSITIVE_TERMS = frozenset({
    "good",
    "great",
    "excellent",
    "happy",
    "love",
    "useful",
    "reliable",
    "fast",
    "safe",
    "success",
})

NEGATIVE_TERMS = frozenset({
    "bad",
    "poor",
    "terrible",
    "unhappy",
    "hate",
    "useless",
    "unreliable",
    "slow",
    "unsafe",
    "failure",
})

_INPUT_FIELDS = frozenset({"schema_version", "text"})
_TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _tokenize(text):
    """Lowercase and tokenize ASCII English words without executing anything."""

    return _TOKEN_PATTERN.findall(text.lower())


class CpuSentimentClassificationHandler:
    """Local deterministic sentiment classifier for ``TaskType.CLASSIFICATION``.

    The classify step is a fixed lexicon comparison, not a trained machine
    learning model and not an LLM. Equal positive and negative hit counts
    produce ``neutral``.
    """

    def validate_input(self, grant: ExecutionRequest) -> None:
        """Validate one authorized task's payload without running the classifier."""

        self._validated_payload(grant)

    def __call__(self, grant: ExecutionRequest) -> ExecutionOutcome:
        payload = self._validated_payload(grant)
        text = payload["text"]
        tokens = _tokenize(text)
        return ExecutionOutcome(
            success=True,
            output=self._classify(text, tokens),
        )

    @staticmethod
    def _validated_payload(grant: ExecutionRequest) -> dict:
        """Return the validated payload without modifying it."""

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

        # bool is an int subclass; reject it explicitly for the version field.
        if type(version) is not int or version != SCHEMA_VERSION:
            raise InvalidTaskInput(
                "Unsupported task input schema version"
            )

        text = payload["text"]

        if type(text) is not str or not text:
            raise InvalidTaskInput(
                "Task input text must be a non-empty string"
            )

        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError:
            raise InvalidTaskInput(
                "Task input contains invalid Unicode"
            ) from None

        if len(encoded) > MAX_INPUT_BYTES:
            raise InvalidTaskInput(
                "Task input exceeds the 16 KiB limit"
            )

        if len(_tokenize(text)) > MAX_TOKEN_COUNT:
            raise InvalidTaskInput(
                "Task input exceeds the token limit"
            )

        return payload

    @staticmethod
    def _classify(text: str, tokens: list[str]) -> dict:
        positive_hits = [
            token for token in tokens if token in POSITIVE_TERMS
        ]
        negative_hits = [
            token for token in tokens if token in NEGATIVE_TERMS
        ]

        if len(positive_hits) > len(negative_hits):
            label = "positive"
        elif len(negative_hits) > len(positive_hits):
            label = "negative"
        else:
            label = "neutral"

        return {
            "schema_version": SCHEMA_VERSION,
            "label": label,
            "scores": {
                "positive": len(positive_hits),
                "negative": len(negative_hits),
            },
            "token_count": len(tokens),
            "matched_terms": {
                "positive": sorted(set(positive_hits))[:MAX_MATCHED_TERMS],
                "negative": sorted(set(negative_hits))[:MAX_MATCHED_TERMS],
            },
            "method": METHOD,
        }


def create_cpu_handler_registry() -> HandlerRegistry:
    """Build the explicit Registry containing only the CPU sentiment handler."""

    handler = CpuSentimentClassificationHandler()

    return HandlerRegistry((
        HandlerSpec(
            task_type=TaskType.CLASSIFICATION,
            capabilities=("classification", "cpu_compute"),
            handler=handler,
            validate_input=handler.validate_input,
        ),
    ))


def create_cpu_capability_policy() -> CapabilityPolicy:
    """Build the explicit, non-default capability policy for the CPU handler."""

    return CapabilityPolicy(
        task_capabilities={
            TaskType.CLASSIFICATION: ("classification",),
        },
        resource_capabilities={
            TaskType.CLASSIFICATION: ("cpu_compute",),
        },
    )
