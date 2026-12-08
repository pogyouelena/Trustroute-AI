"""Deterministic, metadata-only task data classification with fail-closed scanning.

This module provides a transparent, rule-based classifier for task payloads.
It inspects **structured field names only** (JSON object keys, recursively).
It does not read, tokenize, or interpret field values, and it does not call an
LLM or any external service. Therefore it can detect declared structured
metadata such as sensitive key names, but it explicitly does **not** claim to
have inspected arbitrary free-text content.

Scan boundaries are fail-closed:

* At most ``MAX_SCAN_DEPTH`` container nesting levels are inspected (the root
  container is depth 0).
* At most ``MAX_SCAN_NODES`` containers are visited.
* If any non-empty container would have to be inspected beyond either limit,
  ``ClassificationLimitExceeded`` is raised. No partial result is returned,
  even if a sensitive field was already found.
* Empty containers beyond the depth limit contain nothing to scan and are
  safely skipped.

Classification result:
    effective_class = max(declared_class, metadata_inferred_class)

A declared lower class can never silently downgrade the metadata-derived
class. The declared class may be higher than the metadata-derived class and is
preserved.
"""

import re

from dataclasses import dataclass

from backend.models.trust_state import (
    DATA_CLASS_LEVELS,
    DataClassification,
    data_class_rank,
    most_restrictive_data_class,
)


MAX_SCAN_DEPTH = 8
MAX_SCAN_NODES = 10_000
MAX_MATCHED_FIELDS = 20

# Field-name tokens that indicate a restricted sensitivity level.
RESTRICTED_FIELD_TOKENS = frozenset({
    "password",
    "passwd",
    "passphrase",
    "secret",
    "apikey",
    "ssn",
    "itin",
    "cvv",
    "cvc",
    "passport",
    "iban",
    "biometric",
    "genetic",
})

# Multi-token field names that indicate a restricted sensitivity level.
RESTRICTED_FIELD_PHRASES = frozenset({
    ("api", "key"),
    ("access", "token"),
    ("refresh", "token"),
    ("auth", "token"),
    ("bearer", "token"),
    ("private", "key"),
    ("client", "secret"),
    ("credit", "card"),
    ("card", "number"),
    ("cvv", "code"),
    ("security", "code"),
    ("routing", "number"),
    ("bank", "account"),
    ("medical", "record"),
    ("health", "record"),
    ("national", "id"),
    ("tax", "id"),
    ("social", "security"),
})

# Field-name tokens that indicate a confidential sensitivity level.
CONFIDENTIAL_FIELD_TOKENS = frozenset({
    "email",
    "phone",
    "mobile",
    "telephone",
    "address",
    "dob",
    "birthdate",
    "salary",
    "income",
})

# Multi-token field names that indicate a confidential sensitivity level.
CONFIDENTIAL_FIELD_PHRASES = frozenset({
    ("email", "address"),
    ("phone", "number"),
    ("home", "address"),
    ("ip", "address"),
    ("customer", "id"),
    ("user", "id"),
    ("employee", "id"),
    ("date", "of", "birth"),
})

# Field-name tokens that indicate an internal sensitivity level.
INTERNAL_FIELD_TOKENS = frozenset({
    "internal",
    "proprietary",
    "payroll",
    "invoice",
    "contract",
    "budget",
})

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_KEY_PART = re.compile(r"[a-z0-9]+")


class ClassificationLimitExceeded(ValueError):
    """The payload could not be fully scanned; classification is refused.

    The message intentionally contains only the fixed limit, never payload
    content, field values, field names, or credentials.
    """

    reason_code = "classification_scan_limit_exceeded"

    def __init__(self, limit_name: str):
        self.limit_name = limit_name

        if limit_name == "depth":
            message = (
                "Task payload exceeds the classification scan depth limit "
                f"({MAX_SCAN_DEPTH})"
            )
        elif limit_name == "nodes":
            message = (
                "Task payload exceeds the classification scan node limit "
                f"({MAX_SCAN_NODES})"
            )
        else:
            message = "Task payload exceeds a classification scan limit"

        super().__init__(message)


@dataclass(frozen=True)
class ClassificationResult:
    """Deterministic classification outcome with non-sensitive provenance."""

    data_class: DataClassification
    declared_data_class: DataClassification | None
    metadata_data_class: DataClassification
    reason_code: str
    matched_fields: tuple[str, ...] = ()
    metadata_only: bool = True


def _field_tokens(key: str) -> tuple[str, ...]:
    """Lowercase field-name tokens with camelCase split; values never parsed."""

    expanded = _CAMEL_BOUNDARY.sub("_", key)
    return tuple(_KEY_PART.findall(expanded.lower()))


def _field_minimum_class(key: str) -> DataClassification | None:
    """Return the rule-derived minimum class for one field name, if any."""

    tokens = _field_tokens(key)
    if not tokens:
        return None

    token_set = set(tokens)
    phrases = set(zip(tokens, tokens[1:])) | set(
        zip(tokens, tokens[1:], tokens[2:])
    )

    if token_set & RESTRICTED_FIELD_TOKENS:
        return DataClassification.RESTRICTED
    if phrases & RESTRICTED_FIELD_PHRASES:
        return DataClassification.RESTRICTED
    if token_set & CONFIDENTIAL_FIELD_TOKENS:
        return DataClassification.CONFIDENTIAL
    if phrases & CONFIDENTIAL_FIELD_PHRASES:
        return DataClassification.CONFIDENTIAL
    if token_set & INTERNAL_FIELD_TOKENS:
        return DataClassification.INTERNAL

    return None


def _is_container(value) -> bool:
    return isinstance(value, (dict, list, tuple))


def _scan_payload(payload) -> tuple[DataClassification, tuple[str, ...]]:
    """Walk only container structure and key names; never inspect values.

    Raises ``ClassificationLimitExceeded`` instead of returning a result that
    is based on an incomplete scan.
    """

    if payload is None or not _is_container(payload):
        return DataClassification.PUBLIC, ()

    matches: dict[DataClassification, set[str]] = {}
    stack = [(payload, "", 0)]
    visited_nodes = 0

    while stack:

        current, path, depth = stack.pop()
        visited_nodes += 1

        if visited_nodes > MAX_SCAN_NODES:
            raise ClassificationLimitExceeded("nodes")

        if isinstance(current, dict):
            items = list(current.items())
        elif isinstance(current, (list, tuple)):
            items = list(enumerate(current))
        else:
            continue

        for key, value in items:

            if isinstance(current, dict) and isinstance(key, str):
                child_path = f"{path}.{key}" if path else key
                minimum = _field_minimum_class(key)
                if minimum is not None:
                    matches.setdefault(minimum, set()).add(child_path)
            elif isinstance(current, (list, tuple)):
                child_path = f"{path}[{key}]" if path else f"[{key}]"
            else:
                child_path = path

            if not _is_container(value):
                continue

            child_depth = depth + 1

            if child_depth > MAX_SCAN_DEPTH:
                if len(value) > 0:
                    # A non-empty container beyond the inspectable depth may
                    # contain unscanned sensitive field names.
                    raise ClassificationLimitExceeded("depth")
                # Empty containers hold nothing to scan, so they are safe.
                continue

            stack.append((value, child_path, child_depth))

    if not matches:
        return DataClassification.PUBLIC, ()

    metadata_class = most_restrictive_data_class(*matches.keys())
    matched_fields = sorted(
        field_path
        for paths in matches.values()
        for field_path in paths
    )[:MAX_MATCHED_FIELDS]

    return metadata_class, tuple(matched_fields)


def classify_task_data(
    payload,
    declared_data_class: DataClassification = DataClassification.PUBLIC,
) -> ClassificationResult:
    """Classify a payload and never downgrade the declared classification.

    The scan is fail-closed: if the full payload cannot be inspected within
    the configured depth/node bounds, ``ClassificationLimitExceeded`` is
    raised and no classification result is produced.
    """

    if type(declared_data_class) is not DataClassification:
        raise ValueError("Unknown data classification")

    metadata_class, matched_fields = _scan_payload(payload)

    declared_rank = data_class_rank(declared_data_class)
    metadata_rank = data_class_rank(metadata_class)

    effective_class = DATA_CLASS_LEVELS[max(declared_rank, metadata_rank)]

    if metadata_rank > declared_rank:
        reason_code = "structured_metadata_raised"
    elif matched_fields:
        reason_code = "declared_classification_preserved"
    elif declared_data_class is not DataClassification.PUBLIC:
        reason_code = "declared_classification"
    else:
        reason_code = "no_structured_metadata_match"

    return ClassificationResult(
        data_class=effective_class,
        declared_data_class=declared_data_class,
        metadata_data_class=metadata_class,
        reason_code=reason_code,
        matched_fields=matched_fields,
        metadata_only=True,
    )
