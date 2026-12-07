"""Canonical JSON for signed Worker execution requests."""

import hashlib
import json
import math


MAX_EXECUTION_BODY_BYTES = 1024 * 1024
MAX_EXECUTION_JSON_DEPTH = 32

_INVALID_BODY = "Invalid Worker execution request body"
_BODY_TOO_LARGE = "Worker execution request body exceeds the size limit"


class ExecutionBodyTooLarge(ValueError):
    """A raw or canonical execution body exceeds the byte limit."""


def _object_from_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(_INVALID_BODY)
        result[key] = value
    return result


def _reject_nonfinite(_literal: str) -> None:
    raise ValueError(_INVALID_BODY)


def _decode_body(body: bytes) -> object:
    if len(body) > MAX_EXECUTION_BODY_BYTES:
        raise ExecutionBodyTooLarge(_BODY_TOO_LARGE)

    try:
        return json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_object_from_pairs,
            parse_constant=_reject_nonfinite,
        )
    except (ValueError, RecursionError):
        pass

    # Keep decoder exceptions, which can retain the submitted document, private.
    raise ValueError(_INVALID_BODY)


def _snapshot_body(body: dict[str, object]) -> object:
    remaining = MAX_EXECUTION_BODY_BYTES

    def reserve(minimum_bytes: int) -> None:
        nonlocal remaining
        remaining -= minimum_bytes
        if remaining < 0:
            raise ExecutionBodyTooLarge(_BODY_TOO_LARGE)

    def visit(value: object, depth: int) -> object:
        kind = type(value)
        if kind is dict or kind is list:
            if depth > MAX_EXECUTION_JSON_DEPTH:
                raise ValueError(_INVALID_BODY)
            # Count delimiters and separators before walking a large container.
            reserve(2 + max(0, len(value) - 1))
            if kind is list:
                return [visit(item, depth + 1) for item in value]

            result: dict[str, object] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError(_INVALID_BODY)
                reserve(len(key) + 3)  # Quotes and colon.
                result[key] = visit(item, depth + 1)
            return result

        if kind is str:
            reserve(len(value) + 2)
        elif kind is int:
            # One decimal digit represents fewer than four binary digits.
            reserve(max(1, (value.bit_length() + 3) // 4))
        elif kind is float and math.isfinite(value):
            reserve(1)
        elif kind is bool or value is None:
            reserve(4)
        else:
            raise ValueError(_INVALID_BODY)
        return value

    # Native containers are copied before encoding. Depth also bounds cycles.
    return visit(body, 1)


def canonical_execution_body(body: dict[str, object] | bytes) -> bytes:
    """Return compact, sorted-key UTF-8 JSON for a bounded request object.

    Raw bytes must be UTF-8 JSON with unique keys at every level. The root
    object counts toward the nesting limit. Strings retain their code points.
    """
    decoded = _decode_body(body) if type(body) is bytes else body
    if type(decoded) is not dict:
        raise ValueError(_INVALID_BODY)

    snapshot = _snapshot_body(decoded)
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    result = bytearray()
    too_large = False
    try:
        for chunk in encoder.iterencode(snapshot):
            encoded = chunk.encode("utf-8")
            if len(result) + len(encoded) > MAX_EXECUTION_BODY_BYTES:
                too_large = True
                break
            result.extend(encoded)
    except (ValueError, OverflowError):
        pass
    else:
        if too_large:
            raise ExecutionBodyTooLarge(_BODY_TOO_LARGE)
        return bytes(result)

    raise ValueError(_INVALID_BODY)


def execution_body_digest(body: dict[str, object] | bytes) -> str:
    """Return the lowercase SHA-256 hex digest of canonical request bytes."""
    return hashlib.sha256(canonical_execution_body(body)).hexdigest()
