"""Authenticated encryption for persisted task content.

Task payloads (and persisted task results) are encrypted at rest with
AES-256-GCM before they reach SQLite. The encryption key comes only from the
Worker/Controller environment; no default, derivation, or database-stored key
exists.

Envelope format (JSON stored in the existing TEXT columns)::

    {
      "version": 1,
      "algorithm": "AES-256-GCM",
      "purpose": "request" | "result",
      "task_id": "...",
      "task_type": "...",
      "nonce": "<base64 12 bytes>",
      "ciphertext": "<base64>"
    }

``task_id``, ``task_type``, ``purpose`` and the envelope version are included
as Additional Authenticated Data, so envelopes cannot be transplanted between
tasks, purposes, or task types. The envelope metadata itself is non-secret.

The cryptography import is lazy so ordinary in-memory application tests do not
require the optional dependency until task encryption is actually used.
"""

import base64
import binascii
import json
import os

from collections.abc import Mapping
from dataclasses import dataclass


TASK_ENCRYPTION_KEY_ENV = "TRUSTROUTE_TASK_ENCRYPTION_KEY"

ENVELOPE_VERSION = 1
ALGORITHM = "AES-256-GCM"
KEY_BYTES = 32
NONCE_BYTES = 12
_PURPOSES = frozenset({"request", "result"})
_ENVELOPE_FIELDS = frozenset({
    "version",
    "algorithm",
    "purpose",
    "task_id",
    "task_type",
    "nonce",
    "ciphertext",
})


class TaskEncryptionError(Exception):
    """Base class for task encryption failures."""


class TaskEncryptionConfigurationError(TaskEncryptionError, ValueError):
    """The encryption dependency or configured key is missing or invalid."""


class TaskDecryptionError(TaskEncryptionError):
    """An envelope is malformed, unauthenticated, or bound to other data."""


def _load_aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise TaskEncryptionConfigurationError(
            "Task encryption dependency is unavailable"
        ) from None
    return AESGCM


def _strict_json_loads(value: str):
    def reject_duplicates(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = item
        return result

    def reject_constant(_value):
        raise ValueError("Non-finite JSON value")

    return json.loads(
        value,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
    )


def load_task_encryption_key(
    environ: Mapping[str, str] | None = None,
) -> bytes:
    """Load and strictly validate the Base64-encoded 32-byte key.

    The process environment takes precedence. When no explicit mapping is
    supplied, the project ``.env`` file is consulted as a fallback, matching
    the other Controller configuration loaders.
    """

    source = os.environ if environ is None else environ
    raw = source.get(TASK_ENCRYPTION_KEY_ENV)

    if raw is None and environ is None:
        try:
            from dotenv import dotenv_values

            from backend.core.config import ENV_FILE

            raw = dotenv_values(
                ENV_FILE, interpolate=False,
            ).get(TASK_ENCRYPTION_KEY_ENV)
        except (ImportError, OSError, ValueError):
            raw = None

    if not isinstance(raw, str) or not raw.strip():
        raise TaskEncryptionConfigurationError(
            "Task encryption key is not configured"
        )

    try:
        decoded = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise TaskEncryptionConfigurationError(
            "Task encryption key is invalid"
        ) from None

    if len(decoded) != KEY_BYTES:
        raise TaskEncryptionConfigurationError(
            "Task encryption key is invalid"
        )

    return decoded


def generate_task_encryption_key() -> str:
    """Generate a new Base64 key for operational setup/documentation."""

    return base64.b64encode(os.urandom(KEY_BYTES)).decode("ascii")


@dataclass(frozen=True)
class EnvelopeMetadata:
    """Validated non-secret envelope metadata."""

    version: int
    algorithm: str
    purpose: str
    task_id: str
    task_type: str
    nonce: bytes
    ciphertext: bytes


class TaskCipher:
    """AES-256-GCM encryptor bound to task identity."""

    def __init__(self, key: bytes):
        if not isinstance(key, bytes) or len(key) != KEY_BYTES:
            raise TaskEncryptionConfigurationError(
                "Task encryption key is invalid"
            )
        self._aead = _load_aesgcm()(key)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> "TaskCipher":
        return cls(load_task_encryption_key(environ))

    def __repr__(self) -> str:
        return "TaskCipher()"

    @staticmethod
    def _aad(
        *,
        purpose: str,
        task_id: str,
        task_type: str,
    ) -> bytes:
        return (
            f"trustroute-task-encryption|v{ENVELOPE_VERSION}|"
            f"{purpose}|{task_id}|{task_type}"
        ).encode("utf-8")

    @staticmethod
    def _validate_binding(
        *,
        purpose: str,
        task_id: str,
        task_type: str,
    ) -> None:
        if purpose not in _PURPOSES:
            raise TaskEncryptionError("Invalid task encryption purpose")
        if not isinstance(task_id, str) or not task_id:
            raise TaskEncryptionError("Invalid task encryption identity")
        if not isinstance(task_type, str) or not task_type:
            raise TaskEncryptionError("Invalid task encryption type")

    def encrypt(
        self,
        plaintext: bytes,
        *,
        task_id: str,
        task_type: str,
        purpose: str = "request",
    ) -> dict:
        self._validate_binding(
            purpose=purpose, task_id=task_id, task_type=task_type,
        )
        if not isinstance(plaintext, bytes):
            raise TaskEncryptionError("Task encryption input must be bytes")

        nonce = os.urandom(NONCE_BYTES)
        aad = self._aad(
            purpose=purpose, task_id=task_id, task_type=task_type,
        )

        try:
            ciphertext = self._aead.encrypt(nonce, plaintext, aad)
        except Exception:
            raise TaskEncryptionError("Task encryption failed") from None

        return {
            "version": ENVELOPE_VERSION,
            "algorithm": ALGORITHM,
            "purpose": purpose,
            "task_id": task_id,
            "task_type": task_type,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        }

    @staticmethod
    def parse_envelope(text: str) -> EnvelopeMetadata:
        """Validate envelope structure without authenticating ciphertext."""

        if not isinstance(text, str) or not text:
            raise TaskDecryptionError("Task encryption envelope is invalid")

        try:
            data = _strict_json_loads(text)
        except (ValueError, TypeError):
            raise TaskDecryptionError("Task encryption envelope is invalid") from None

        if type(data) is not dict or set(data) != _ENVELOPE_FIELDS:
            raise TaskDecryptionError("Task encryption envelope is invalid")

        if (
            type(data["version"]) is not int
            or data["version"] != ENVELOPE_VERSION
            or data["algorithm"] != ALGORITHM
            or type(data["purpose"]) is not str
            or data["purpose"] not in _PURPOSES
            or type(data["task_id"]) is not str
            or not data["task_id"]
            or type(data["task_type"]) is not str
            or not data["task_type"]
        ):
            raise TaskDecryptionError("Task encryption envelope is invalid")

        try:
            nonce = base64.b64decode(data["nonce"], validate=True)
            ciphertext = base64.b64decode(data["ciphertext"], validate=True)
        except (binascii.Error, ValueError, TypeError):
            raise TaskDecryptionError("Task encryption envelope is invalid") from None

        if len(nonce) != NONCE_BYTES or not ciphertext:
            raise TaskDecryptionError("Task encryption envelope is invalid")

        return EnvelopeMetadata(
            version=data["version"],
            algorithm=data["algorithm"],
            purpose=data["purpose"],
            task_id=data["task_id"],
            task_type=data["task_type"],
            nonce=nonce,
            ciphertext=ciphertext,
        )

    def decrypt(
        self,
        envelope: Mapping[str, object],
        *,
        task_id: str,
        task_type: str,
        purpose: str = "request",
    ) -> bytes:
        self._validate_binding(
            purpose=purpose, task_id=task_id, task_type=task_type,
        )

        if type(envelope) is not dict or set(envelope) != _ENVELOPE_FIELDS:
            raise TaskDecryptionError("Task encryption envelope is invalid")

        encoded = json.dumps(
            envelope, ensure_ascii=True, separators=(",", ":"),
            sort_keys=True,
        )
        metadata = self.parse_envelope(encoded)

        if (
            metadata.purpose != purpose
            or metadata.task_id != task_id
            or metadata.task_type != task_type
        ):
            raise TaskDecryptionError(
                "Task encryption envelope is bound to other data"
            )

        aad = self._aad(
            purpose=purpose, task_id=task_id, task_type=task_type,
        )

        try:
            from cryptography.exceptions import InvalidTag
        except ImportError:
            raise TaskEncryptionConfigurationError(
                "Task encryption dependency is unavailable"
            ) from None

        try:
            return self._aead.decrypt(
                metadata.nonce, metadata.ciphertext, aad,
            )
        except InvalidTag:
            raise TaskDecryptionError(
                "Task encryption authentication failed"
            ) from None

    def encrypt_json(
        self,
        value: object,
        *,
        task_id: str,
        task_type: str,
        purpose: str = "request",
    ) -> str:
        try:
            plaintext = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise TaskEncryptionError("Task content could not be encoded") from None

        envelope = self.encrypt(
            plaintext,
            task_id=task_id,
            task_type=task_type,
            purpose=purpose,
        )
        return json.dumps(
            envelope,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )

    def decrypt_json(
        self,
        text: str,
        *,
        task_id: str,
        task_type: str,
        purpose: str = "request",
    ) -> object:
        envelope = self.parse_envelope(text)
        plaintext = self.decrypt(
            {
                "version": envelope.version,
                "algorithm": envelope.algorithm,
                "purpose": envelope.purpose,
                "task_id": envelope.task_id,
                "task_type": envelope.task_type,
                "nonce": base64.b64encode(envelope.nonce).decode("ascii"),
                "ciphertext": base64.b64encode(
                    envelope.ciphertext
                ).decode("ascii"),
            },
            task_id=task_id,
            task_type=task_type,
            purpose=purpose,
        )

        try:
            return _strict_json_loads(plaintext.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError):
            raise TaskDecryptionError("Task plaintext is invalid") from None
