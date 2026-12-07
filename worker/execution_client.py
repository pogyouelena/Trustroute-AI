"""Standalone Worker execution client for the Controller Worker HTTP APIs.

The client exchanges HMAC-authenticated JSON with a remote Controller over a
network transport. It never imports or reaches into Controller registries and
does not require the Controller application to run in the same process.

Protocol summary:

* Every execution operation obtains a fresh one-time challenge for its purpose.
* The signed body covers every field except the top-level ``signature``.
* Poll is read-only. Start is single-use and never retried automatically.
* Result submission freezes a semantic snapshot and may be retried in a
  bounded, idempotent way with fresh challenges.
"""

import json
import logging
import math
import re
import time

from copy import deepcopy
from datetime import datetime
from typing import Annotated, Callable, Literal, NoReturn, Protocol

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError
)
from uuid import UUID

from backend.models.execution import (
    ExecutionRequest,
    ExecutionResponse,
    ResultReceipt
)
from backend.models.task import TaskStatus
from backend.security.execution_body import (
    MAX_EXECUTION_BODY_BYTES,
    ExecutionBodyTooLarge,
    canonical_execution_body,
    execution_body_digest
)
from backend.security.identity import create_signature

from worker.errors import (
    ReceiptValidationError,
    ResultOutcomeUnknown,
    StartNotSent,
    StartOutcomeUnknown,
    WorkerAttemptExpired,
    WorkerAttemptNotFound,
    WorkerAuthenticationError,
    WorkerAuthorizationDenied,
    WorkerConflictError,
    WorkerConnectError,
    WorkerConnectTimeout,
    WorkerError,
    WorkerProtocolError,
    WorkerRateLimited,
    WorkerReadTimeout,
    WorkerRequestRejected,
    WorkerRequestSendError,
    WorkerServiceUnavailable,
    WorkerTransportError
)
from worker.transport import HttpTransport, HttpResponse


_logger = logging.getLogger(__name__)


# ======================================
# Protocol Constants
# ======================================

CHALLENGE_PATH = "/api/v1/worker/challenge"
POLL_PATH = "/api/v1/worker/poll"
START_PATH = "/api/v1/worker/start"
RESULT_PATH = "/api/v1/worker/result"

EXECUTION_PURPOSES = frozenset({
    "worker_poll",
    "worker_start",
    "worker_result"
})

MAX_CHALLENGE_RESPONSE_BYTES = 64 * 1024
MAX_POLL_RESPONSE_BYTES = 64 * 1024
MAX_START_RESPONSE_BYTES = MAX_EXECUTION_BODY_BYTES
MAX_RECEIPT_RESPONSE_BYTES = 64 * 1024

MAX_RESULT_ERROR_MESSAGE_LENGTH = 1024
MAX_RESULT_RETRY_ATTEMPTS = 5

_WORKER_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}")
_SECRET_PATTERN = re.compile(r"[0-9a-f]{64}")
_NONCE_PLACEHOLDER = "0" * 64
_SIGNATURE_PLACEHOLDER = "0" * 64

_STATUS_ERROR_TYPES = {
    401: WorkerAuthenticationError,
    403: WorkerAuthorizationDenied,
    404: WorkerAttemptNotFound,
    409: WorkerConflictError,
    410: WorkerAttemptExpired,
    413: WorkerRequestRejected,
    422: WorkerRequestRejected,
    429: WorkerRateLimited,
    500: WorkerServiceUnavailable,
    503: WorkerServiceUnavailable
}

_RETRYABLE_RESULT_ERRORS = (
    ResultOutcomeUnknown,
    WorkerConnectError,
    WorkerReadTimeout,
    WorkerRequestSendError,
    WorkerRateLimited,
    WorkerServiceUnavailable
)


# ======================================
# Strict Wire Models
# ======================================


class WorkerChallenge(BaseModel):
    """Validated challenge response. Holding a nonce is not an authorization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(
        strict=True, min_length=3, max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
    )
    nonce: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$")
    purpose: Literal["worker_poll", "worker_start", "worker_result"]


def _require_wire_timestamp(value: object) -> object:
    """Require an ISO 8601 string with an explicit timezone on the wire."""

    if isinstance(value, datetime):
        return value
    if (
        isinstance(value, str)
        and len(value) > 10
        and value[10] in "Tt "
    ):
        return value
    raise ValueError("Expected a datetime with an explicit timezone")


class PollOffer(BaseModel):
    """Validated, read-only assignment metadata returned by Worker Poll."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(strict=True, min_length=1, max_length=256)
    attempt_id: UUID = Field(strict=True)
    controller_epoch: UUID = Field(strict=True)
    expires_at: Annotated[
        AwareDatetime, BeforeValidator(_require_wire_timestamp)
    ]


class WorkerTransportProtocol(Protocol):
    """Structural transport interface used by the execution client."""

    def request(
        self,
        path: str,
        payload: bytes | dict[str, object],
        *,
        max_response_bytes: int | None = None
    ) -> HttpResponse: ...


# ======================================
# JSON and Error Helpers
# ======================================


def _reject_json_constant(_value: str) -> NoReturn:
    raise ValueError("Non-finite JSON constant")


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _raise_http(status: int, operation: str) -> NoReturn:
    error_type = _STATUS_ERROR_TYPES.get(status)
    if error_type is None:
        raise WorkerProtocolError(
            f"Controller returned an unexpected HTTP {status} for {operation}"
        )
    raise error_type(operation=operation, status=status)


def _validate_delay(value: object, name: str) -> float:

    if (
        type(value) not in {int, float}
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"Invalid {name}")

    return float(value)


# ======================================
# Worker Execution Client
# ======================================


class WorkerExecutionClient:
    """HMAC-authenticated Worker execution client.

    The client owns no execution loop and performs no computation. It obtains
    fresh challenges, signs complete operation bodies with the existing
    canonical JSON protocol, validates every Controller response, and returns
    only strict wire models to its caller.
    """

    def __init__(
        self,
        worker_id: str,
        secret: str,
        transport: WorkerTransportProtocol,
        *,
        sleep=time.sleep,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 8.0
    ):

        if (
            not isinstance(worker_id, str)
            or not _WORKER_ID_PATTERN.fullmatch(worker_id)
        ):
            raise ValueError("Invalid Worker ID")

        if (
            not isinstance(secret, str)
            or not _SECRET_PATTERN.fullmatch(secret)
        ):
            raise ValueError("Invalid Worker secret format")

        if (
            transport is None
            or not callable(getattr(transport, "request", None))
        ):
            raise ValueError("A transport with a request() method is required")

        base_delay = _validate_delay(retry_base_delay, "retry delay")
        max_delay = _validate_delay(retry_max_delay, "retry backoff limit")

        if base_delay > max_delay:
            raise ValueError("Retry delay must not exceed the retry backoff limit")

        self._worker_id = worker_id
        self._secret = secret
        self._transport = transport
        self._sleep = sleep
        self._retry_base_delay = base_delay
        self._retry_max_delay = max_delay

    def __repr__(self):

        return (
            f"WorkerExecutionClient("
            f"worker_id={self._worker_id!r})"
        )

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @classmethod
    def from_worker_config(cls, config, transport=None, **client_options):
        """Build a client from a ``worker.config.WorkerConfig`` instance."""

        if transport is None:
            transport = HttpTransport(
                config.controller_url,
                timeout=config.http_timeout
            )

        return cls(
            config.identity.node_id,
            config.secret,
            transport,
            **client_options
        )

    # ==================================
    # Challenge
    # ==================================

    def request_challenge(self, purpose: str) -> WorkerChallenge:
        """Request and validate one fresh execution challenge.

        The returned nonce is single-use. Possessing it grants no execution
        authorization.
        """

        self._require_purpose(purpose)

        body = {
            "node_id": self._worker_id,
            "purpose": purpose
        }

        wire = self._canonical(body)

        response = self._transport.request(
            CHALLENGE_PATH,
            wire,
            max_response_bytes=MAX_CHALLENGE_RESPONSE_BYTES
        )

        self._log_response("challenge", response)

        if response.status != 200:
            _raise_http(response.status, "Challenge")

        text = self._decode_json(
            response, MAX_CHALLENGE_RESPONSE_BYTES, "Challenge"
        )

        try:
            challenge = WorkerChallenge.model_validate_json(text)
        except ValidationError:
            raise WorkerProtocolError(
                "Controller returned an invalid Challenge response"
            ) from None

        if (
            challenge.node_id != self._worker_id
            or challenge.purpose != purpose
        ):
            raise WorkerProtocolError(
                "Controller returned a Challenge for a different Worker or purpose"
            )

        return challenge

    # ==================================
    # Poll
    # ==================================

    def poll(self) -> PollOffer | None:
        """Return the authenticated Worker's eligible offer, or ``None``.

        HTTP 204 means no eligible offer and is not parsed as JSON. Poll is
        read-only and never triggers Start.
        """

        wire, _challenge = self._signed_request("worker_poll", {})

        response = self._transport.request(
            POLL_PATH,
            wire,
            max_response_bytes=MAX_POLL_RESPONSE_BYTES
        )

        self._log_response("poll", response)

        if response.status == 204:
            return None

        if response.status != 200:
            _raise_http(response.status, "Poll")

        text = self._decode_json(
            response, MAX_POLL_RESPONSE_BYTES, "Poll"
        )

        try:
            return PollOffer.model_validate_json(text)
        except ValidationError:
            raise WorkerProtocolError(
                "Controller returned an invalid Poll offer"
            ) from None

    # ==================================
    # Start
    # ==================================

    def start(
        self,
        offer: PollOffer,
        *,
        before_send: Callable[[], bool] | None = None
    ) -> ExecutionRequest:
        """Exchange a Poll offer for one authorized execution grant.

        Start is deliberately single-use. A transport failure after sending, a
        server error, or an invalid response raises ``StartOutcomeUnknown``
        because the Controller may have committed the grant. Only a completely
        validated grant is returned. An optional guard can decline to send
        Start after the challenge exchange completes.
        """

        if not isinstance(offer, PollOffer):
            raise TypeError("start() requires a PollOffer returned by poll()")

        fields = {
            "task_id": offer.task_id,
            "attempt_id": str(offer.attempt_id),
            "controller_epoch": str(offer.controller_epoch)
        }

        wire, _challenge = self._signed_request("worker_start", fields)
        if before_send is not None and not before_send():
            raise StartNotSent()

        try:
            response = self._transport.request(
                START_PATH,
                wire,
                max_response_bytes=MAX_START_RESPONSE_BYTES
            )
        except (WorkerConnectTimeout, WorkerConnectError):
            # No request reached the Controller.
            raise
        except WorkerTransportError:
            # Sent, but the response was lost or timed out.
            raise StartOutcomeUnknown() from None
        except WorkerProtocolError:
            # The response could not be framed or bounded after sending.
            raise StartOutcomeUnknown() from None

        self._log_response("start", response)

        if response.status != 200:
            if 500 <= response.status < 600 or response.status not in _STATUS_ERROR_TYPES:
                # Even a known 5xx may have been generated after grant commit.
                raise StartOutcomeUnknown()
            _raise_http(response.status, "Start")

        try:
            body = canonical_execution_body(response.body)
            grant = ExecutionRequest.model_validate_json(body)
        except ValueError:
            raise StartOutcomeUnknown() from None

        if not self._grant_matches(offer, grant):
            raise StartOutcomeUnknown()

        return grant

    # ==================================
    # Result
    # ==================================

    def submit_result(self, result: ExecutionResponse) -> ResultReceipt:
        """Submit one frozen result exactly once and validate the receipt."""

        frozen = self.prepare_result(result)

        return self._submit_frozen_result(frozen)

    def submit_result_with_retry(
        self,
        result: ExecutionResponse,
        *,
        max_attempts: int = 3
    ) -> ResultReceipt:
        """Submit a frozen result with a bounded idempotent retry policy.

        Retries use fresh ``worker_result`` challenges for the identical frozen
        result. Conflicting results, expired attempts, missing attempts,
        authentication failures, and invalid receipts are never retried.
        """

        if (
            type(max_attempts) is not int
            or not 1 <= max_attempts <= MAX_RESULT_RETRY_ATTEMPTS
        ):
            raise ValueError(
                f"max_attempts must be an integer between 1 and {MAX_RESULT_RETRY_ATTEMPTS}"
            )

        frozen = self.prepare_result(result)

        last_error: WorkerError | None = None

        for attempt in range(max_attempts):

            try:
                return self._submit_frozen_result(frozen)

            except _RETRYABLE_RESULT_ERRORS as error:

                last_error = error

                if attempt + 1 >= max_attempts:
                    break

                delay = min(
                    self._retry_max_delay,
                    self._retry_base_delay * (2 ** attempt)
                )

                _logger.warning(
                    "Worker result submission retry",
                    extra={
                        "attempt": attempt + 1,
                        "error_type": type(error).__name__
                    }
                )

                if self._sleep is not None:
                    self._sleep(delay)

        assert last_error is not None

        raise last_error

    # ==================================
    # Signing
    # ==================================

    def _signed_request(self, purpose: str, fields: dict[str, object]):
        """Build one signed, canonical wire body with a fresh challenge."""

        challenge = self.request_challenge(purpose)

        body: dict[str, object] = {
            "node_id": self._worker_id,
            "nonce": challenge.nonce,
            **fields
        }

        try:
            digest = execution_body_digest(body)
        except ExecutionBodyTooLarge:
            raise WorkerProtocolError(
                "Worker execution request exceeded the size limit"
            ) from None
        except ValueError:
            raise WorkerProtocolError(
                "Worker execution request is not valid signed JSON"
            ) from None

        body["signature"] = create_signature(
            node_id=self._worker_id,
            nonce=challenge.nonce,
            secret=self._secret,
            purpose=purpose,
            payload_digest=digest
        )

        return self._canonical(body), challenge

    def _canonical(self, body: dict[str, object]) -> bytes:

        try:
            return canonical_execution_body(body)
        except ExecutionBodyTooLarge:
            raise WorkerProtocolError(
                "Worker execution request exceeded the size limit"
            ) from None
        except ValueError:
            raise WorkerProtocolError(
                "Worker execution request is not valid signed JSON"
            ) from None

    # ==================================
    # Response Parsing and Validation
    # ==================================

    def _decode_json(
        self,
        response: HttpResponse,
        limit: int,
        label: str
    ) -> str:
        """Strictly decode one bounded JSON object and return its UTF-8 text.

        Duplicate keys, non-finite constants, invalid UTF-8, and non-object
        documents are rejected before typed model validation.
        """

        if len(response.body) > limit:
            raise WorkerProtocolError(
                f"{label} response exceeded the size limit"
            )

        try:
            text = response.body.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkerProtocolError(
                f"{label} response was not valid UTF-8"
            ) from None

        try:
            data = json.loads(
                text,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_json_constant
            )
        except (ValueError, RecursionError):
            raise WorkerProtocolError(
                f"{label} response was not valid JSON"
            ) from None

        if type(data) is not dict:
            raise WorkerProtocolError(
                f"{label} response must be a JSON object"
            )

        return text

    def _grant_matches(self, offer: PollOffer, grant: ExecutionRequest) -> bool:

        wire_offer = grant.offer

        return (
            wire_offer.task_id == offer.task_id
            and wire_offer.attempt_id == offer.attempt_id
            and wire_offer.controller_epoch == offer.controller_epoch
            and wire_offer.worker_id == self._worker_id
            and wire_offer.expires_at == offer.expires_at
        )

    def prepare_result(
        self, result: ExecutionResponse
    ) -> ExecutionResponse:
        """Prepare an independent, wire-validated result without making a request.

        The snapshot is validated against the same JSON-safety, size, nesting,
        and diagnostic limits enforced by the Controller. Validation failures
        raise instead of silently modifying the computation output.
        """

        if not isinstance(result, ExecutionResponse):
            raise TypeError(
                "Result preparation requires an ExecutionResponse"
            )

        try:
            frozen = ExecutionResponse.model_validate(
                deepcopy(result.model_dump(mode="python"))
            )
        except (TypeError, ValueError):
            raise WorkerProtocolError(
                "Result does not satisfy the execution wire protocol"
            ) from None

        if (
            frozen.error_message is not None
            and len(frozen.error_message) > MAX_RESULT_ERROR_MESSAGE_LENGTH
        ):
            raise WorkerProtocolError(
                "Result error message exceeds the 1,024 character limit"
            )

        try:
            candidate = self._result_wire_fields(frozen)
            candidate.update({
                "node_id": self._worker_id,
                "nonce": _NONCE_PLACEHOLDER,
                "signature": _SIGNATURE_PLACEHOLDER
            })
            canonical_execution_body(candidate)
        except ExecutionBodyTooLarge:
            raise WorkerProtocolError(
                "Result request exceeds the 1 MiB limit"
            ) from None
        except (TypeError, ValueError):
            raise WorkerProtocolError(
                "Result output is not valid signed JSON"
            ) from None

        return frozen

    @staticmethod
    def _result_wire_fields(
        frozen: ExecutionResponse
    ) -> dict[str, object]:

        data = frozen.model_dump(mode="json")

        return {
            "task_id": data["task_id"],
            "attempt_id": data["attempt_id"],
            "controller_epoch": data["controller_epoch"],
            "success": data["success"],
            "output": data.get("output"),
            "latency_ms": data.get("latency_ms"),
            "error_code": data.get("error_code"),
            "error_message": data.get("error_message")
        }

    def _submit_frozen_result(
        self, frozen: ExecutionResponse
    ) -> ResultReceipt:

        wire, _challenge = self._signed_request(
            "worker_result",
            self._result_wire_fields(frozen)
        )

        try:
            response = self._transport.request(
                RESULT_PATH,
                wire,
                max_response_bytes=MAX_RECEIPT_RESPONSE_BYTES
            )
        except (WorkerConnectTimeout, WorkerConnectError):
            raise
        except WorkerTransportError:
            raise ResultOutcomeUnknown() from None
        except WorkerProtocolError:
            raise ResultOutcomeUnknown() from None

        self._log_response("result", response)

        if response.status != 200:
            if response.status not in _STATUS_ERROR_TYPES:
                # An unexpected status (for example a redirect) leaves the
                # acceptance state unknown; idempotent retry remains allowed.
                raise ResultOutcomeUnknown()
            _raise_http(response.status, "Result")

        try:
            text = self._decode_json(
                response, MAX_RECEIPT_RESPONSE_BYTES, "Result"
            )
        except WorkerProtocolError:
            raise ReceiptValidationError() from None

        try:
            receipt = ResultReceipt.model_validate_json(text)
        except ValidationError:
            raise ReceiptValidationError() from None

        self._validate_receipt(frozen, receipt)

        return receipt

    def _validate_receipt(
        self,
        frozen: ExecutionResponse,
        receipt: ResultReceipt
    ) -> None:

        expected_status = (
            TaskStatus.COMPLETED
            if frozen.success
            else TaskStatus.FAILED
        )

        expected_digest = frozen.result_digest()

        if (
            receipt.task_id != frozen.task_id
            or receipt.attempt_id != frozen.attempt_id
            or receipt.controller_epoch != frozen.controller_epoch
            or receipt.worker_id != self._worker_id
            or receipt.status is not expected_status
            or receipt.result_digest != expected_digest
        ):
            raise ReceiptValidationError()

    # ==================================
    # Small Helpers
    # ==================================

    @staticmethod
    def _require_purpose(purpose: str) -> None:

        if (
            not isinstance(purpose, str)
            or purpose not in EXECUTION_PURPOSES
        ):
            raise ValueError("Unsupported Worker execution purpose")

    def _log_response(
        self, operation: str, response: HttpResponse
    ) -> None:

        # Only public operation metadata is logged. Bodies, nonces, signatures,
        # secrets, and payloads are never logged.
        _logger.debug(
            "Worker execution client response",
            extra={
                "operation": operation,
                "http_status": response.status,
                "worker_id": self._worker_id
            }
        )
