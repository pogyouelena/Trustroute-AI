"""Worker-side error hierarchy shared by transport, agent, and execution client.

Every exception message and representation intentionally excludes Worker
secrets, nonces, signatures, credentials, and task payloads. HTTP-mapped
errors retain only the numeric status and a public operation name.
"""

# ======================================
# Base Worker Errors
# ======================================


class WorkerError(RuntimeError):
    """Base class for Worker-side failures."""


class HTTPStatusError(WorkerError):
    """A legacy registration or heartbeat request returned an unusable status."""

    def __init__(self, path, status):

        self.path = path
        self.status = status

        super().__init__(
            f"{path}: HTTP {status}"
        )


class IdentityMismatch(WorkerError):
    """The registered Controller identity differs from the local configuration."""


class RegistrationDeferred(WorkerError):
    """The first signed registration was deferred because a declared handler is unhealthy."""

    def __init__(self):

        super().__init__(
            "Registration deferred: a declared handler is not healthy"
        )


# ======================================
# Transport Failures
# ======================================


class WorkerTransportError(WorkerError):
    """A network, TLS, or response-framing failure while contacting the Controller."""


class WorkerConnectError(WorkerTransportError):
    """The Controller connection could not be established; no request was sent."""


class WorkerConnectTimeout(WorkerConnectError):
    """The Controller connection attempt timed out; no request was sent."""


class WorkerReadTimeout(WorkerTransportError):
    """The connection was established but the Controller response did not arrive."""


class WorkerRequestSendError(WorkerTransportError):
    """The request or its response failed after the connection was established."""


# ======================================
# Protocol and Authorization Failures
# ======================================


class WorkerProtocolError(WorkerError):
    """The Controller response violates the Worker execution protocol."""


class WorkerHTTPError(WorkerError):
    """A Worker execution request was rejected with a defined HTTP status.

    Subclasses define the default status and public description. The stored
    attributes never include request bodies or proof material.
    """

    status = 0
    description = "Controller request failed"

    def __init__(self, *, operation=None, status=None):

        self.operation = operation

        if status is not None:
            self.status = status

        message = self.description

        if operation:
            message = f"{operation}: {message}"

        super().__init__(
            f"{message} (HTTP {self.status})"
        )


class WorkerAuthenticationError(WorkerHTTPError):
    """HTTP 401: the Worker credential or a one-time challenge was rejected."""

    status = 401
    description = "authentication failed"


class WorkerAuthorizationDenied(WorkerHTTPError):
    """HTTP 403: the Controller denied execution authorization."""

    status = 403
    description = "execution authorization denied"


class WorkerAttemptNotFound(WorkerHTTPError):
    """HTTP 404: the execution attempt is missing or foreign to this Worker."""

    status = 404
    description = "execution attempt not found"


class WorkerConflictError(WorkerHTTPError):
    """HTTP 409: the request conflicts with the current execution state."""

    status = 409
    description = "request conflicts with the current execution state"


class WorkerAttemptExpired(WorkerHTTPError):
    """HTTP 410: the execution attempt deadline passed."""

    status = 410
    description = "execution attempt expired"


class WorkerRequestRejected(WorkerHTTPError):
    """HTTP 413 or 422: the Controller rejected the request payload."""

    status = 422
    description = "request payload rejected"


class WorkerRateLimited(WorkerHTTPError):
    """HTTP 429: Controller challenge or request capacity is temporarily exhausted."""

    status = 429
    description = "rate limited"


class WorkerServiceUnavailable(WorkerHTTPError):
    """HTTP 500 or 503: the Controller could not serve the request."""

    status = 503
    description = "Controller service unavailable"


# ======================================
# Execution Outcomes
# ======================================


class StartNotSent(WorkerError):
    """The Worker stopped Start locally before transmitting the request."""

    def __init__(self):

        super().__init__("Start was stopped before sending")


class StartOutcomeUnknown(WorkerTransportError):
    """A Start was transmitted but its authorization outcome is unverified.

    The Controller may have committed an execution grant that the Worker never
    received. Callers must not automatically resend Start or execute a payload
    that was not completely received and verified. A later Start that returns
    ``409`` does not prove that this earlier Start failed.
    """

    def __init__(self):

        super().__init__(
            "Start was sent but its outcome could not be verified"
        )


class ResultOutcomeUnknown(WorkerTransportError):
    """A Result submission was transmitted but no receipt was received.

    Result submission is idempotent for an equivalent frozen result, so callers
    may retry with a fresh challenge under a bounded policy.
    """

    def __init__(self):

        super().__init__(
            "Result was sent but no receipt was received"
        )


class ReceiptValidationError(WorkerProtocolError):
    """The Controller returned a Result receipt that does not bind this result.

    A receipt that fails validation must not be treated as confirmation that
    the result was accepted.
    """

    def __init__(self):

        super().__init__(
            "Controller result receipt does not match the submitted result"
        )
