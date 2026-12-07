"""HTTP/HTTPS transport used by the standalone Worker components.

The transport is deliberately small: it sends one POST request, bounds the
response body, and maps connection/read failures onto the shared Worker error
hierarchy. It never follows redirects (``http.client`` does not), never disables
TLS certificate verification, and permits plain HTTP only for loopback
Controller addresses.
"""

import json
import math
import socket
import ssl

from dataclasses import dataclass
from http.client import (
    HTTPConnection,
    HTTPSConnection,
    HTTPException
)
from urllib.parse import urlsplit

from worker.errors import (
    WorkerConnectError,
    WorkerConnectTimeout,
    WorkerProtocolError,
    WorkerReadTimeout,
    WorkerRequestSendError
)


DEFAULT_MAX_RESPONSE_BYTES = 1024 * 1024
_LEGACY_JSON_STATUSES = frozenset({200, 201})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_JSON_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json"
}


@dataclass(frozen=True)
class HttpResponse:
    """One bounded Controller response with its HTTP status preserved."""

    status: int
    body: bytes = b""


def _require_positive_finite(value, name):
    if (
        type(value) not in {int, float}
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"Invalid {name}")

    return float(value)


class HttpTransport:
    """Configurable HTTP/HTTPS connection to Controller."""

    def __init__(
        self,
        controller_url: str,
        timeout: float = 5.0,
        *,
        connect_timeout: float | None = None,
        read_timeout: float | None = None
    ):

        parsed = urlsplit(controller_url)

        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Unsupported URL scheme")

        if not parsed.hostname:
            raise ValueError("Missing Controller hostname")

        if (
            parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("Invalid Controller base URL")

        # Plain HTTP is limited to local connections.
        # Remote connections must use HTTPS or a secure tunnel.

        if (
            parsed.scheme == "http"
            and parsed.hostname not in _LOOPBACK_HOSTS
        ):
            raise ValueError(
                "Remote Controller requires HTTPS "
                "or a secure local tunnel"
            )

        self.scheme = parsed.scheme

        self.host = parsed.hostname

        self.port = parsed.port or (
            443 if self.scheme == "https" else 80
        )

        self.timeout = _require_positive_finite(
            timeout, "HTTP timeout"
        )

        self.connect_timeout = _require_positive_finite(
            timeout if connect_timeout is None else connect_timeout,
            "connect timeout"
        )

        self.read_timeout = _require_positive_finite(
            timeout if read_timeout is None else read_timeout,
            "read timeout"
        )

        # Certificate and hostname verification stay enabled. The transport
        # deliberately exposes no option that weakens or disables them.
        self._ssl_context = ssl.create_default_context()

    # ==================================
    # Public Interface
    # ==================================

    def post(self, path, payload):
        """Legacy registration/heartbeat request with bounded JSON parsing.

        Returns ``(status, data)`` for successful JSON responses and
        ``(status, {})`` for any other status, matching the original Worker
        Agent contract while reusing the hardened request path.
        """

        try:
            response = self.request(path, payload)
        except WorkerProtocolError as error:
            raise ValueError(str(error)) from None

        if response.status not in _LEGACY_JSON_STATUSES:
            return response.status, {}

        return response.status, self._decode_legacy_json(response.body)

    def request(
        self,
        path,
        payload,
        *,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    ) -> HttpResponse:
        """Send one POST request and return a bounded ``HttpResponse``.

        HTTP status codes are returned unchanged rather than converted into
        success or failure here. Connection failures before the request is sent
        and read failures after it are distinguished by exception type.
        """

        self._validate_path(path)

        limit = max_response_bytes

        if type(limit) is not int or limit <= 0:
            raise ValueError("Invalid response size limit")

        body = self._encode_payload(payload)

        connection = self._open_connection()

        try:

            self._connect(connection)

            try:
                connection.request(
                    "POST",
                    path,
                    body=body,
                    headers=dict(_JSON_HEADERS)
                )
            except (TimeoutError, socket.timeout):
                raise WorkerRequestSendError(
                    "Controller request timed out while sending"
                ) from None
            except (OSError, HTTPException):
                raise WorkerRequestSendError(
                    "Controller request could not be sent"
                ) from None

            try:
                response = connection.getresponse()
            except (TimeoutError, socket.timeout):
                raise WorkerReadTimeout(
                    "Controller response timed out"
                ) from None
            except (OSError, HTTPException):
                raise WorkerRequestSendError(
                    "Controller response could not be read"
                ) from None

            try:
                raw = response.read(limit + 1)
            except (TimeoutError, socket.timeout):
                raise WorkerReadTimeout(
                    "Controller response timed out"
                ) from None
            except (OSError, HTTPException):
                raise WorkerRequestSendError(
                    "Controller response could not be read"
                ) from None

            if len(raw) > limit:
                raise WorkerProtocolError(
                    "Controller response exceeded the size limit"
                )

            return HttpResponse(
                status=response.status,
                body=raw
            )

        finally:

            try:
                connection.close()
            except OSError:
                pass

    # ==================================
    # Internal Helpers
    # ==================================

    def _open_connection(self):

        if self.scheme == "https":

            return HTTPSConnection(
                self.host,
                self.port,
                timeout=self.connect_timeout,
                context=self._ssl_context
            )

        return HTTPConnection(
            self.host,
            self.port,
            timeout=self.connect_timeout
        )

    def _connect(self, connection):

        try:
            connection.connect()
        except (TimeoutError, socket.timeout):
            raise WorkerConnectTimeout(
                "Controller connection timed out"
            ) from None
        except ssl.SSLError:
            raise WorkerConnectError(
                "Controller TLS connection failed"
            ) from None
        except OSError:
            raise WorkerConnectError(
                "Controller connection failed"
            ) from None

        sock = getattr(connection, "sock", None)

        if sock is not None:

            try:
                sock.settimeout(self.read_timeout)
            except OSError:
                raise WorkerConnectError(
                    "Controller connection failed"
                ) from None

    @staticmethod
    def _validate_path(path):

        if (
            not isinstance(path, str)
            or not path.startswith("/")
            or path.startswith("//")
        ):
            raise ValueError("Invalid API path")

    @staticmethod
    def _encode_payload(payload):

        if isinstance(payload, (bytes, bytearray)):
            return bytes(payload)

        if isinstance(payload, dict):

            try:
                return json.dumps(payload).encode("utf-8")
            except (TypeError, ValueError):
                raise ValueError("Invalid request payload") from None

        raise ValueError("Invalid request payload")

    @staticmethod
    def _decode_legacy_json(body):

        try:
            data = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            raise ValueError("Invalid Controller response") from None

        if not isinstance(data, dict):
            raise ValueError("Invalid Controller response")

        return data
