
import json

from http.client import (
    HTTPConnection,
    HTTPSConnection
)

from urllib.parse import urlsplit


class HttpTransport:
    """Configurable HTTP/HTTPS connection to Controller."""

    def __init__(
        self,
        controller_url: str,
        timeout: float = 5.0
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
            and parsed.hostname not in {
                "127.0.0.1",
                "localhost",
                "::1"
            }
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

        self.timeout = timeout

    def post(self, path, payload):

        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("Invalid API path")

        connection_type = (
            HTTPSConnection
            if self.scheme == "https"
            else HTTPConnection
        )

        connection = connection_type(
            self.host,
            self.port,
            timeout=self.timeout
        )

        try:

            connection.request(
                "POST",
                path,
                body=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json"
                }
            )

            response = connection.getresponse()

            if response.status not in {200, 201}:
                return response.status, {}

            # Limit response size to 1 MiB
            limit = 1024 * 1024

            body = response.read(limit + 1)

            if len(body) > limit:
                raise ValueError("Controller response too large")

            data = json.loads(body)

            if not isinstance(data, dict):
                raise ValueError("Invalid Controller response")

            return response.status, data

        finally:

            connection.close()
