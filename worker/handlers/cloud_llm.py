"""Cloud LLM text-generation handler for ``TaskType.LLM_INFERENCE``.

The handler calls an OpenAI-compatible Chat Completions endpoint configured
exclusively by the Worker administrator through environment variables. Task
payloads can select only the prompt, an optional system prompt, an optional
output-token cap and an optional temperature; they cannot override the API
key, endpoint, or model.

No LLM SDK is added: the production provider uses the Python standard library
``http.client`` with verified TLS, explicit connect/read timeouts, bounded
response reads, no redirect following, and exactly one request per
computation. Automated tests inject a mock provider and never call a real API.

Configuration is read lazily on ``initialize()``; importing this module
requires no configuration, performs no network access, and enables no
capability. Incomplete configuration fails closed: the Registry excludes the
handler so no LLM capability is advertised.
"""

import json
import math
import os
import socket
import ssl

from collections.abc import Mapping
from dataclasses import dataclass, field
from http.client import (
    HTTPConnection,
    HTTPSConnection,
    HTTPException,
)
from typing import Protocol
from urllib.parse import urlsplit

from backend.models.execution import ExecutionRequest
from backend.models.task import TaskType

from worker.capability_validation import CapabilityPolicy
from worker.executor import ExecutionError, ExecutionOutcome, InvalidTaskInput
from worker.handler_registry import HandlerRegistry, HandlerSpec


SCHEMA_VERSION = 1
METHOD = "cloud_llm_chat_completions_v1"
ENDPOINT_PATH = "/chat/completions"

BASE_URL_ENV = "TRUSTROUTE_LLM_BASE_URL"
API_KEY_ENV = "TRUSTROUTE_LLM_API_KEY"
MODEL_ENV = "TRUSTROUTE_LLM_MODEL"
TIMEOUT_ENV = "TRUSTROUTE_LLM_TIMEOUT_SECONDS"
MAX_OUTPUT_TOKENS_ENV = "TRUSTROUTE_LLM_MAX_OUTPUT_TOKENS"

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_OUTPUT_TOKENS = 1024
MAX_TIMEOUT_SECONDS = 300.0
MAX_OUTPUT_TOKENS_LIMIT = 8192

MAX_PROMPT_BYTES = 16 * 1024
MAX_SYSTEM_PROMPT_BYTES = 8 * 1024
MAX_REQUEST_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_OUTPUT_TEXT_BYTES = 64 * 1024

MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0

_INPUT_FIELDS = frozenset({
    "schema_version",
    "prompt",
    "system_prompt",
    "max_tokens",
    "temperature",
})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CONNECT_TIMEOUT_LIMIT = 10.0


# ======================================
# Errors (all mapped to the existing ExecutionError failure path)
# ======================================


class CloudLlmError(ExecutionError):
    """Base class for sanitized Cloud LLM failures."""


class CloudLlmConfigurationError(CloudLlmError):
    """The administrator-provided LLM configuration is missing or invalid."""


class CloudLlmAuthenticationError(CloudLlmError):
    """The provider rejected the configured API credentials."""


class CloudLlmRequestError(CloudLlmError):
    """The provider rejected the request parameters."""


class CloudLlmRateLimitError(CloudLlmError):
    """The provider rate-limited the request."""


class CloudLlmProviderError(CloudLlmError):
    """The provider returned a server-side failure."""


class CloudLlmConnectionError(CloudLlmError):
    """The provider endpoint could not be reached."""


class CloudLlmTimeoutError(CloudLlmError):
    """The provider request timed out."""


class CloudLlmResponseError(CloudLlmError):
    """The provider response is missing, malformed, or unexpected."""


class CloudLlmOutputLimitError(CloudLlmError):
    """The provider reported or returned an over-limit generation."""


# ======================================
# Configuration
# ======================================


def _configuration_error():
    return CloudLlmConfigurationError(
        "Cloud LLM configuration is incomplete or invalid"
    )


def _validate_base_url(value):
    if not isinstance(value, str) or not value.strip():
        raise _configuration_error()

    parsed = urlsplit(value.strip())

    if parsed.scheme not in {"http", "https"}:
        raise _configuration_error()

    if not parsed.hostname:
        raise _configuration_error()

    if (
        parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise _configuration_error()

    try:
        parsed.port
    except ValueError:
        raise _configuration_error() from None

    if (
        parsed.scheme == "http"
        and parsed.hostname not in _LOOPBACK_HOSTS
    ):
        # Remote LLM APIs must use HTTPS.
        raise _configuration_error()

    return value.strip().rstrip("/")


def _validate_api_key(value):
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 4096
        or "\r" in value
        or "\n" in value
    ):
        raise _configuration_error()

    return value


def _validate_model(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value.strip()) > 200
        or "\r" in value
        or "\n" in value
    ):
        raise _configuration_error()

    return value.strip()


@dataclass(frozen=True)
class CloudLlmConfig:
    """Administrator-owned OpenAI-compatible LLM configuration."""

    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS

    def __post_init__(self) -> None:

        object.__setattr__(
            self, "base_url", _validate_base_url(self.base_url)
        )
        object.__setattr__(
            self, "api_key", _validate_api_key(self.api_key)
        )
        object.__setattr__(self, "model", _validate_model(self.model))

        timeout = self.timeout_seconds

        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= MAX_TIMEOUT_SECONDS
        ):
            raise _configuration_error()

        object.__setattr__(self, "timeout_seconds", float(timeout))

        tokens = self.max_output_tokens

        if (
            type(tokens) is not int
            or not 1 <= tokens <= MAX_OUTPUT_TOKENS_LIMIT
        ):
            raise _configuration_error()

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None):
        """Load and validate configuration from the Worker environment."""

        source = os.environ if environ is None else environ

        def required(name):
            value = source.get(name)
            if not isinstance(value, str) or not value.strip():
                raise _configuration_error()
            return value.strip()

        base_url = required(BASE_URL_ENV)
        api_key = required(API_KEY_ENV)
        model = required(MODEL_ENV)

        timeout_raw = source.get(TIMEOUT_ENV, "30")
        if not isinstance(timeout_raw, str):
            raise _configuration_error()
        try:
            timeout = float(timeout_raw.strip())
        except (TypeError, ValueError):
            raise _configuration_error() from None

        tokens_raw = source.get(MAX_OUTPUT_TOKENS_ENV, "1024")
        if not isinstance(tokens_raw, str) or not tokens_raw.strip():
            raise _configuration_error()
        try:
            max_output_tokens = int(tokens_raw.strip())
        except (TypeError, ValueError):
            raise _configuration_error() from None

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout,
            max_output_tokens=max_output_tokens,
        )


# ======================================
# HTTP Provider
# ======================================


def _reject_json_constant(_value):
    raise ValueError("Non-finite JSON value")


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _post_json(
    url,
    headers,
    body,
    *,
    connect_timeout,
    read_timeout,
    max_response_bytes,
    ssl_context,
):
    """One bounded JSON POST with verified TLS and no redirect following."""

    parsed = urlsplit(url)

    if parsed.scheme == "https":
        if ssl_context is None or not parsed.hostname:
            raise CloudLlmConfigurationError(
                "Cloud LLM endpoint requires a verified TLS connection"
            )
        connection = HTTPSConnection(
            parsed.hostname,
            parsed.port or 443,
            timeout=connect_timeout,
            context=ssl_context,
        )
    elif parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
        connection = HTTPConnection(
            parsed.hostname,
            parsed.port or 80,
            timeout=connect_timeout,
        )
    else:
        raise CloudLlmConfigurationError(
            "Cloud LLM endpoint requires HTTPS"
        )

    try:
        connection.connect()
        if connection.sock is not None:
            connection.sock.settimeout(read_timeout)
        connection.request(
            "POST",
            parsed.path or "/",
            body=body,
            headers=dict(headers),
        )
        response = connection.getresponse()
        raw = response.read(max_response_bytes + 1)
        if len(raw) > max_response_bytes:
            raise CloudLlmResponseError(
                "Cloud LLM provider response exceeded the size limit"
            )
        return response.status, raw
    finally:
        try:
            connection.close()
        except OSError:
            pass


class ChatCompletionProvider(Protocol):
    """Provider protocol: one request, no retries, sanitized failures."""

    def complete(
        self, request: Mapping[str, object], *, timeout: float
    ) -> Mapping[str, object]: ...


class HttpChatCompletionProvider:
    """Production provider for OpenAI-compatible Chat Completions endpoints."""

    def __init__(
        self,
        config: CloudLlmConfig,
        *,
        http_post=None,
        ssl_context=None,
    ):
        self._config = config
        self._endpoint = config.base_url + ENDPOINT_PATH
        self._api_key = config.api_key
        self._ssl_context = (
            ssl.create_default_context()
            if ssl_context is None
            else ssl_context
        )
        if http_post is not None and not callable(http_post):
            raise ValueError("Invalid Cloud LLM HTTP transport")
        self._http_post = _post_json if http_post is None else http_post

    def __repr__(self):

        return (
            "HttpChatCompletionProvider("
            f"endpoint={self._endpoint!r})"
        )

    def complete(
        self, request: Mapping[str, object], *, timeout: float
    ) -> Mapping[str, object]:

        try:
            body = json.dumps(
                dict(request),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise CloudLlmRequestError(
                "Cloud LLM request could not be encoded"
            ) from None

        if len(body) > MAX_REQUEST_BYTES:
            raise CloudLlmRequestError(
                "Cloud LLM request exceeded the size limit"
            )

        connect_timeout = min(_CONNECT_TIMEOUT_LIMIT, timeout)

        try:
            status, raw = self._http_post(
                self._endpoint,
                {
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                body,
                connect_timeout=connect_timeout,
                read_timeout=timeout,
                max_response_bytes=MAX_RESPONSE_BYTES,
                ssl_context=self._ssl_context,
            )
        except CloudLlmError:
            raise
        except (TimeoutError, socket.timeout):
            raise CloudLlmTimeoutError(
                "Cloud LLM request timed out"
            ) from None
        except ssl.SSLError:
            raise CloudLlmConnectionError(
                "Cloud LLM TLS connection failed"
            ) from None
        except (OSError, HTTPException):
            raise CloudLlmConnectionError(
                "Cloud LLM connection failed"
            ) from None

        if status == 200:
            return self._parse_response(raw)

        if status in {401, 403}:
            raise CloudLlmAuthenticationError(
                "Cloud LLM authentication failed"
            )
        if status == 429:
            raise CloudLlmRateLimitError(
                "Cloud LLM provider rate-limited the request"
            )
        if status == 408:
            raise CloudLlmTimeoutError(
                "Cloud LLM provider request timed out"
            )
        if 400 <= status < 500:
            raise CloudLlmRequestError(
                "Cloud LLM provider rejected the request"
            )
        if 500 <= status < 600:
            raise CloudLlmProviderError(
                "Cloud LLM provider returned a server error"
            )
        raise CloudLlmResponseError(
            "Cloud LLM provider returned an unexpected HTTP status"
        )

    @staticmethod
    def _parse_response(raw) -> Mapping[str, object]:

        if len(raw) > MAX_RESPONSE_BYTES:
            raise CloudLlmResponseError(
                "Cloud LLM provider response exceeded the size limit"
            )

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise CloudLlmResponseError(
                "Cloud LLM provider response was not valid UTF-8"
            ) from None

        try:
            data = json.loads(
                text,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_json_constant,
            )
        except (ValueError, RecursionError):
            raise CloudLlmResponseError(
                "Cloud LLM provider response was not valid JSON"
            ) from None

        if type(data) is not dict:
            raise CloudLlmResponseError(
                "Cloud LLM provider response must be a JSON object"
            )

        return data


# ======================================
# Handler
# ======================================


class CloudLlmHandler:
    """Generate one chat completion per authorized LLM_INFERENCE task."""

    def __init__(
        self,
        *,
        config: CloudLlmConfig | None = None,
        provider: ChatCompletionProvider | None = None,
        environ: Mapping[str, str] | None = None,
    ):
        if config is not None and not isinstance(config, CloudLlmConfig):
            raise ValueError("Invalid Cloud LLM configuration")
        if provider is not None and not callable(
            getattr(provider, "complete", None)
        ):
            raise ValueError("Invalid Cloud LLM provider")

        self._configured = config
        self._injected_provider = provider
        self._environ = environ

        self._config: CloudLlmConfig | None = None
        self._provider: ChatCompletionProvider | None = None

    # ==================================
    # Lifecycle
    # ==================================

    def initialize(self) -> None:
        """Resolve configuration and the provider without making an API call."""

        if self._config is not None and self.health_check():
            return

        self._config = None
        self._provider = None

        try:
            config = self._configured
            if config is None:
                config = CloudLlmConfig.from_env(self._environ)
        except CloudLlmConfigurationError:
            raise
        except Exception:
            raise _configuration_error() from None

        provider = self._injected_provider
        if provider is None:
            try:
                provider = HttpChatCompletionProvider(config)
            except CloudLlmConfigurationError:
                raise
            except Exception:
                raise _configuration_error() from None

        if not callable(getattr(provider, "complete", None)):
            raise _configuration_error()

        self._config = config
        self._provider = provider

    def health_check(self) -> bool:
        """Configuration validity only; no live API call is made."""

        return (
            isinstance(self._config, CloudLlmConfig)
            and callable(getattr(self._provider, "complete", None))
        )

    def validate_input(self, grant: ExecutionRequest) -> None:
        """Validate the task payload without contacting the provider."""

        self._validated_request(grant)

    def __call__(self, grant: ExecutionRequest) -> ExecutionOutcome:
        request = self._validated_request(grant)

        if not self.health_check():
            raise CloudLlmConfigurationError(
                "Cloud LLM handler is not ready"
            )

        response = self._provider.complete(
            request,
            timeout=self._config.timeout_seconds,
        )
        output = self._validated_response(response)

        return ExecutionOutcome(success=True, output=output)

    # ==================================
    # Request Validation
    # ==================================

    def _validated_request(
        self, grant: ExecutionRequest
    ) -> dict[str, object]:

        config = self._config
        if config is None:
            raise CloudLlmConfigurationError(
                "Cloud LLM handler is not ready"
            )

        try:
            payload = grant.request.payload
        except AttributeError:
            raise InvalidTaskInput(
                "Task input must be a JSON object"
            ) from None

        if type(payload) is not dict:
            raise InvalidTaskInput("Task input must be a JSON object")

        if (
            "schema_version" not in payload
            or "prompt" not in payload
            or not set(payload) <= _INPUT_FIELDS
        ):
            raise InvalidTaskInput(
                "Task input has unsupported or missing fields"
            )

        version = payload["schema_version"]

        if type(version) is not int or version != SCHEMA_VERSION:
            raise InvalidTaskInput(
                "Unsupported task input schema version"
            )

        prompt = self._validated_text(
            payload["prompt"],
            "prompt",
            MAX_PROMPT_BYTES,
        )

        system_prompt = None
        if "system_prompt" in payload:
            system_prompt = self._validated_text(
                payload["system_prompt"],
                "system prompt",
                MAX_SYSTEM_PROMPT_BYTES,
            )

        max_tokens = config.max_output_tokens
        if "max_tokens" in payload:
            candidate = payload["max_tokens"]
            if (
                type(candidate) is not int
                or not 1 <= candidate <= config.max_output_tokens
            ):
                raise InvalidTaskInput(
                    "Task input max_tokens is outside the configured limit"
                )
            max_tokens = candidate

        temperature = None
        if "temperature" in payload:
            candidate = payload["temperature"]
            if (
                type(candidate) not in (int, float)
                or not math.isfinite(candidate)
                or not MIN_TEMPERATURE <= candidate <= MAX_TEMPERATURE
            ):
                raise InvalidTaskInput(
                    "Task input temperature is invalid"
                )
            temperature = float(candidate)

        messages = []
        if system_prompt is not None:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })
        messages.append({"role": "user", "content": prompt})

        request: dict[str, object] = {
            "model": config.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            request["temperature"] = temperature

        try:
            encoded = json.dumps(
                request,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise InvalidTaskInput(
                "Task input could not be encoded"
            ) from None

        if len(encoded) > MAX_REQUEST_BYTES:
            raise InvalidTaskInput(
                "Task input exceeds the request size limit"
            )

        return request

    @staticmethod
    def _validated_text(value, label: str, limit: int) -> str:

        if type(value) is not str or not value:
            raise InvalidTaskInput(
                f"Task input {label} must be a non-empty string"
            )

        try:
            encoded = value.encode("utf-8")
        except UnicodeEncodeError:
            raise InvalidTaskInput(
                f"Task input {label} contains invalid Unicode"
            ) from None

        if len(encoded) > limit:
            raise InvalidTaskInput(
                f"Task input {label} exceeds the size limit"
            )

        return value

    # ==================================
    # Response Validation
    # ==================================

    def _validated_response(
        self, data: Mapping[str, object]
    ) -> dict[str, object]:

        if type(data) is not dict:
            raise CloudLlmResponseError(
                "Cloud LLM response must be a JSON object"
            )

        choices = data.get("choices")
        if type(choices) is not list or not choices:
            raise CloudLlmResponseError(
                "Cloud LLM response has no usable choice"
            )

        choice = choices[0]
        if type(choice) is not dict:
            raise CloudLlmResponseError(
                "Cloud LLM response choice is invalid"
            )

        message = choice.get("message")
        if type(message) is not dict:
            raise CloudLlmResponseError(
                "Cloud LLM response message is invalid"
            )

        content = message.get("content")
        if type(content) is not str or not content:
            raise CloudLlmResponseError(
                "Cloud LLM response has no content"
            )

        try:
            content_bytes = content.encode("utf-8")
        except UnicodeEncodeError:
            raise CloudLlmResponseError(
                "Cloud LLM response content is invalid"
            ) from None

        if len(content_bytes) > MAX_OUTPUT_TEXT_BYTES:
            raise CloudLlmOutputLimitError(
                "Cloud LLM response exceeded the output size limit"
            )

        finish_reason = choice.get("finish_reason")
        if type(finish_reason) is not str or not finish_reason:
            raise CloudLlmResponseError(
                "Cloud LLM response finish_reason is missing"
            )

        if finish_reason == "length":
            raise CloudLlmOutputLimitError(
                "Cloud LLM generation reached the output token limit"
            )

        if finish_reason != "stop":
            raise CloudLlmResponseError(
                "Cloud LLM generation did not complete normally"
            )

        usage = data.get("usage")
        if type(usage) is not dict:
            raise CloudLlmResponseError(
                "Cloud LLM response usage is missing"
            )

        tokens = {}
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(name)
            if type(value) is not int or value < 0:
                raise CloudLlmResponseError(
                    "Cloud LLM response usage is invalid"
                )
            tokens[name] = value

        return {
            "schema_version": SCHEMA_VERSION,
            "model": self._config.model,
            "text": content,
            "usage": tokens,
            "finish_reason": finish_reason,
        }


# ======================================
# Registry and Policy Factories
# ======================================


def create_cloud_llm_handler_registry(
    *,
    config: CloudLlmConfig | None = None,
    provider: ChatCompletionProvider | None = None,
    environ: Mapping[str, str] | None = None,
) -> HandlerRegistry:
    """Build an explicit Registry containing only the Cloud LLM handler.

    Constructing the Registry runs initialization. Missing or invalid
    configuration fails closed: the handler is excluded from the ready
    startup snapshot, so no LLM capability is advertised.
    """

    handler = CloudLlmHandler(
        config=config,
        provider=provider,
        environ=environ,
    )

    return HandlerRegistry((
        HandlerSpec(
            task_type=TaskType.LLM_INFERENCE,
            capabilities=("llm_generation", "cloud_llm"),
            handler=handler,
            initialize=handler.initialize,
            health_check=handler.health_check,
            validate_input=handler.validate_input,
        ),
    ))


def create_cloud_llm_capability_policy() -> CapabilityPolicy:
    """Build the explicit capability policy for the Cloud LLM handler."""

    return CapabilityPolicy(
        task_capabilities={
            TaskType.LLM_INFERENCE: ("llm_generation",),
        },
        resource_capabilities={
            TaskType.LLM_INFERENCE: ("cloud_llm",),
        },
    )
