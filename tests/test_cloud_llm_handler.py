"""Cloud LLM handler tests: configuration, validation, provider, full HTTP chain.

Automated tests inject a mock provider/fake HTTP transport and never call a
real LLM API. Use ``python -m scripts.cloud_llm_smoke`` for a manual real-API
smoke test with administrator-configured credentials.
"""

import json
import logging
import socket
import ssl

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models.identity import NodeType
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import DataClassification
from backend.security.identity import generate_node_secret

from worker.agent import WorkerAgent
from worker.capability_validation import (
    CapabilityValidationStatus,
    CapabilityValidator,
    verified_task_types,
)
from worker.execution_client import (
    CHALLENGE_PATH,
    POLL_PATH,
    RESULT_PATH,
    START_PATH,
)
from worker.executor import InvalidTaskInput
from worker.handlers import (
    CloudLlmAuthenticationError,
    CloudLlmConfig,
    CloudLlmConfigurationError,
    CloudLlmConnectionError,
    CloudLlmHandler,
    CloudLlmOutputLimitError,
    CloudLlmProviderError,
    CloudLlmRateLimitError,
    CloudLlmRequestError,
    CloudLlmResponseError,
    CloudLlmTimeoutError,
    create_cloud_llm_capability_policy,
    create_cloud_llm_handler_registry,
    create_cpu_capability_policy,
    create_cpu_handler_registry,
)
from worker.handlers.cloud_llm import (
    API_KEY_ENV,
    BASE_URL_ENV,
    MAX_OUTPUT_TEXT_BYTES,
    MAX_OUTPUT_TOKENS_ENV,
    MAX_PROMPT_BYTES,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    MAX_SYSTEM_PROMPT_BYTES,
    MODEL_ENV,
    TIMEOUT_ENV,
    HttpChatCompletionProvider,
)
from worker.transport import HttpResponse
from tests.test_worker_handler_registry import (
    LoopClient,
    _make_grant,
    _make_offer,
    _make_receipt,
    agent_metrics,
    loop_for,
    make_identity,
)


LLM = TaskType.LLM_INFERENCE
CLOUD_WORKER_ID = "cloud-llm-worker"
CPU_WORKER_ID = "cpu-cloud-isolation-worker"
BASE_URL = "https://llm.example.test/v1"
API_KEY = "test-llm-api-key-private-0123456789"
MODEL = "configured-test-model"
DEFAULT_PROMPT = "Explain how AI compute scheduling works."
DEFAULT_RESPONSE_TEXT = "Generated response text."


# ======================================
# Helpers
# ======================================


def make_config(**changes):
    values = {
        "base_url": BASE_URL,
        "api_key": API_KEY,
        "model": MODEL,
        "timeout_seconds": 30.0,
        "max_output_tokens": 1024,
    }
    values.update(changes)
    return CloudLlmConfig(**values)


def make_env(**changes):
    env = {
        BASE_URL_ENV: BASE_URL,
        API_KEY_ENV: API_KEY,
        MODEL_ENV: MODEL,
        TIMEOUT_ENV: "30",
        MAX_OUTPUT_TOKENS_ENV: "1024",
    }
    env.update(changes)
    return env


def response_payload(content=DEFAULT_RESPONSE_TEXT):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "provider-echo-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 8,
            "total_tokens": 28,
        },
    }


class FakeProvider:
    def __init__(self, *, response=None, error=None):
        self.response = response_payload() if response is None else response
        self.error = error
        self.requests = []

    def complete(self, request, *, timeout):
        self.requests.append((
            json.loads(json.dumps(dict(request))),
            timeout,
        ))
        if self.error is not None:
            raise self.error
        return deepcopy(self.response)


def make_handler(provider=None, config=None):
    provider = provider if provider is not None else FakeProvider()
    handler = CloudLlmHandler(
        config=config if config is not None else make_config(),
        provider=provider,
    )
    handler.initialize()
    return handler, provider


def valid_payload(**changes):
    payload = {"schema_version": 1, "prompt": DEFAULT_PROMPT}
    payload.update(changes)
    return payload


def llm_grant(payload):
    return _make_grant(_make_offer(), task_type=LLM, payload=payload)


class _FailingTransport:
    def request(self, *args, **kwargs):
        pytest.fail("Unexpected Worker execution request")


class _LiveTransport:
    def __init__(self, client):
        self.client = client
        self.paths = []

    def request(self, path, body, *, max_response_bytes=None):
        self.paths.append(path)
        response = self.client.post(
            path,
            content=body,
            headers={"Content-Type": "application/json"},
        )
        return HttpResponse(response.status_code, response.content)


class FakeHttpPost:
    def __init__(self, *, status=200, body=None, error=None):
        self.status = status
        self.body = (
            json.dumps(response_payload()).encode("utf-8")
            if body is None
            else body
        )
        self.error = error
        self.calls = []

    def __call__(
        self, url, headers, body, *,
        connect_timeout, read_timeout, max_response_bytes, ssl_context,
    ):
        self.calls.append({
            "url": url,
            "headers": dict(headers),
            "body": bytes(body),
            "connect_timeout": connect_timeout,
            "read_timeout": read_timeout,
            "max_response_bytes": max_response_bytes,
            "ssl_context": ssl_context,
        })
        if self.error is not None:
            raise self.error
        return self.status, self.body


# ======================================
# Configuration
# ======================================


def test_config_loads_from_environment_and_hides_the_key():
    config = CloudLlmConfig.from_env(make_env())

    assert config.base_url == BASE_URL
    assert config.model == MODEL
    assert config.timeout_seconds == 30.0
    assert config.max_output_tokens == 1024
    assert API_KEY not in repr(config)


def test_loopback_http_is_allowed_for_local_development():
    config = CloudLlmConfig.from_env(
        make_env(**{BASE_URL_ENV: "http://127.0.0.1:8080/v1"})
    )
    assert config.base_url == "http://127.0.0.1:8080/v1"


@pytest.mark.parametrize(
    "env",
    [
        pytest.param({}, id="missing-all"),
        pytest.param(
            {BASE_URL_ENV: BASE_URL, MODEL_ENV: MODEL}, id="missing-key"),
        pytest.param(
            {BASE_URL_ENV: BASE_URL, API_KEY_ENV: API_KEY}, id="missing-model"),
        pytest.param(
            {API_KEY_ENV: API_KEY, MODEL_ENV: MODEL}, id="missing-url"),
        pytest.param(
            make_env(**{BASE_URL_ENV: "http://llm.example.test/v1"}),
            id="remote-http"),
        pytest.param(
            make_env(**{BASE_URL_ENV: "ftp://llm.example.test/v1"}),
            id="bad-scheme"),
        pytest.param(
            make_env(**{BASE_URL_ENV: "https://user:pass@llm.example.test/v1"}),
            id="userinfo"),
        pytest.param(
            make_env(**{BASE_URL_ENV: "https://llm.example.test/v1?x=1"}),
            id="query"),
        pytest.param(
            make_env(**{TIMEOUT_ENV: "0"}), id="zero-timeout"),
        pytest.param(
            make_env(**{TIMEOUT_ENV: "-1"}), id="negative-timeout"),
        pytest.param(
            make_env(**{TIMEOUT_ENV: "nan"}), id="nan-timeout"),
        pytest.param(
            make_env(**{TIMEOUT_ENV: "abc"}), id="non-numeric-timeout"),
        pytest.param(
            make_env(**{TIMEOUT_ENV: "301"}), id="too-long-timeout"),
        pytest.param(
            make_env(**{MAX_OUTPUT_TOKENS_ENV: "0"}), id="zero-tokens"),
        pytest.param(
            make_env(**{MAX_OUTPUT_TOKENS_ENV: "-1"}), id="negative-tokens"),
        pytest.param(
            make_env(**{MAX_OUTPUT_TOKENS_ENV: "8193"}),
            id="too-many-tokens"),
        pytest.param(
            make_env(**{MAX_OUTPUT_TOKENS_ENV: "1.5"}),
            id="non-integer-tokens"),
    ],
)
def test_invalid_configuration_is_rejected(env):
    with pytest.raises(CloudLlmConfigurationError):
        CloudLlmConfig.from_env(env)


def test_incomplete_configuration_fails_closed_without_llm_capability(
    monkeypatch,
):
    for name in (
        BASE_URL_ENV, API_KEY_ENV, MODEL_ENV, TIMEOUT_ENV,
        MAX_OUTPUT_TOKENS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    registry = create_cloud_llm_handler_registry()
    policy = create_cloud_llm_capability_policy()

    assert registry.snapshot.handlers == {}
    assert registry.capabilities == ()
    assert registry.ready() is False

    verified = CapabilityValidator.validate(registry, policy)
    assert verified.capabilities == ()
    assert verified.statuses[LLM] is not (
        CapabilityValidationStatus.VERIFIED
    )
    assert verified_task_types(verified) == ()

    agent = WorkerAgent(
        make_identity(node_type=NodeType.CLOUD_LLM),
        generate_node_secret(),
        lambda path, body: None,
        agent_metrics,
        handler_registry=registry,
        capability_policy=policy,
        execution_transport=_FailingTransport(),
    )

    assert agent.identity.capabilities == []
    assert agent._verified_task_types == ()
    assert agent._execution_ready() is False


def test_registry_advertises_only_verified_cloud_llm_capabilities():

    registry = create_cloud_llm_handler_registry(
        config=make_config(),
        provider=FakeProvider(),
    )
    policy = create_cloud_llm_capability_policy()

    verified = CapabilityValidator.validate(registry, policy)

    assert verified.capabilities == ("cloud_llm", "llm_generation")
    assert verified.by_task_type[LLM] == ("cloud_llm", "llm_generation")
    assert verified.statuses[LLM] is CapabilityValidationStatus.VERIFIED
    assert verified_task_types(verified) == (LLM,)

    agent = WorkerAgent(
        make_identity(node_type=NodeType.CLOUD_LLM),
        generate_node_secret(),
        lambda path, body: None,
        agent_metrics,
        handler_registry=registry,
        capability_policy=policy,
        execution_transport=_FailingTransport(),
    )

    assert agent.identity.capabilities == ["cloud_llm", "llm_generation"]
    assert agent._verified_task_types == (LLM,)

    # Existing CPU capability validation is unaffected.
    cpu_registry = create_cpu_handler_registry()
    cpu_policy = create_cpu_capability_policy()
    cpu_verified = CapabilityValidator.validate(cpu_registry, cpu_policy)
    assert (
        cpu_verified.statuses[TaskType.CLASSIFICATION]
        is CapabilityValidationStatus.VERIFIED
    )


# ======================================
# Input Validation
# ======================================


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not-an-object", id="not-an-object"),
        pytest.param({"prompt": DEFAULT_PROMPT}, id="missing-schema"),
        pytest.param({"schema_version": 1}, id="missing-prompt"),
        pytest.param(
            valid_payload(extra="unexpected"), id="unknown-field"),
        pytest.param(
            {"schema_version": True, "prompt": DEFAULT_PROMPT},
            id="bool-schema",
        ),
        pytest.param(
            {"schema_version": 2, "prompt": DEFAULT_PROMPT},
            id="wrong-schema",
        ),
        pytest.param(
            {"schema_version": "1", "prompt": DEFAULT_PROMPT},
            id="string-schema",
        ),
        pytest.param(
            {"schema_version": 1, "prompt": ""}, id="empty-prompt"),
        pytest.param(
            {"schema_version": 1, "prompt": 7}, id="non-string-prompt"),
        pytest.param(
            valid_payload(system_prompt=7), id="non-string-system"),
        pytest.param(
            valid_payload(system_prompt=""), id="empty-system"),
        pytest.param(
            valid_payload(max_tokens=True), id="bool-max-tokens"),
        pytest.param(
            valid_payload(max_tokens=0), id="zero-max-tokens"),
        pytest.param(
            valid_payload(max_tokens=1025), id="over-cap-max-tokens"),
        pytest.param(
            valid_payload(max_tokens="10"), id="string-max-tokens"),
        pytest.param(
            valid_payload(temperature=-0.1), id="negative-temperature"),
        pytest.param(
            valid_payload(temperature=2.1), id="high-temperature"),
        pytest.param(
            valid_payload(temperature=float("nan")), id="nan-temperature"),
        pytest.param(
            valid_payload(temperature=float("inf")),
            id="infinite-temperature"),
        pytest.param(
            valid_payload(temperature="0.3"), id="string-temperature"),
        pytest.param(
            valid_payload(temperature=True), id="bool-temperature"),
        pytest.param(
            {"schema_version": 1, "prompt": "x" * (MAX_PROMPT_BYTES + 1)},
            id="oversized-prompt",
        ),
        pytest.param(
            valid_payload(
                system_prompt="y" * (MAX_SYSTEM_PROMPT_BYTES + 1)
            ),
            id="oversized-system",
        ),
        pytest.param(
            {"schema_version": 1, "prompt": "\ud800"},
            id="invalid-unicode",
        ),
    ],
)
def test_invalid_input_is_rejected_without_contacting_the_provider(payload):
    handler, provider = make_handler()

    with pytest.raises(InvalidTaskInput):
        handler.validate_input(llm_grant(payload))

    assert provider.requests == []


def test_request_uses_configuration_and_cannot_override_it():
    handler, provider = make_handler()

    outcome = handler(llm_grant(valid_payload(
        system_prompt="You are a technical assistant.",
        max_tokens=100,
        temperature=0.3,
    )))

    assert outcome.success is True
    assert len(provider.requests) == 1

    request, timeout = provider.requests[0]

    assert request == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a technical assistant."},
            {"role": "user", "content": DEFAULT_PROMPT},
        ],
        "max_tokens": 100,
        "temperature": 0.3,
    }
    assert timeout == 30.0
    assert API_KEY not in json.dumps(request)


def test_request_defaults_when_optional_fields_are_absent():
    handler, provider = make_handler()

    handler(llm_grant(valid_payload()))

    request, _timeout = provider.requests[0]

    assert request["max_tokens"] == 1024
    assert "temperature" not in request
    assert request["messages"] == [
        {"role": "user", "content": DEFAULT_PROMPT},
    ]


# ======================================
# Response Validation
# ======================================


def test_valid_response_is_mapped_to_the_declared_output_protocol():
    handler, provider = make_handler()

    outcome = handler(llm_grant(valid_payload()))
    output = outcome.output

    assert provider.requests and len(provider.requests) == 1
    assert output == {
        "schema_version": 1,
        "model": MODEL,
        "text": DEFAULT_RESPONSE_TEXT,
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 8,
            "total_tokens": 28,
        },
        "finish_reason": "stop",
    }
    assert API_KEY not in json.dumps(output)


def _set_content(value):
    def mutate(response):
        response["choices"][0]["message"]["content"] = value
    return mutate


def _set_finish_reason(value):
    def mutate(response):
        response["choices"][0]["finish_reason"] = value
    return mutate


def _set_usage(value):
    def mutate(response):
        response["usage"] = value
    return mutate


@pytest.mark.parametrize(
    ("mutate", "error_type"),
    [
        pytest.param(
            lambda response: response.update({"choices": []}),
            CloudLlmResponseError,
            id="empty-choices",
        ),
        pytest.param(
            lambda response: response.pop("choices"),
            CloudLlmResponseError,
            id="missing-choices",
        ),
        pytest.param(
            lambda response: response.update({"choices": "x"}),
            CloudLlmResponseError,
            id="choices-not-list",
        ),
        pytest.param(
            lambda response: response.update({"choices": [None]}),
            CloudLlmResponseError,
            id="choice-not-dict",
        ),
        pytest.param(
            lambda response: response["choices"][0].update({"message": None}),
            CloudLlmResponseError,
            id="message-not-dict",
        ),
        pytest.param(
            _set_content(""), CloudLlmResponseError, id="empty-content",
        ),
        pytest.param(
            _set_content(7), CloudLlmResponseError, id="non-string-content",
        ),
        pytest.param(
            lambda response: response["choices"][0].pop("finish_reason"),
            CloudLlmResponseError,
            id="missing-finish-reason",
        ),
        pytest.param(
            _set_finish_reason(7), CloudLlmResponseError,
            id="non-string-finish-reason",
        ),
        pytest.param(
            _set_finish_reason("length"), CloudLlmOutputLimitError,
            id="length-finish-reason",
        ),
        pytest.param(
            _set_finish_reason("content_filter"), CloudLlmResponseError,
            id="content-filter-finish-reason",
        ),
        pytest.param(
            _set_usage(None), CloudLlmResponseError, id="missing-usage",
        ),
        pytest.param(
            lambda response: response.pop("usage"), CloudLlmResponseError,
            id="absent-usage",
        ),
        pytest.param(
            _set_usage({"prompt_tokens": True, "completion_tokens": 1,
                        "total_tokens": 2}),
            CloudLlmResponseError,
            id="bool-usage",
        ),
        pytest.param(
            _set_usage({"prompt_tokens": 1.5, "completion_tokens": 1,
                        "total_tokens": 2}),
            CloudLlmResponseError,
            id="float-usage",
        ),
        pytest.param(
            _set_usage({"prompt_tokens": -1, "completion_tokens": 1,
                        "total_tokens": 2}),
            CloudLlmResponseError,
            id="negative-usage",
        ),
        pytest.param(
            _set_usage({"prompt_tokens": 1, "completion_tokens": 1}),
            CloudLlmResponseError,
            id="incomplete-usage",
        ),
        pytest.param(
            _set_content("x" * (MAX_OUTPUT_TEXT_BYTES + 1)),
            CloudLlmOutputLimitError,
            id="oversized-output-text",
        ),
    ],
)
def test_invalid_provider_response_is_rejected(mutate, error_type):
    response = response_payload()
    mutate(response)
    handler, provider = make_handler(provider=FakeProvider(response=response))

    with pytest.raises(error_type) as error:
        handler(llm_grant(valid_payload()))

    assert len(provider.requests) == 1
    assert API_KEY not in str(error.value)
    assert DEFAULT_PROMPT not in str(error.value)


def test_non_object_provider_response_is_rejected():
    handler, _provider = make_handler(provider=FakeProvider(response=[1, 2]))

    with pytest.raises(CloudLlmResponseError):
        handler(llm_grant(valid_payload()))


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            CloudLlmAuthenticationError("authentication failed"), id="auth"),
        pytest.param(
            CloudLlmRateLimitError("rate limited"), id="rate-limit"),
        pytest.param(
            CloudLlmProviderError("provider failed"), id="provider"),
        pytest.param(
            CloudLlmConnectionError("connection failed"), id="connection"),
        pytest.param(
            CloudLlmTimeoutError("timed out"), id="timeout"),
        pytest.param(
            CloudLlmRequestError("bad request"), id="request"),
        pytest.param(
            CloudLlmOutputLimitError("output limited"), id="output-limit"),
    ],
)
def test_provider_errors_are_not_retried_and_are_sanitized(error):
    handler, provider = make_handler(provider=FakeProvider(error=error))

    with pytest.raises(type(error)) as raised:
        handler(llm_grant(valid_payload()))

    assert raised.value is error
    assert len(provider.requests) == 1
    assert API_KEY not in str(raised.value)


def test_handler_logs_never_contain_credentials_or_prompts(caplog):
    handler, _provider = make_handler()

    with caplog.at_level(logging.DEBUG):
        handler(llm_grant(valid_payload()))

    assert API_KEY not in caplog.text
    assert DEFAULT_PROMPT not in caplog.text


# ======================================
# Production HTTP Provider
# ======================================


def test_http_provider_builds_openai_compatible_request():
    http_post = FakeHttpPost(
        body=json.dumps(response_payload()).encode("utf-8")
    )
    config = make_config()
    provider = HttpChatCompletionProvider(config, http_post=http_post)

    result = provider.complete(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
        },
        timeout=30.0,
    )

    assert result == response_payload()
    assert len(http_post.calls) == 1
    call = http_post.calls[0]

    assert call["url"] == BASE_URL + "/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["headers"]["Accept"] == "application/json"
    assert json.loads(call["body"]) == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
    }
    assert call["connect_timeout"] == 10.0
    assert call["read_timeout"] == 30.0
    assert call["max_response_bytes"] == MAX_RESPONSE_BYTES
    assert call["ssl_context"].verify_mode == ssl.CERT_REQUIRED
    assert call["ssl_context"].check_hostname is True
    assert API_KEY not in repr(provider)
    assert API_KEY not in repr(config)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, CloudLlmAuthenticationError),
        (403, CloudLlmAuthenticationError),
        (408, CloudLlmTimeoutError),
        (429, CloudLlmRateLimitError),
        (400, CloudLlmRequestError),
        (404, CloudLlmRequestError),
        (422, CloudLlmRequestError),
        (500, CloudLlmProviderError),
        (503, CloudLlmProviderError),
        (302, CloudLlmResponseError),
    ],
)
def test_http_provider_maps_status_codes_without_following_redirects(
    status, error_type,
):
    http_post = FakeHttpPost(status=status, body=b"{}")
    provider = HttpChatCompletionProvider(
        make_config(), http_post=http_post,
    )

    with pytest.raises(error_type):
        provider.complete({"messages": []}, timeout=30.0)

    assert len(http_post.calls) == 1


@pytest.mark.parametrize(
    ("transport_error", "error_type"),
    [
        pytest.param(socket.timeout("timeout"), CloudLlmTimeoutError,
                     id="socket-timeout"),
        pytest.param(TimeoutError("timeout"), CloudLlmTimeoutError,
                     id="timeout-error"),
        pytest.param(ssl.SSLError("tls"), CloudLlmConnectionError,
                     id="tls-error"),
        pytest.param(ConnectionResetError("reset"), CloudLlmConnectionError,
                     id="connection-reset"),
        pytest.param(OSError("network"), CloudLlmConnectionError,
                     id="network-error"),
    ],
)
def test_http_provider_maps_transport_errors(transport_error, error_type):
    http_post = FakeHttpPost(error=transport_error)
    provider = HttpChatCompletionProvider(
        make_config(), http_post=http_post,
    )

    with pytest.raises(error_type):
        provider.complete({"messages": []}, timeout=30.0)

    assert len(http_post.calls) == 1


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"not-json", id="invalid-json"),
        pytest.param(b"[]", id="not-an-object"),
        pytest.param(b"\xff", id="invalid-utf8"),
        pytest.param(
            b"x" * (MAX_RESPONSE_BYTES + 1), id="oversized-response"),
    ],
)
def test_http_provider_rejects_malformed_responses(body):
    http_post = FakeHttpPost(status=200, body=body)
    provider = HttpChatCompletionProvider(
        make_config(), http_post=http_post,
    )

    with pytest.raises(CloudLlmResponseError):
        provider.complete({"messages": []}, timeout=30.0)


def test_http_provider_rejects_oversized_request_bodies():
    provider = HttpChatCompletionProvider(
        make_config(), http_post=FakeHttpPost(),
    )

    with pytest.raises(CloudLlmRequestError):
        provider.complete(
            {"messages": [{"role": "user", "content": "x" * MAX_REQUEST_BYTES}]},
            timeout=30.0,
        )


# ======================================
# Full HTTP Worker Execution Chain
# ======================================


def test_cloud_llm_worker_completes_the_full_http_chain():

    provider = FakeProvider()
    registry = create_cloud_llm_handler_registry(
        config=make_config(), provider=provider,
    )
    policy = create_cloud_llm_capability_policy()

    cloud_identity = make_identity(
        node_id=CLOUD_WORKER_ID,
        node_type=NodeType.CLOUD_LLM,
    )
    cpu_identity = make_identity(node_id=CPU_WORKER_ID)
    cloud_secret = generate_node_secret()
    cpu_secret = generate_node_secret()

    app = create_app(
        node_secrets={
            CLOUD_WORKER_ID: cloud_secret,
            CPU_WORKER_ID: cpu_secret,
        },
        execution_tick_interval=3600.0,
    )

    with TestClient(app) as http:

        def post(path, body):
            response = http.post(path, json=body)
            return response.status_code, response.json()

        cloud_transport = _LiveTransport(http)
        cloud_agent = WorkerAgent(
            cloud_identity, cloud_secret, post, agent_metrics,
            handler_registry=registry,
            capability_policy=policy,
            execution_transport=cloud_transport,
        )
        cpu_agent = WorkerAgent(
            cpu_identity, cpu_secret, post, agent_metrics,
            handler_registry=create_cpu_handler_registry(),
            capability_policy=create_cpu_capability_policy(),
            execution_transport=_FailingTransport(),
        )

        cloud_agent.step()
        cpu_agent.step()

        assert cloud_agent.identity.capabilities == [
            "cloud_llm", "llm_generation",
        ]
        assert cpu_agent.identity.capabilities == [
            "classification", "cpu_compute",
        ]

        nodes = app.state.node_registry

        for worker_id in (CLOUD_WORKER_ID, CPU_WORKER_ID):
            node = nodes.get(worker_id, refresh_runtime=False)
            nodes.approve_node(
                worker_id,
                expected_version=node.trust.version,
                approved_by="cloud-llm-admin",
                allowed_data_classes=[
                    DataClassification.PUBLIC,
                    DataClassification.INTERNAL,
                ],
                expires_at=(
                    datetime.now(timezone.utc) + timedelta(hours=1)
                ),
            )

        task = app.state.task_service.submit_task(TaskRequest(
            task_type=LLM,
            required_capabilities=["llm_generation", "cloud_llm"],
            payload=valid_payload(
                system_prompt="You are a technical assistant.",
                max_tokens=128,
                temperature=0.2,
            ),
        ))
        dispatcher = app.state.execution_dispatcher
        scheduled = dispatcher.schedule_next()

        assert scheduled is not None
        assert scheduled.task_id == task.task_id
        assert scheduled.selected_node_id == CLOUD_WORKER_ID

        cloud_agent._heartbeat_ready.set()

        state = cloud_agent.execution_loop.run_once()

        assert state.value == "idle"
        assert cloud_transport.paths == [
            CHALLENGE_PATH,
            POLL_PATH,
            CHALLENGE_PATH,
            START_PATH,
            CHALLENGE_PATH,
            RESULT_PATH,
        ]

        completed = dispatcher.get_execution_snapshot(task.task_id)
        receipt = completed.receipt

        assert completed.task.status.value == "completed"
        assert completed.attempt is not None
        assert completed.attempt.status.value == "completed"
        assert receipt is not None
        assert receipt.status.value == "completed"
        assert receipt.worker_id == CLOUD_WORKER_ID
        assert cloud_agent.execution_loop.pending_result is None

        output = completed.task.result.output
        assert output["model"] == MODEL
        assert output["text"] == DEFAULT_RESPONSE_TEXT
        assert output["finish_reason"] == "stop"
        assert output["usage"]["total_tokens"] == 28

        assert len(provider.requests) == 1
        request, _timeout = provider.requests[0]
        assert request["model"] == MODEL
        assert request["max_tokens"] == 128
        assert request["temperature"] == 0.2
        assert request["messages"][0]["role"] == "system"
        assert request["messages"][1] == {
            "role": "user", "content": DEFAULT_PROMPT,
        }
        assert API_KEY not in json.dumps(
            receipt.model_dump(mode="json")
        )


def test_cloud_llm_failure_uses_existing_failure_result_flow():

    provider = FakeProvider(
        error=CloudLlmRateLimitError("rate limited")
    )
    registry = create_cloud_llm_handler_registry(
        config=make_config(), provider=provider,
    )
    client = LoopClient(
        polls=[_make_offer()],
        starts=[
            lambda offer: _make_grant(
                offer, task_type=LLM, payload=valid_payload(),
            )
        ],
        submissions=[_make_receipt],
    )
    loop = loop_for(
        client,
        registry.executor_for_task_types((LLM,)),
        ready=lambda: True,
    )

    loop.run_once()

    [(result, _max_attempts)] = client.result_calls

    assert result.success is False
    assert result.error_code == "execution_failed"
    assert result.output is None
    assert loop.last_receipt is not None
    assert loop.last_receipt.status.value == "failed"
    assert len(provider.requests) == 1
