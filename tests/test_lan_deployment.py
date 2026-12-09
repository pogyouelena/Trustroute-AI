"""Focused tests for Stage 5.1 LAN deployment validation helpers."""

from __future__ import annotations

import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from backend.security.identity import generate_node_secret
from backend.security.task_encryption import generate_task_encryption_key
from scripts.lan_deployment import (
    check_health,
    main,
    validate_controller_environment,
    validate_worker_environment,
)


def controller_environment(tmp_path, *, worker_ids=("lan-cpu-worker",)):
    node_secrets = {worker_id: generate_node_secret() for worker_id in worker_ids}
    return {
        "DATABASE_URL": f"sqlite:///{(tmp_path / 'lan.db').as_posix()}",
        "TRUSTROUTE_TASK_ENCRYPTION_KEY": generate_task_encryption_key(),
        "TRUSTROUTE_NODE_SECRETS": json.dumps(node_secrets),
        "TRUSTROUTE_ADMIN_ID": "lan-admin",
        "TRUSTROUTE_ADMIN_TOKEN": secrets.token_hex(32),
    }


def worker_file(tmp_path, **overrides):
    values = {
        "WORKER_NODE_ID": "lan-cpu-worker",
        "WORKER_NODE_NAME": "LAN CPU Worker",
        "WORKER_NODE_TYPE": "edge_worker",
        "WORKER_CONTROLLER_URL": "http://127.0.0.1:8443",
        "WORKER_ENDPOINT": "http://127.0.0.1:9101",
        "WORKER_NODE_SECRET": generate_node_secret(),
        "WORKER_GPU_INDEX": "0",
        "WORKER_HEARTBEAT_INTERVAL": "5",
        "WORKER_HTTP_TIMEOUT": "10",
    }
    values.update(overrides)
    path = tmp_path / "worker.env"
    path.write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )
    return path, values


def test_valid_controller_environment(tmp_path):
    environment = controller_environment(tmp_path)
    result = validate_controller_environment(
        environment, env_file=tmp_path / "missing.env",
    )
    assert result["ok"] is True
    assert result["errors"] == []
    assert result["info"]["database_file_backed"] is True
    assert result["info"]["database_memory"] is False
    assert result["info"]["worker_count"] == 1
    assert result["info"]["worker_ids"] == ["lan-cpu-worker"]
    assert result["info"]["admin_configured"] is True
    assert result["info"]["task_key_configured"] is True


def test_missing_controller_configuration_fails_safely(tmp_path):
    result = validate_controller_environment(
        {}, env_file=tmp_path / "missing.env",
    )
    assert result["ok"] is False
    assert len(result["errors"]) >= 4
    assert all("TRUSTROUTE" in item or "DATABASE_URL" in item for item in result["errors"])


def test_invalid_controller_secrets_are_not_echoed(tmp_path):
    environment = controller_environment(tmp_path)
    marker = "synthetic-secret-marker-0123456789"
    environment["TRUSTROUTE_TASK_ENCRYPTION_KEY"] = marker
    environment["TRUSTROUTE_NODE_SECRETS"] = json.dumps({
        "lan-cpu-worker": "not-a-valid-secret-" + marker,
    })
    environment["TRUSTROUTE_ADMIN_TOKEN"] = marker
    result = validate_controller_environment(
        environment, env_file=tmp_path / "missing.env",
    )
    assert result["ok"] is False
    serialized = json.dumps(result)
    assert marker not in serialized


def test_memory_database_is_rejected_for_lan(tmp_path):
    environment = controller_environment(tmp_path)
    environment["DATABASE_URL"] = "sqlite:///:memory:"
    result = validate_controller_environment(
        environment, env_file=tmp_path / "missing.env",
    )
    assert result["ok"] is False
    assert result["info"]["database_memory"] is True


def test_duplicate_worker_secrets_are_rejected(tmp_path):
    environment = controller_environment(
        tmp_path, worker_ids=("lan-cpu-worker", "lan-gpu-worker"),
    )
    shared = generate_node_secret()
    environment["TRUSTROUTE_NODE_SECRETS"] = json.dumps({
        "lan-cpu-worker": shared,
        "lan-gpu-worker": shared,
    })
    result = validate_controller_environment(
        environment, env_file=tmp_path / "missing.env",
    )
    assert result["ok"] is False
    assert any("TRUSTROUTE_NODE_SECRETS" in item for item in result["errors"])
    assert shared not in json.dumps(result)


def test_valid_worker_file_accepts_loopback_tunnel_url(tmp_path):
    path, values = worker_file(tmp_path)
    result = validate_worker_environment(path)
    assert result["ok"] is True
    assert result["errors"] == []
    assert result["info"]["node_id"] == values["WORKER_NODE_ID"]
    assert result["info"]["node_type"] == "edge_worker"
    assert result["info"]["transport"] == "loopback_http_for_secure_tunnel"


def test_worker_remote_plain_http_is_rejected(tmp_path):
    path, values = worker_file(
        tmp_path,
        WORKER_CONTROLLER_URL="http://192.0.2.10:8000",
    )
    result = validate_worker_environment(path)
    assert result["ok"] is False
    assert any("HTTPS" in item or "tunnel" in item for item in result["errors"])
    assert values["WORKER_NODE_SECRET"] not in json.dumps(result)


def test_worker_https_url_is_accepted(tmp_path):
    path, _values = worker_file(
        tmp_path,
        WORKER_CONTROLLER_URL="https://controller.example.lan:8443",
    )
    result = validate_worker_environment(path)
    assert result["ok"] is True
    assert result["info"]["transport"] == "https"


def test_invalid_worker_file_and_secret_fail_safely(tmp_path):
    missing = validate_worker_environment(tmp_path / "absent.env")
    assert missing["ok"] is False

    path, values = worker_file(
        tmp_path,
        WORKER_NODE_SECRET="synthetic-invalid-worker-secret-marker",
    )
    result = validate_worker_environment(path)
    assert result["ok"] is False
    assert values["WORKER_NODE_SECRET"] not in json.dumps(result)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({
                "status": "ok",
                "execution_state": "available",
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/openapi.json":
            body = json.dumps({
                "openapi": "3.1.0",
                "paths": {"/health": {}, "/api/v1/tasks": {}},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, format, *args):
        return


def _serve_health():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_health_check_success_and_failure():
    server, thread = _serve_health()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        result = check_health(url, timeout=2.0)
        assert result["ok"] is True
        assert result["health_status"] == 200
        assert result["execution_state"] == "available"
        assert result["openapi_status"] == 200
        assert result["openapi_paths"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    invalid = check_health("not-a-url", timeout=1.0)
    assert invalid["ok"] is False
    unreachable = check_health("http://127.0.0.1:1", timeout=0.2)
    assert unreachable["ok"] is False


def test_cli_validation_output_does_not_echo_secrets(
    tmp_path, monkeypatch, capsys,
):
    environment = controller_environment(tmp_path)
    env_file = tmp_path / "lan.env"
    env_file.write_text(
        "\n".join(f"{key}={value}" for key, value in environment.items()) + "\n",
        encoding="utf-8",
    )
    for key in (
        "DATABASE_URL",
        "TRUSTROUTE_TASK_ENCRYPTION_KEY",
        "TRUSTROUTE_NODE_SECRETS",
        "TRUSTROUTE_ADMIN_ID",
        "TRUSTROUTE_ADMIN_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    exit_code = main(["validate-controller", "--env-file", str(env_file)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert environment["TRUSTROUTE_TASK_ENCRYPTION_KEY"] not in output
    assert environment["TRUSTROUTE_ADMIN_TOKEN"] not in output
    assert environment["TRUSTROUTE_NODE_SECRETS"] not in output
    assert "lan-admin" in output
