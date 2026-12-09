"""Safe LAN deployment validation helpers.

The helpers in this module inspect configuration and optional HTTP health
endpoints. They do not start services, modify firewall/TLS configuration, print
credentials or contact Workers. The PowerShell deployment wrappers call these
functions so validation logic stays testable and consistent.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values

from backend.core.config import (
    ENV_FILE,
    load_admin_credentials,
    load_database_url,
    load_node_secrets,
)
from backend.database.db import parse_database_url
from backend.security.task_encryption import TaskCipher
from worker.config import load_worker_config
from worker.transport import HttpTransport


MAX_HEALTH_BODY_BYTES = 1024 * 1024


def validate_controller_environment(
    environ: Mapping[str, str] | None = None,
    *,
    env_file: Path = ENV_FILE,
) -> dict[str, Any]:
    """Validate effective Controller configuration without revealing secrets."""
    errors: list[str] = []
    info: dict[str, Any] = {
        "database_configured": False,
        "database_file_backed": False,
        "worker_count": 0,
        "admin_configured": False,
        "admin_id": None,
        "task_key_configured": False,
    }

    try:
        database_url = load_database_url(env_file=env_file, environ=environ)
    except Exception:
        database_url = None
    if not database_url:
        errors.append("DATABASE_URL is required for persistent LAN Controller mode")
    else:
        try:
            location = parse_database_url(database_url)
        except Exception:
            errors.append("DATABASE_URL is not a supported SQLite URL")
        else:
            info["database_configured"] = True
            info["database_file_backed"] = not location.is_memory
            info["database_memory"] = location.is_memory
            if location.is_memory:
                errors.append(
                    "DATABASE_URL must be file-backed for the LAN Controller"
                )

    node_secrets: dict[str, str] = {}
    try:
        node_secrets = load_node_secrets(
            env_file=env_file, environ=environ,
        )
    except Exception:
        errors.append("TRUSTROUTE_NODE_SECRETS is missing or invalid")
    if not node_secrets:
        if not any("TRUSTROUTE_NODE_SECRETS" in item for item in errors):
            errors.append("TRUSTROUTE_NODE_SECRETS must contain at least one Worker")
    info["worker_count"] = len(node_secrets)
    info["worker_ids"] = sorted(node_secrets)

    try:
        file_config = dotenv_values(env_file, interpolate=False)
        task_environment = {
            str(key): str(value)
            for key, value in file_config.items()
            if value is not None
        }
        task_environment.update(
            os.environ if environ is None else environ
        )
        TaskCipher.from_env(task_environment)
        info["task_key_configured"] = True
    except Exception:
        errors.append("TRUSTROUTE_TASK_ENCRYPTION_KEY is missing or invalid")

    try:
        admin = load_admin_credentials(
            node_secrets, env_file=env_file, environ=environ,
        )
    except Exception:
        admin = None
    if admin is None:
        errors.append(
            "TRUSTROUTE_ADMIN_ID/TRUSTROUTE_ADMIN_TOKEN are missing or invalid"
        )
    else:
        info["admin_configured"] = True
        info["admin_id"] = admin.admin_id

    return {"ok": not errors, "errors": errors, "info": info}


def validate_worker_environment(env_file: str | Path) -> dict[str, Any]:
    """Validate one Worker environment file and its Controller transport URL."""
    path = Path(env_file)
    errors: list[str] = []
    info: dict[str, Any] = {}
    try:
        config = load_worker_config(path)
    except (OSError, ValueError) as error:
        errors.append(f"Worker configuration is invalid: {error}")
    else:
        info.update({
            "node_id": config.identity.node_id,
            "node_type": config.identity.node_type.value,
            "worker_endpoint": config.identity.endpoint,
            "heartbeat_interval": config.heartbeat_interval,
            "http_timeout": config.http_timeout,
        })
        try:
            transport = HttpTransport(
                config.controller_url,
                timeout=config.http_timeout,
            )
        except ValueError:
            errors.append(
                "WORKER_CONTROLLER_URL is invalid; remote Controller URLs must "
                "use HTTPS or a secure loopback tunnel"
            )
        else:
            info["controller_scheme"] = transport.scheme
            info["controller_host"] = transport.host
            info["controller_port"] = transport.port
            info["transport"] = (
                "https" if transport.scheme == "https"
                else "loopback_http_for_secure_tunnel"
            )
    return {"ok": not errors, "errors": errors, "info": info}


def _read_bounded_json(response, limit: int = MAX_HEALTH_BODY_BYTES):
    raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Response exceeded the health-check size limit")
    if not raw:
        return None
    return json.loads(raw)


def check_health(
    controller_url: str,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Check Controller health/OpenAPI over HTTP or verified HTTPS."""
    result: dict[str, Any] = {
        "ok": False,
        "controller_url": controller_url,
        "health_status": None,
        "execution_state": None,
        "openapi_status": None,
        "openapi_paths": None,
        "errors": [],
    }
    parsed = urllib.parse.urlsplit(controller_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        result["errors"].append(
            "Controller URL must be an HTTP(S) base URL without credentials"
        )
        return result
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        result["errors"].append("Timeout must be positive")
        return result

    base = controller_url.rstrip("/")
    for path, label in (("/health", "health"), ("/openapi.json", "openapi")):
        try:
            request = urllib.request.Request(
                base + path, method="GET",
                headers={"Accept": "application/json"},
            )
            with urllib.request.urlopen(
                request, timeout=timeout,
            ) as response:
                status_code = response.status
                payload = _read_bounded_json(response)
        except urllib.error.HTTPError as error:
            status_code = error.code
            payload = None
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
            result["errors"].append(f"Controller {label} request failed")
            return result

        if label == "health":
            result["health_status"] = status_code
            if status_code == 200 and isinstance(payload, dict):
                result["execution_state"] = payload.get("execution_state")
            else:
                result["errors"].append("Controller health endpoint is not ready")
        else:
            result["openapi_status"] = status_code
            if status_code == 200 and isinstance(payload, dict):
                paths = payload.get("paths")
                if isinstance(paths, dict):
                    result["openapi_paths"] = len(paths)
                else:
                    result["errors"].append("Controller OpenAPI schema is invalid")
            else:
                result["errors"].append("Controller OpenAPI endpoint is unavailable")

    result["ok"] = not result["errors"]
    return result


def _emit(payload: dict[str, Any], exit_code: int) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TrustRoute AI LAN deployment validation helpers",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    controller = subparsers.add_parser("validate-controller")
    controller.add_argument(
        "--env-file", default=str(ENV_FILE),
        help="Controller environment file (default: project .env)",
    )

    worker = subparsers.add_parser("validate-worker")
    worker.add_argument(
        "--env-file", required=True,
        help="Worker environment file",
    )

    health = subparsers.add_parser("health")
    health.add_argument(
        "--url", default="http://127.0.0.1:8000",
        help="Controller base URL",
    )
    health.add_argument(
        "--timeout", type=float, default=5.0,
        help="HTTP timeout seconds",
    )

    args = parser.parse_args(argv)
    if args.command == "validate-controller":
        result = validate_controller_environment(
            env_file=Path(args.env_file),
        )
        return _emit(result, 0 if result["ok"] else 2)
    if args.command == "validate-worker":
        result = validate_worker_environment(args.env_file)
        return _emit(result, 0 if result["ok"] else 2)
    if args.command == "health":
        result = check_health(args.url, timeout=args.timeout)
        return _emit(result, 0 if result["ok"] else 1)
    parser.error("Unsupported command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
