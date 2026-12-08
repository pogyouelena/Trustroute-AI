"""End-to-end multi-Worker demo using only existing HTTP interfaces.

The script starts a real Controller process and up to three real Worker
processes (CPU, GPU, Cloud LLM), registers their identities, approves trust
through the administrative Trust API, verifies Runtime status, submits tasks
through the authenticated Task API, and prints automatic Worker selection,
progress, results, and ResultReceipts.

There are no mocks here. The Cloud LLM profile only runs when a real provider
configuration is present in the current process environment:

    TRUSTROUTE_LLM_BASE_URL, TRUSTROUTE_LLM_API_KEY, TRUSTROUTE_LLM_MODEL

Without those variables the Cloud LLM Worker is skipped and reported, so the
demo never pretends a mocked completion happened. The GPU profile requires a
CUDA-enabled Python interpreter (``--gpu-python``).

PowerShell example (run from the repository root):

    .venv\\Scripts\\python.exe -m scripts.demo_multi_worker `
        --gpu-python D:\\Coding\\python.exe
"""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.security.identity import generate_node_secret


TERMINAL_STATUSES = frozenset({
    "completed", "failed", "rejected", "cancelled",
})
LLM_ENVIRONMENT = (
    "TRUSTROUTE_LLM_BASE_URL",
    "TRUSTROUTE_LLM_API_KEY",
    "TRUSTROUTE_LLM_MODEL",
)

CLASSIFICATION_PAYLOAD = {
    "schema_version": 1,
    "text": "The service is excellent and reliable.",
}
EMBEDDING_PAYLOAD = {
    "schema_version": 1,
    "texts": [
        "TrustRoute AI distributes trusted computing tasks.",
        "可信计算节点负责执行 AI 推理任务。",
    ],
}
LLM_PAYLOAD = {
    "schema_version": 1,
    "prompt": "Explain how AI compute scheduling works in one sentence.",
    "max_tokens": 128,
    "temperature": 0.2,
}


# ======================================
# HTTP helpers
# ======================================


def http_json(method, url, *, payload=None, token=None, timeout=10.0):
    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    if token is not None:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(
        url, data=data, headers=headers, method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            body = {"detail": "unreadable error response"}
        return error.code, body
    except (urllib.error.URLError, OSError):
        # Controller/Worker may still be starting; callers poll with a deadline.
        return 0, None


def wait_for(description, check, *, timeout, interval=0.25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(interval)
    raise RuntimeError(f"Timed out waiting for {description}")


def free_loopback_port(host):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def trust_status(node):
    trust = node.get("trust") or {}
    return node.get("trust_status") or trust.get("status")


def runtime_status(node):
    runtime = node.get("runtime") or {}
    return runtime.get("status")


def tail(path, limit=25):
    try:
        lines = Path(path).read_text(
            encoding="utf-8", errors="replace",
        ).splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-limit:])


# ======================================
# Subprocess management
# ======================================


class DemoProcesses:
    def __init__(self):
        self._processes = []

    def start(self, name, command, *, env, log_path):
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            [str(part) for part in command],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._processes.append((name, process, str(log_path), stream))
        return process

    def ensure_running(self, name):
        for process_name, process, log_path, _stream in self._processes:
            if process_name == name and process.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with code {process.returncode}\n"
                    f"--- {name} log tail ---\n{tail(log_path)}"
                )

    def stop_all(self):
        for name, process, _log_path, stream in reversed(self._processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            stream.close()
        self._processes.clear()


# ======================================
# Demo
# ======================================


def write_worker_env(
    directory, *, node_id, name, node_type, endpoint, secret, controller_url,
):
    path = Path(directory) / f".env.worker.{node_id}"
    path.write_text(
        "\n".join([
            f"WORKER_NODE_ID={node_id}",
            f"WORKER_NODE_NAME={name}",
            f"WORKER_NODE_TYPE={node_type}",
            f"WORKER_CONTROLLER_URL={controller_url}",
            f"WORKER_ENDPOINT={endpoint}",
            f"WORKER_NODE_SECRET={secret}",
            "WORKER_GPU_INDEX=0",
            "WORKER_HEARTBEAT_INTERVAL=5",
            "WORKER_HTTP_TIMEOUT=10",
            "",
        ]),
        encoding="utf-8",
    )
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="TrustRoute AI end-to-end multi-Worker demo",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=None,
        help="Controller port (default: a free loopback port)",
    )
    parser.add_argument(
        "--timeout", type=float, default=180.0,
        help="Overall wait timeout in seconds (default: 180)",
    )
    parser.add_argument(
        "--gpu-python",
        default=os.environ.get("TRUSTROUTE_GPU_PYTHON", sys.executable),
        help="CUDA-enabled Python interpreter for the GPU Worker",
    )
    parser.add_argument(
        "--cpu-python", default=sys.executable,
        help="Python interpreter for the CPU Worker",
    )
    parser.add_argument(
        "--cloud-python", default=sys.executable,
        help="Python interpreter for the Cloud LLM Worker",
    )
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--skip-cloud", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    host = args.host
    port = args.port or free_loopback_port(host)
    controller_url = f"http://{host}:{port}"
    timeout = args.timeout

    cloud_enabled = (
        not args.skip_cloud
        and all(os.environ.get(name) for name in LLM_ENVIRONMENT)
    )

    node_specs = []

    if not args.skip_cpu:
        node_specs.append({
            "profile": "cpu",
            "python": args.cpu_python,
            "node_id": "demo-cpu-worker",
            "name": "Demo CPU Classification Worker",
            "node_type": "edge_worker",
            "endpoint": "http://127.0.0.1:9101",
        })

    if not args.skip_gpu:
        node_specs.append({
            "profile": "gpu",
            "python": args.gpu_python,
            "node_id": "demo-gpu-worker",
            "name": "Demo CUDA Embedding Worker",
            "node_type": "local_gpu",
            "endpoint": "http://127.0.0.1:9102",
        })

    if cloud_enabled:
        node_specs.append({
            "profile": "cloud-llm",
            "python": args.cloud_python,
            "node_id": "demo-cloud-llm-worker",
            "name": "Demo Cloud LLM Worker",
            "node_type": "cloud_llm",
            "endpoint": "http://127.0.0.1:9103",
        })
    elif not args.skip_cloud:
        print(
            "[DEMO] Cloud LLM Worker skipped: set "
            "TRUSTROUTE_LLM_BASE_URL/API_KEY/MODEL to include it."
        )

    if not node_specs:
        print("[DEMO] No Worker profiles selected; nothing to run.")
        return 2

    admin_id = "demo-admin"
    admin_token = secrets.token_hex(32)
    node_secrets = {
        spec["node_id"]: generate_node_secret()
        for spec in node_specs
    }

    processes = DemoProcesses()
    temporary = tempfile.TemporaryDirectory(prefix="trustroute-demo-")
    workdir = Path(temporary.name)
    logs = workdir / "logs"

    try:
        print("=" * 72)
        print("TrustRoute AI - Multi-Worker Integrated Demo")
        print("=" * 72)
        print("Controller:", controller_url)
        print("Profiles:", ", ".join(spec["profile"] for spec in node_specs))

        # Controller process.
        controller_env = os.environ.copy()
        controller_env["TRUSTROUTE_NODE_SECRETS"] = json.dumps(node_secrets)
        controller_env["TRUSTROUTE_ADMIN_ID"] = admin_id
        controller_env["TRUSTROUTE_ADMIN_TOKEN"] = admin_token
        for name in LLM_ENVIRONMENT:
            controller_env.pop(name, None)

        processes.start(
            "controller",
            [
                sys.executable, "-m", "uvicorn", "backend.main:app",
                "--host", host, "--port", str(port), "--log-level", "warning",
            ],
            env=controller_env,
            log_path=logs / "controller.log",
        )

        wait_for(
            "Controller /health",
            lambda: (
                http_json("GET", f"{controller_url}/health")[0] == 200
                or processes.ensure_running("controller")
            ),
            timeout=timeout,
        )
        print("[CONTROLLER] ready")

        # Worker processes.
        for spec in node_specs:
            env_file = write_worker_env(
                workdir,
                node_id=spec["node_id"],
                name=spec["name"],
                node_type=spec["node_type"],
                endpoint=spec["endpoint"],
                secret=node_secrets[spec["node_id"]],
                controller_url=controller_url,
            )
            worker_env = os.environ.copy()
            for name in ("WORKER_NODE_SECRET",):
                worker_env.pop(name, None)

            processes.start(
                spec["profile"],
                [
                    spec["python"], "-m", "scripts.run_worker",
                    "--profile", spec["profile"],
                    "--env-file", env_file,
                ],
                env=worker_env,
                log_path=logs / f"worker-{spec['profile']}.log",
            )
            print(
                f"[WORKER] {spec['profile']} starting "
                f"as {spec['node_id']}"
            )

        def nodes_by_id():
            status, nodes = http_json(
                "GET", f"{controller_url}/api/v1/nodes",
            )
            if status != 200 or nodes is None:
                return None
            result = {}
            for node in nodes:
                node_id = (node.get("identity") or {}).get("node_id")
                if node_id:
                    result[node_id] = node
            return result

        def registered():
            nodes = nodes_by_id()
            if not nodes:
                return False
            for spec in node_specs:
                if spec["node_id"] not in nodes:
                    return False
            for spec in node_specs:
                processes.ensure_running(spec["profile"])
            return True

        wait_for(
            "all Workers to register",
            registered,
            timeout=timeout,
        )

        # Trust approval through the existing administrative Trust API.
        for spec in node_specs:
            node_id = spec["node_id"]

            def approve(node_id=node_id):
                status, nodes = http_json(
                    "GET", f"{controller_url}/api/v1/nodes/{node_id}",
                )
                if status != 200:
                    return None
                node = nodes
                version = int((node.get("trust") or {}).get("version", 0))
                response = http_json(
                    "POST",
                    f"{controller_url}/api/trust/nodes/{node_id}/approve",
                    payload={
                        "expected_version": version,
                        "allowed_data_classes": ["public", "internal"],
                        "expires_at": (
                            datetime.now(timezone.utc)
                            + timedelta(hours=1)
                        ).isoformat(),
                        "reason": "multi-worker demo approval",
                    },
                    token=admin_token,
                )
                if response[0] != 200:
                    raise RuntimeError(
                        f"Trust approval failed for {node_id}: {response}"
                    )
                return True

            wait_for(f"trust approval for {node_id}", approve, timeout=timeout)
            print(f"[TRUST] approved {node_id}")

        def all_ready():
            nodes = nodes_by_id()
            if not nodes:
                return None
            for spec in node_specs:
                node = nodes.get(spec["node_id"])
                if node is None:
                    return None
                if trust_status(node) != "trusted":
                    return None
                if runtime_status(node) not in {"online", "busy"}:
                    return None
            return nodes

        nodes = wait_for(
            "all Workers ONLINE and trusted", all_ready, timeout=timeout,
        )

        for spec in node_specs:
            node = nodes[spec["node_id"]]
            print(
                f"[RUNTIME] {spec['node_id']}: "
                f"trust={trust_status(node)} "
                f"runtime={runtime_status(node)} "
                f"capabilities={sorted((node.get('identity') or {}).get('capabilities') or [])}"
            )

        # Task submission through the authenticated Task API.
        task_specs = []

        if not args.skip_cpu:
            task_specs.append((
                "classification", "demo-cpu-worker",
                "classification", CLASSIFICATION_PAYLOAD,
            ))
        if not args.skip_gpu:
            task_specs.append((
                "embedding", "demo-gpu-worker",
                "embedding", EMBEDDING_PAYLOAD,
            ))
        if cloud_enabled:
            task_specs.append((
                "llm", "demo-cloud-llm-worker",
                "llm_inference", LLM_PAYLOAD,
            ))

        submitted = []

        for label, expected_worker, task_type, payload in task_specs:
            status, body = http_json(
                "POST", f"{controller_url}/api/v1/tasks",
                payload={"task_type": task_type, "payload": payload},
                token=admin_token,
            )
            if status != 201:
                raise RuntimeError(f"Task submission failed: {status} {body}")
            submitted.append((
                label, expected_worker, body["task_id"],
            ))
            print(
                f"[TASK] submitted {label}: {body['task_id']} "
                f"(required={body['required_capabilities']})"
            )

        # Poll status, selection, execution, result, and receipt.
        for label, expected_worker, task_id in submitted:
            seen_status = None
            selected_worker = None
            deadline = time.monotonic() + timeout
            body = None

            while time.monotonic() < deadline:
                status, body = http_json(
                    "GET", f"{controller_url}/api/v1/tasks/{task_id}",
                    token=admin_token,
                )
                if status != 200:
                    raise RuntimeError(
                        f"Task status failed: {status} {body}"
                    )

                if body["status"] != seen_status:
                    seen_status = body["status"]
                    print(f"  [{label}] {seen_status}")

                if selected_worker is None:
                    attempt_status, attempt = http_json(
                        "GET",
                        f"{controller_url}/api/v1/tasks/{task_id}/attempt",
                        token=admin_token,
                    )
                    if attempt_status == 200 and attempt.get("attempt"):
                        selected_worker = (
                            attempt["attempt"].get("worker_id")
                        )
                        print(
                            f"  [{label}] selected worker: "
                            f"{selected_worker}"
                        )

                if body["status"] in TERMINAL_STATUSES:
                    break

                time.sleep(0.25)
            else:
                raise RuntimeError(f"Task {task_id} did not finish in time")

            print(
                f"  [{label}] expected worker: {expected_worker} "
                f"| selected: {selected_worker}"
            )

            result_status, result = http_json(
                "GET", f"{controller_url}/api/v1/tasks/{task_id}/result",
                token=admin_token,
            )
            if result_status != 200:
                raise RuntimeError(
                    f"Task result failed: {result_status} {result}"
                )

            if result.get("status") == "completed":
                output = (result.get("result") or {}).get("output") or {}
                if label == "classification":
                    print(
                        f"  [{label}] result: label={output.get('label')} "
                        f"scores={output.get('scores')}"
                    )
                elif label == "embedding":
                    print(
                        f"  [{label}] result: dimensions={output.get('dimensions')} "
                        f"vectors={len(output.get('embeddings') or [])} "
                        f"model={output.get('model')}"
                    )
                elif label == "llm":
                    text = output.get("text") or ""
                    print(
                        f"  [{label}] result: model={output.get('model')} "
                        f"finish={output.get('finish_reason')} "
                        f"usage={output.get('usage')} "
                        f"preview={text[:120]!r}"
                    )
            else:
                print(
                    f"  [{label}] terminal status={result.get('status')} "
                    f"error={result.get('error_code')}"
                )

            receipt = result.get("receipt") or {}
            print(
                f"  [{label}] receipt: status={receipt.get('status')} "
                f"worker={receipt.get('worker_id')} "
                f"attempt={receipt.get('attempt_id')} "
                f"task_version={receipt.get('task_version')}"
            )

        print("=" * 72)
        print("Demo complete: all scheduled tasks reached a terminal state.")
        print("=" * 72)
        return 0

    except KeyboardInterrupt:
        print("\n[DEMO] interrupted")
        return 130
    except Exception as error:
        print(f"\n[DEMO] FAILED: {error}")
        for name in ("controller", "cpu", "gpu", "cloud-llm"):
            log_path = logs / (
                "controller.log" if name == "controller"
                else f"worker-{name}.log"
            )
            if log_path.exists():
                snippet = tail(log_path, limit=15)
                if snippet:
                    print(f"--- {log_path.name} tail ---")
                    print(snippet)
        return 1
    finally:
        processes.stop_all()
        temporary.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
