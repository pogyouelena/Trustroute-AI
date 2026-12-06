
import argparse
import re
import time

from http.client import HTTPException
from pathlib import Path

import psutil

from backend.models.node import ComputeNode

from backend.models.runtime_state import ResourceSnapshot

from backend.monitoring.resource_monitor import ResourceMonitor

from backend.monitoring.heartbeat import create_heartbeat

from backend.monitoring.network_monitor import measure_round_trip

from backend.security.identity import registration_digest

from scripts.register_node import (
    register_node,
    RegistrationError
)

from worker.config import (
    BASE_DIR,
    load_worker_config
)

from worker.transport import HttpTransport


# ======================================
# Worker Exceptions
# ======================================

class WorkerError(RuntimeError):
    pass


class HTTPStatusError(WorkerError):

    def __init__(self, path, status):

        self.path = path
        self.status = status

        super().__init__(
            f"{path}: HTTP {status}"
        )


class IdentityMismatch(WorkerError):
    pass


# ======================================
# Independent Worker Agent
# ======================================

class WorkerAgent:

    def __init__(
        self,
        identity,
        secret,
        post,
        collect,
        interval=5.0,
        clock=time.monotonic,
        sleep=time.sleep
    ):

        self.identity = identity
        self._secret = secret

        self.post = post
        self.collect = collect

        self.interval = interval
        self.clock = clock
        self.sleep = sleep

        self.registered = False

    # ==================================
    # 1. Checked HTTP Request
    # ==================================

    def checked_post(self, path, payload):

        status, data = self.post(
            path,
            payload
        )

        if status not in {200, 201}:

            raise HTTPStatusError(
                path,
                status
            )

        if not isinstance(data, dict):
            raise WorkerError(
                "Invalid Controller response"
            )

        return status, data

    # ==================================
    # 2. Verify Returned Node Identity
    # ==================================

    def check_identity(self, data):

        node = ComputeNode.model_validate(data)

        if (
            registration_digest(node.identity)
            != registration_digest(self.identity)
        ):

            raise IdentityMismatch(
                "Registered node configuration differs"
            )

        return node

    # ==================================
    # 3. Automatic Registration
    # ==================================

    def ensure_registered(self):

        if self.registered:
            return

        try:

            result = register_node(
                self.identity,
                self._secret,
                post=self.checked_post
            )

            self.check_identity(result)

            print("[REGISTER] Node registered")

        except HTTPStatusError as exc:

            if (
                exc.status == 409
                and exc.path == "/api/v1/nodes"
            ):

                print(
                    "[REGISTER] Existing node found; "
                    "checking through heartbeat"
                )

            else:

                raise

        self.registered = True

    # ==================================
    # 4. Authenticated Heartbeat
    # ==================================

    def send_heartbeat(self):

        raw_metrics = self.collect()

        metrics = ResourceSnapshot.model_validate(
            raw_metrics
        )

        # Measure real challenge request RTT

        response, latency_ms = measure_round_trip(
            lambda: self.checked_post(
                "/api/v1/runtime/challenge",
                {
                    "node_id": self.identity.node_id
                }
            ),
            clock=self.clock
        )

        status, challenge = response

        nonce = challenge.get("nonce")

        if (
            status != 200
            or challenge.get("node_id")
            != self.identity.node_id
            or challenge.get("purpose")
            != "heartbeat"
            or not isinstance(nonce, str)
            or not re.fullmatch(r"[0-9a-f]{64}", nonce)
        ):

            raise WorkerError(
                "Invalid heartbeat challenge"
            )

        metrics.latency_ms = latency_ms

        heartbeat = create_heartbeat(
            node_id=self.identity.node_id,
            nonce=nonce,
            secret=self._secret,
            metrics=metrics
        )

        status, data = self.checked_post(
            "/api/v1/runtime/heartbeat",
            heartbeat.model_dump(mode="json")
        )

        if status != 200:
            raise WorkerError(
                "Unexpected heartbeat response"
            )

        return self.check_identity(data)

    # ==================================
    # 5. One Complete Worker Cycle
    # ==================================

    def step(self):

        try:

            self.ensure_registered()

            return self.send_heartbeat()

        except Exception:

            # The next cycle attempts registration again.
            # This also supports Controller restart recovery.

            self.registered = False

            raise

    # ==================================
    # 6. Continuous Worker Loop
    # ==================================

    def run_forever(self):

        failures = 0

        while True:

            started = self.clock()

            try:

                node = self.step()

            except IdentityMismatch:

                # Stop instead of silently accepting
                # a different registered identity.

                raise

            except (
                WorkerError,
                RegistrationError,
                HTTPException,
                OSError,
                ValueError,
                psutil.Error
            ) as exc:

                failures += 1

                delay = min(
                    10,
                    2 ** min(failures - 1, 4)
                )

                detail = (
                    str(exc)
                    if isinstance(exc, HTTPStatusError)
                    else type(exc).__name__
                )

                print(
                    f"[RECONNECT] {detail}; "
                    f"retry in {delay}s"
                )

                self.sleep(delay)

                continue

            failures = 0

            runtime = node.runtime

            print(
                f"[HEARTBEAT] "
                f"Node={node.identity.node_id} | "
                f"Trust={node.trust.status.value.upper()} | "
                f"Runtime={runtime.status.value.upper()} | "
                f"GPU={runtime.gpu_usage}% | "
                f"CPU={runtime.cpu_usage}% | "
                f"RTT={runtime.latency_ms}ms",
                flush=True
            )

            elapsed = self.clock() - started

            self.sleep(
                max(0.1, self.interval - elapsed)
            )


# ======================================
# Program Entry
# ======================================

def main():

    parser = argparse.ArgumentParser(
        description="TrustRoute AI Worker Agent"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=BASE_DIR / ".env.worker"
    )

    args = parser.parse_args()

    try:

        config = load_worker_config(
            args.config
        )

        transport = HttpTransport(
            config.controller_url,
            timeout=config.http_timeout
        )

    except (ValueError, OSError):

        print(
            "[ERROR] Invalid worker configuration. "
            "Check .env.worker."
        )

        return 1

    monitor = ResourceMonitor(
        gpu_index=config.gpu_index
    )

    agent = WorkerAgent(
        identity=config.identity,
        secret=config.secret,
        post=transport.post,
        collect=monitor.get_all_metrics,
        interval=config.heartbeat_interval
    )

    print("=" * 60)
    print("TrustRoute AI - Independent Worker Agent")
    print("=" * 60)

    print("Node ID:", config.identity.node_id)
    print("Controller:", config.controller_url)
    print("Interval:", config.heartbeat_interval)
    print("GPU Index:", config.gpu_index)

    try:

        agent.run_forever()

    except KeyboardInterrupt:

        print("\n[STOP] Worker stopped.")

        return 0

    except IdentityMismatch:

        print(
            "[ERROR] Registered identity differs "
            "from local worker configuration."
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
