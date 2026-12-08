
import argparse
import re
import time

from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock, Thread

import psutil
from pydantic import ValidationError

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

from worker.errors import (
    HTTPStatusError,
    IdentityMismatch,
    WorkerError,
    WorkerProtocolError
)

from worker.execution_client import WorkerExecutionClient
from worker.execution_loop import WorkerExecutionConfig, WorkerExecutionLoop
from worker.handler_registry import HandlerRegistry
from worker.transport import HttpTransport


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
        sleep=time.sleep,
        *,
        executor=None,
        handler_registry=None,
        execution_transport=None,
        execution_config=None
    ):

        self.identity = identity
        self._secret = secret

        self.post = post
        self.collect = collect

        self.interval = interval
        self.clock = clock
        self.sleep = sleep

        self.registered = False

        self.execution_loop = None
        self._handler_registry = None
        self._heartbeat_stop = Event()
        self._heartbeat_ready = Event()
        self._execution_stop = Event()
        self._heartbeat_error = None
        self._run_lock = Lock()

        if handler_registry is not None:

            if not isinstance(handler_registry, HandlerRegistry):
                raise ValueError("Invalid Handler registry")

            if executor is not None:
                raise ValueError(
                    "A Handler registry cannot be combined "
                    "with a legacy executor"
                )

            if execution_transport is None:
                raise ValueError(
                    "Worker execution requires an execution transport"
                )

            # Registration capabilities and the execution mapping are derived
            # from the same read-only ready snapshot. Static NodeType defaults
            # are replaced here, never merged into execution-mode identity.
            self.identity = identity.model_copy(update={
                "capabilities": list(handler_registry.capabilities),
            })
            self._handler_registry = handler_registry
            executor = handler_registry.executor

        elif executor is None:

            if execution_transport is not None or execution_config is not None:
                raise ValueError("Worker execution requires an explicit executor")

        if executor is not None:

            client = WorkerExecutionClient(
                self.identity.node_id, secret, execution_transport,
                sleep=self._execution_stop.wait,
            )
            self.execution_loop = WorkerExecutionLoop(
                client, executor,
                config=execution_config if execution_config is not None else WorkerExecutionConfig(),
                clock=clock,
                ready=self._execution_ready,
                stop_signal=self._execution_stop,
            )

    # ==================================
    # 1. Checked HTTP Request
    # ==================================

    def checked_post(self, path, payload):

        try:
            status, data = self.post(path, payload)
        except ValueError:
            if self.execution_loop is not None:
                raise WorkerProtocolError("Invalid Controller response") from None
            raise

        if status not in {200, 201}:

            raise HTTPStatusError(
                path,
                status
            )

        if not isinstance(data, dict):
            raise self._invalid_response("Invalid Controller response")

        return status, data

    # ==================================
    # 2. Verify Returned Node Identity
    # ==================================

    def check_identity(self, data):

        try:
            node = ComputeNode.model_validate(data)
        except ValidationError:
            if self.execution_loop is not None:
                raise WorkerProtocolError("Invalid Controller node response") from None
            raise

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

            raise self._invalid_response(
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
            raise self._invalid_response(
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
        """Run registration and heartbeat, and execution when explicitly enabled."""
        if not self._run_lock.acquire(blocking=False):
            raise WorkerError("Worker agent already running")
        try:
            if self.execution_loop is None:
                self._run_heartbeat()
            else:
                self._run_with_execution()
        finally:
            self._run_lock.release()

    def _run_with_execution(self):
        loop = self.execution_loop
        finished = Event()
        execution_errors = []

        def drive_execution():
            try:
                loop.run()
            except BaseException as exc:
                # Transfer shutdown signals and execution failures to the caller.
                execution_errors.append(exc)
            finally:
                finished.set()

        heartbeat = Thread(target=self._run_managed_heartbeat, name="worker-heartbeat")
        execution = Thread(target=drive_execution, name="worker-execution")
        interrupted = False
        try:
            if not self._execution_stop.is_set():
                heartbeat.start()
            execution.start()
            while not finished.is_set():
                try:
                    finished.wait()
                except KeyboardInterrupt:
                    interrupted = True
                    self.request_stop()
        finally:
            self.request_stop()
            # Keep heartbeats active while an authorized task and its result drain.
            if execution.ident is not None:
                execution.join()
            self._heartbeat_stop.set()
            if heartbeat.ident is not None:
                heartbeat.join()

        if interrupted:
            raise KeyboardInterrupt
        if self._heartbeat_error is not None:
            raise self._heartbeat_error
        if execution_errors:
            raise execution_errors[0]

    def _execution_ready(self):
        """Return whether new Poll and Start operations are permitted.

        The heartbeat must be current and every handler declared at
        registration must still be healthy. Pending results and already
        authorized computations are not gated here, so they can drain through
        the existing lifecycle. The Controller is not notified by this gate.
        """

        if (
            self._handler_registry is not None
            and not self._handler_registry.ready()
        ):
            return False

        return self._heartbeat_ready.is_set()

    def request_stop(self):
        """Stop new execution, allowing authorized work to finish before heartbeat stops."""
        if self.execution_loop is None:
            self._heartbeat_stop.set()
        else:
            self.execution_loop.request_stop()

    def _invalid_response(self, message):
        error = WorkerError if self.execution_loop is None else WorkerProtocolError
        return error(message)

    def _run_managed_heartbeat(self):
        try:
            self._run_heartbeat()
        except (IdentityMismatch, HTTPStatusError, WorkerProtocolError) as exc:
            self._heartbeat_error = exc
        except RegistrationError:
            self._heartbeat_error = WorkerProtocolError("Invalid Controller registration response")
        except Exception:
            self._heartbeat_error = WorkerError("Worker heartbeat stopped unexpectedly")
        finally:
            self._heartbeat_ready.clear()
            self.execution_loop.request_stop(authorization_lost=not self._heartbeat_stop.is_set())

    def _heartbeat_pause(self, delay):
        if self.execution_loop is not None or self.sleep is time.sleep:
            self._heartbeat_stop.wait(delay)
        else:
            self.sleep(delay)

    def _run_heartbeat(self):

        failures = 0
        heartbeat_auth_failed = False

        while not self._heartbeat_stop.is_set():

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

                self._heartbeat_ready.clear()
                if self.execution_loop is not None and isinstance(exc, (RegistrationError, WorkerProtocolError)):
                    raise
                if (
                    self.execution_loop is not None
                    and isinstance(exc, HTTPStatusError)
                    and exc.status in {401, 403}
                ):
                    if (
                        exc.path not in {"/api/v1/runtime/challenge", "/api/v1/runtime/heartbeat"}
                        or heartbeat_auth_failed
                    ):
                        raise
                    # A Controller restart invalidates registration and outstanding nonces.
                    # Allow one re-registration before treating authentication failure as fatal.
                    heartbeat_auth_failed = True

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

                self._heartbeat_pause(delay)

                continue

            failures = 0
            heartbeat_auth_failed = False
            self._heartbeat_ready.set()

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

            self._heartbeat_pause(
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
