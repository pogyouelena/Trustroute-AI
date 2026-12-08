"""Subprocess Controller runner for Stage 4.6.5.6 crash-recovery tests.

This module is test infrastructure, not production code. It runs the real
FastAPI application lifespan under Uvicorn and installs one narrowly scoped
fault wrapper selected by a test configuration file. No production endpoint,
environment switch, or debug behavior is added.

The child reports readiness through a temporary JSON file only after the
production lifespan has completed startup and the ASGI server is accepting
connections. Abrupt failure uses ``os._exit`` from the selected persistence or
publication boundary, so no finally block, repository close, ownership release,
or graceful FastAPI shutdown runs.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import uvicorn


EXIT_RECOVERY_CHECKPOINT = 90
EXIT_AFTER_RECOVERY_COMMIT = 91
EXIT_CLAIM_FILTERING = 92
EXIT_SCHEDULE_COMMIT = 93
EXIT_START_COMMIT = 94
EXIT_RESULT_BEFORE_COMMIT = 95
EXIT_RESULT_AFTER_COMMIT = 96


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, path)


def _barrier_exit(config: dict, exit_code: int) -> None:
    """Let the parent observe a committed boundary before abrupt exit."""
    marker = config.get("crash_marker_file")
    release = config.get("crash_release_file")
    if marker and release:
        marker_path = Path(marker)
        release_path = Path(release)
        _write_json_atomic(marker_path, {"pid": os.getpid()})
        deadline = time.monotonic() + float(
            config.get("crash_barrier_timeout", 20.0)
        )
        while not release_path.exists():
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
    os._exit(exit_code)


def _install_faults(config: dict) -> None:
    mode = config["mode"]
    if mode == "normal":
        return

    from backend.database.db import Database
    from backend.database.repository import SQLiteRepository
    from backend.services.recovery_admission import RecoveryAdmission
    from backend.tasks.service import TaskService

    if mode == "recovery_checkpoint":
        target = config["stage"]
        original_checkpoint = SQLiteRepository._recovery_checkpoint

        def checkpoint(self, stage: str) -> None:
            if stage == target:
                os._exit(EXIT_RECOVERY_CHECKPOINT)
            original_checkpoint(self, stage)

        SQLiteRepository._recovery_checkpoint = checkpoint
        return

    if mode == "after_recovery_commit":
        original_recover = SQLiteRepository.recover_controller_state

        def recover(self):
            snapshot = original_recover(self)
            os._exit(EXIT_AFTER_RECOVERY_COMMIT)

        SQLiteRepository.recover_controller_state = recover
        return

    if mode == "claim_filtering":
        original_claim = TaskService.claim_next_task

        def claim_next_task(self):
            claimed = original_claim(self)
            if claimed is not None:
                _barrier_exit(config, EXIT_CLAIM_FILTERING)
            return claimed

        TaskService.claim_next_task = claim_next_task
        return

    if mode == "schedule_commit":
        original_save_attempt_with_task = (
            SQLiteRepository.save_attempt_with_task
        )

        def save_attempt_with_task(self, *args, **kwargs):
            result = original_save_attempt_with_task(self, *args, **kwargs)
            _barrier_exit(config, EXIT_SCHEDULE_COMMIT)

        SQLiteRepository.save_attempt_with_task = save_attempt_with_task
        return

    if mode == "start_commit":
        original_start_attempt_with_task = (
            SQLiteRepository.start_attempt_with_task
        )

        def start_attempt_with_task(self, *args, **kwargs):
            result = original_start_attempt_with_task(self, *args, **kwargs)
            os._exit(EXIT_START_COMMIT)

        SQLiteRepository.start_attempt_with_task = start_attempt_with_task
        return

    if mode in {"result_before_commit", "result_after_commit"}:
        import threading

        original_finalize_result_with_task = (
            SQLiteRepository.finalize_result_with_task
        )
        armed = threading.local()
        original_transaction = Database.transaction

        if mode == "result_before_commit":
            # A synchronous context manager that preserves the production
            # transaction generator exactly, but exits after the transaction
            # body and before COMMIT when this thread is accepting a result.
            @contextmanager
            def transaction(self):
                if not getattr(armed, "value", False):
                    with original_transaction(self) as database:
                        yield database
                    return
                manager = original_transaction(self)
                database = manager.__enter__()
                try:
                    yield database
                except BaseException:
                    try:
                        manager.__exit__(*sys.exc_info())
                    except BaseException:
                        pass
                    raise
                else:
                    # Provisional writes are present but COMMIT has not run.
                    # Process termination lets SQLite roll the transaction back.
                    os._exit(EXIT_RESULT_BEFORE_COMMIT)

            Database.transaction = transaction

        def finalize_result_with_task(self, *args, **kwargs):
            if mode == "result_before_commit":
                armed.value = True
                try:
                    return original_finalize_result_with_task(
                        self, *args, **kwargs,
                    )
                except BaseException as error:
                    _write_error(
                        config,
                        "result crash wrapper: "
                        f"{type(error).__name__}: {error}",
                    )
                    raise
                finally:
                    armed.value = False
            result = original_finalize_result_with_task(self, *args, **kwargs)
            # The production transaction committed; no in-memory publication
            # or HTTP response has happened yet.
            os._exit(EXIT_RESULT_AFTER_COMMIT)

        SQLiteRepository.finalize_result_with_task = finalize_result_with_task
        return

    if mode == "heartbeat_delay":
        target_worker = config["delay_worker"]
        arm_file = Path(config["heartbeat_arm_file"])
        marker_file = Path(config["heartbeat_marker_file"])
        release_file = Path(config["heartbeat_release_file"])
        timeout = float(config.get("heartbeat_delay_timeout", 20.0))
        original_complete = RecoveryAdmission.complete_heartbeat

        def complete_heartbeat(self, worker_id, generation, *, observed_at=None):
            if worker_id == target_worker and arm_file.exists() and not marker_file.exists():
                _write_json_atomic(marker_file, {"pid": os.getpid()})
                deadline = time.monotonic() + timeout
                while not release_file.exists():
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
            return original_complete(
                self, worker_id, generation, observed_at=observed_at,
            )

        RecoveryAdmission.complete_heartbeat = complete_heartbeat
        return

    raise RuntimeError("Unsupported crash-recovery child mode")


def _write_error(config: dict, message: str) -> None:
    path = Path(config["error_file"])
    try:
        _write_json_atomic(path, {"error": message[:2000]})
    except OSError:
        pass


async def _write_diagnostics(config: dict, app) -> None:
    """Publish test-only in-memory counts for cross-process assertions."""
    path = Path(config.get("diagnostics_file", ""))
    if not path.name:
        return
    while True:
        try:
            registry = app.state.attempt_registry
            reservations = app.state.resource_reservations.snapshot()
            payload = {
                "controller_epoch": str(registry.controller_epoch),
                "active_attempt_count": registry.active_attempt_count(),
                "queue_size": app.state.task_service.queue.qsize(),
                "reservations": [
                    {
                        "attempt_id": str(reservation.attempt_id),
                        "task_id": reservation.task_id,
                        "worker_id": reservation.worker_id,
                        "gpu_memory_gb": reservation.gpu_memory_gb,
                    }
                    for reservation in reservations
                ],
                "active_attempts": [
                    {
                        "task_id": attempt.task_id,
                        "worker_id": attempt.worker_id,
                        "status": attempt.status.value,
                        "controller_epoch": str(attempt.controller_epoch),
                    }
                    for attempt in (
                        registry._attempts.get(attempt_id)
                        for attempt_id in registry._active_attempt_ids
                    )
                    if attempt is not None
                ],
                "execution_state": app.state.execution_dispatcher.execution_health_status()["state"],
            }
            _write_json_atomic(path, payload)
        except Exception:
            # Diagnostics must never affect the Controller lifecycle.
            pass
        await asyncio.sleep(0.02)


async def _serve(config: dict) -> None:
    from backend.audit.audit_logger import JSONLAuditLogger
    from backend.main import create_app

    app = create_app(
        node_secrets=dict(config["node_secrets"]),
        audit_logger=JSONLAuditLogger(
            Path(config["audit_file"]),
            fsync=False,
            env_file=Path(config["audit_env_file"]),
        ),
        execution_tick_interval=float(config["tick_interval"]),
        execution_max_tasks_per_tick=int(config.get("max_tasks_per_tick", 16)),
        database_url=config["database_url"],
    )
    server = uvicorn.Server(uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        lifespan="on",
        access_log=False,
    ))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        if serving.done():
            await serving
            raise RuntimeError("Controller startup did not complete")
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    _write_json_atomic(Path(config["ready_file"]), {
        "pid": os.getpid(),
        "port": port,
        "controller_epoch": str(app.state.attempt_registry.controller_epoch),
    })
    diagnostics = asyncio.create_task(_write_diagnostics(config, app))
    try:
        await serving
    finally:
        diagnostics.cancel()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit("usage: crash_recovery_child.py CONFIG.json")
    config = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    os.environ["DATABASE_URL"] = config["database_url"]
    os.environ["TRUSTROUTE_TASK_ENCRYPTION_KEY"] = config["task_key"]
    os.environ["TRUSTROUTE_ADMIN_ID"] = config["admin_id"]
    os.environ["TRUSTROUTE_ADMIN_TOKEN"] = config["admin_token"]
    try:
        _install_faults(config)
        asyncio.run(_serve(config))
    except BaseException as error:
        _write_error(config, f"{type(error).__name__}: {error}")
        os._exit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
