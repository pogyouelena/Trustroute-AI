"""Administrator-confirmed Worker recovery drain admission."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.api.audit_dependencies import (
    require_admin_audited,
    write_admin_management_event,
)
from backend.audit.audit_models import (
    AuditAction,
    AuditErrorCode,
    AuditOutcome,
)
from backend.security.admin_auth import require_admin
from backend.services.recovery_admission import (
    RecoveryAdmissionActiveExecution,
    RecoveryAdmissionEpochMismatch,
    RecoveryAdmissionInactive,
    RecoveryAdmissionNotIsolated,
    RecoveryAdmissionState,
)


router = APIRouter(prefix="/api/v1/recovery", tags=["Recovery"])


class WorkerDrainConfirmationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    controller_epoch: UUID
    confirmed: Literal[True] | None = None
    confirm_drained: Literal[True] | None = None
    drain_confirmed: Literal[True] | None = None
    reason: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def require_explicit_confirmation(self):
        if (
            self.confirmed is not True
            and self.confirm_drained is not True
            and self.drain_confirmed is not True
        ):
            raise ValueError(
                "Explicit Worker drain confirmation is required"
            )
        return self


class WorkerDrainConfirmationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_id: str
    controller_epoch: UUID
    admission_state: str
    drain_confirmed: bool
    heartbeat_required: bool
    confirmed_at: datetime | None
    message: str


class WorkerRecoveryAdmissionStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_id: str
    admission_state: str
    requires_drain_confirmation: bool
    heartbeat_observed: bool
    drain_confirmed: bool
    confirmed_at: datetime | None
    last_heartbeat_at: datetime | None


class RecoveryStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active: bool
    controller_epoch: UUID | None
    execution_state: str
    queue_waiting_reason: str | None
    recovered_queued_task_count: int
    recovery_admission: dict[str, object]
    workers: list[WorkerRecoveryAdmissionStatus]


@router.get(
    "/status",
    response_model=RecoveryStatusResponse,
    responses={
        401: {"description": "Admin authentication required"},
        503: {"description": "Recovery services are unavailable"},
    },
)
def get_recovery_status(
    request: Request,
    _admin_id: str = Depends(require_admin),
) -> RecoveryStatusResponse:
    registry = getattr(request.app.state, "node_registry", None)
    admission = getattr(request.app.state, "recovery_admission", None)
    dispatcher = getattr(request.app.state, "execution_dispatcher", None)
    if registry is None or dispatcher is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recovery services are unavailable",
        )
    snapshot = getattr(request.app.state, "recovery_snapshot", None)
    if admission is None or not admission.active:
        return RecoveryStatusResponse(
            active=False,
            controller_epoch=None,
            execution_state=dispatcher.execution_health_status()["state"],
            queue_waiting_reason=dispatcher.queue_wait_status()["reason_code"],
            recovered_queued_task_count=(
                len(snapshot.queue_entries) if snapshot is not None else 0
            ),
            recovery_admission={
                "active": False,
                "controller_epoch": None,
                "total_workers": 0,
                "awaiting_heartbeat": 0,
                "awaiting_drain_confirmation": 0,
                "eligible": 0,
                "isolated": 0,
            },
            workers=[],
        )

    nodes = registry.list_nodes(refresh_runtime=False)
    workers = []
    for node in nodes:
        decision = admission.decision(node.identity.node_id)
        workers.append(WorkerRecoveryAdmissionStatus(
            worker_id=decision.worker_id,
            admission_state=decision.state.value,
            requires_drain_confirmation=decision.requires_drain_confirmation,
            heartbeat_observed=decision.heartbeat_observed,
            drain_confirmed=decision.drain_confirmed,
            confirmed_at=decision.confirmed_at,
            last_heartbeat_at=decision.last_heartbeat_at,
        ))
    workers.sort(key=lambda item: item.worker_id)
    return RecoveryStatusResponse(
        active=admission.active,
        controller_epoch=admission.controller_epoch,
        execution_state=dispatcher.execution_health_status()["state"],
        queue_waiting_reason=dispatcher.queue_wait_status()["reason_code"],
        recovered_queued_task_count=(
            len(snapshot.queue_entries) if snapshot is not None else 0
        ),
        recovery_admission=admission.status_summary(
            node.identity.node_id for node in nodes
        ),
        workers=workers,
    )


@router.post(
    "/workers/{worker_id}/confirm-drained",
    response_model=WorkerDrainConfirmationResponse,
    responses={
        401: {"description": "Admin authentication required"},
        404: {"description": "Worker not found"},
        409: {"description": "Recovery admission conflict"},
        422: {"description": "Invalid confirmation request"},
        503: {"description": "Recovery services are unavailable"},
    },
)
def confirm_worker_drained(
    request: Request,
    payload: WorkerDrainConfirmationRequest,
    worker_id: str = Path(
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    ),
    _admin_id: str = Depends(require_admin_audited),
) -> WorkerDrainConfirmationResponse | JSONResponse:
    def record_failure(error_code: AuditErrorCode) -> None:
        write_admin_management_event(
            request,
            action=AuditAction.RECOVERY_DRAIN_CONFIRM,
            outcome=AuditOutcome.FAILURE,
            node_id=worker_id,
            error_code=error_code,
        )

    registry = getattr(request.app.state, "node_registry", None)
    admission = getattr(request.app.state, "recovery_admission", None)
    attempts = getattr(request.app.state, "attempt_registry", None)
    if registry is None or admission is None or attempts is None:
        record_failure(AuditErrorCode.INTERNAL_ERROR)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recovery admission services are unavailable",
        )
    if not admission.active:
        record_failure(AuditErrorCode.RECOVERY_ADMISSION_INACTIVE)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Recovery admission is not active",
        )
    if registry.get(worker_id, refresh_runtime=False) is None:
        record_failure(AuditErrorCode.NODE_NOT_FOUND)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )

    try:
        decision = admission.confirm_drained(
            worker_id,
            controller_epoch=payload.controller_epoch,
            has_active_execution=lambda: (
                attempts.has_active_attempt_for_worker(worker_id)
            ),
        )
    except RecoveryAdmissionEpochMismatch:
        record_failure(AuditErrorCode.RECOVERY_EPOCH_MISMATCH)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Recovery confirmation Controller epoch is stale",
        ) from None
    except RecoveryAdmissionActiveExecution:
        record_failure(AuditErrorCode.RECOVERY_ACTIVE_EXECUTION)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Worker has conflicting active execution",
        ) from None
    except RecoveryAdmissionNotIsolated:
        record_failure(AuditErrorCode.RECOVERY_NOT_ISOLATED)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Worker is not subject to recovery isolation",
        ) from None
    except RecoveryAdmissionInactive:
        record_failure(AuditErrorCode.RECOVERY_ADMISSION_INACTIVE)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Recovery admission is not active",
        ) from None
    except Exception:
        record_failure(AuditErrorCode.INTERNAL_ERROR)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Recovery confirmation failed",
        ) from None

    refresh = getattr(request.app.state, "refresh_recovery_status", None)
    if callable(refresh):
        refresh()

    audited = write_admin_management_event(
        request,
        action=AuditAction.RECOVERY_DRAIN_CONFIRM,
        outcome=AuditOutcome.SUCCESS,
        node_id=worker_id,
    )
    if not audited:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": {
                    "code": "audit_write_failed_after_commit",
                    "message": (
                        "Worker drain confirmation was recorded, but the "
                        "audit outcome could not be confirmed"
                    ),
                    "worker_id": decision.worker_id,
                    "controller_epoch": str(admission.controller_epoch),
                    "admission_state": decision.state.value,
                    "request_id": str(
                        getattr(request.state, "audit_request_id", "")
                    ),
                },
            },
        )

    if decision.state is RecoveryAdmissionState.ELIGIBLE:
        message = (
            "Recovery admission is satisfied; existing Trust, Runtime, "
            "policy and resource checks still apply."
        )
    else:
        message = (
            "Administrator drain attestation recorded for this lifecycle; "
            "a fresh authenticated heartbeat is required before admission."
        )

    return WorkerDrainConfirmationResponse(
        worker_id=decision.worker_id,
        controller_epoch=admission.controller_epoch,
        admission_state=decision.state.value,
        drain_confirmed=decision.drain_confirmed,
        heartbeat_required=(
            decision.state is RecoveryAdmissionState.WAITING_FOR_HEARTBEAT
        ),
        confirmed_at=decision.confirmed_at,
        message=message,
    )
