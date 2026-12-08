"""Audited administrator authentication and management-event helpers."""

from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials

from backend.audit.audit_models import (
    AuditAction,
    AuditActorType,
    AuditErrorCode,
    AuditOutcome,
    AuditReason,
)
from backend.audit.audit_service import write_audit_event
from backend.security.admin_auth import admin_bearer, require_admin


_AUDIT_UNAVAILABLE_DETAIL = {
    "code": "audit_unavailable",
    "message": "Security audit is unavailable",
}


def _audit_request_id(request: Request) -> UUID:
    current = getattr(request.state, "audit_request_id", None)
    if isinstance(current, UUID):
        return current
    request_id = uuid4()
    request.state.audit_request_id = request_id
    return request_id


def require_admin_audited(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(admin_bearer),
    ],
) -> str:
    """Authenticate an administrator and audit both outcomes.

    Authentication failure is always returned as 401. A successfully verified
    administrator is fail-closed if the authentication-success audit event
    cannot be written, so an un-auditable management request cannot proceed.
    """
    request_id = _audit_request_id(request)
    writer = getattr(request.app.state, "audit_logger", None)
    try:
        actor_id = require_admin(request, credentials)
    except HTTPException as error:
        if error.status_code == status.HTTP_401_UNAUTHORIZED:
            write_audit_event(
                writer,
                actor_type=AuditActorType.ANONYMOUS,
                request_id=request_id,
                action=AuditAction.ADMIN_FAILURE,
                outcome=AuditOutcome.FAILURE,
                error_code=AuditErrorCode.INVALID_ADMIN_CREDENTIALS,
            )
        raise

    if not write_audit_event(
        writer,
        actor_type=AuditActorType.ADMIN,
        actor_id=actor_id,
        request_id=request_id,
        action=AuditAction.ADMIN_SUCCESS,
        outcome=AuditOutcome.SUCCESS,
    ):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=dict(_AUDIT_UNAVAILABLE_DETAIL),
        )
    request.state.audit_actor_id = actor_id
    return actor_id


def write_admin_management_event(
    request: Request,
    *,
    action: AuditAction,
    outcome: AuditOutcome,
    node_id: str | None = None,
    error_code: AuditErrorCode | None = None,
    attempted_action: AuditAction | None = None,
) -> bool:
    """Record one authenticated administrator's management operation outcome.

    The event carries the canonical administrator identity, request ID, target
    node when the operation has one, stable outcome/error code and a known reason
    code. Task cancellation has no schema-level task ID column in v1; the event
    deliberately leaves node/trust-version fields unset rather than misusing them.
    """
    actor_id = getattr(request.state, "audit_actor_id", None)
    if not isinstance(actor_id, str) or not actor_id:
        return False
    writer = getattr(request.app.state, "audit_logger", None)
    return write_audit_event(
        writer,
        actor_type=AuditActorType.ADMIN,
        actor_id=actor_id,
        request_id=_audit_request_id(request),
        action=action,
        attempted_action=attempted_action,
        node_id=node_id,
        reason=AuditReason.ADMINISTRATIVE_DECISION,
        outcome=outcome,
        error_code=error_code,
    )
