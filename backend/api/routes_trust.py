import logging
import re
from dataclasses import dataclass, field
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError

from backend.audit.audit_logger import AuditLogger, AuditWriteError
from backend.audit.audit_models import (
    AuditAction,
    AuditActorType,
    AuditErrorCode,
    AuditEvent,
    AuditOutcome,
    AuditReason,
)
from backend.models.node import ComputeNode
from backend.models.trust_api import (
    TrustApproveRequest,
    TrustListResponse,
    TrustRejectRequest,
    TrustResponse,
    TrustReviewRequest,
    TrustRevokeRequest,
)
from backend.models.trust_state import NodeTrust
from backend.nodes.registry import (
    NodeNotFound,
    NodeRegistry,
    TrustUpdateObservation,
    VersionConflict,
)
from backend.security.admin_auth import admin_bearer, require_admin
from backend.security.trust_manager import InvalidTrustConfiguration, InvalidTrustTransition


_log = logging.getLogger(__name__)
_NODE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$"
_NodeID = Annotated[str, Path(pattern=_NODE_ID_PATTERN)]
_PUBLIC_ERRORS = {
    NodeNotFound: (404, AuditErrorCode.NODE_NOT_FOUND, "Node not found"),
    VersionConflict: (409, AuditErrorCode.VERSION_CONFLICT, "Trust version conflict"),
    InvalidTrustTransition: (
        409, AuditErrorCode.INVALID_TRUST_TRANSITION, "Trust transition is not allowed",
    ),
    InvalidTrustConfiguration: (
        422, AuditErrorCode.INVALID_TRUST_CONFIGURATION, "Invalid trust configuration",
    ),
    RequestValidationError: (
        422, AuditErrorCode.INVALID_TRUST_CONFIGURATION, "Invalid trust request",
    ),
}
_FAILED_ACTIONS = {
    AuditErrorCode.VERSION_CONFLICT: AuditAction.TRUST_VERSION_CONFLICT,
    AuditErrorCode.INVALID_TRUST_TRANSITION: AuditAction.TRUST_TRANSITION_FAILURE,
}


def _public_failure(error: Exception) -> tuple[int, AuditErrorCode, str]:
    for error_type, public_error in _PUBLIC_ERRORS.items():
        if isinstance(error, error_type):
            return public_error
    if isinstance(error, HTTPException) and error.status_code == 400:
        return _PUBLIC_ERRORS[RequestValidationError]
    _log.error("Unexpected trust API failure")
    return 500, AuditErrorCode.INTERNAL_ERROR, "Internal trust API error"


def _error_response(status: int, code: str, message: str, **details: object) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"detail": {"code": code, "message": message, **details}},
    )


def _write_audit(writer: AuditLogger | None, **fields: object) -> bool:
    if writer is None:
        _log.error("Trust audit writer is unavailable")
        return False
    try:
        writer.write(AuditEvent(**fields))
    except (AuditWriteError, ValidationError):
        _log.error("Trust audit event could not be recorded")
        return False
    except Exception:
        _log.error("Unexpected trust audit writer failure")
        return False
    return True


@dataclass
class _TrustRequest:
    writer: AuditLogger | None
    actor_id: str
    request_id: UUID
    action: AuditAction
    node_id: str | None
    observed: TrustUpdateObservation = field(default_factory=TrustUpdateObservation)
    result: NodeTrust | None = None
    state_committed: bool = False
    reason: AuditReason | None = None

    def record(self, error_code: AuditErrorCode | None = None) -> bool:
        action = _FAILED_ACTIONS.get(error_code, self.action)
        return _write_audit(
            self.writer,
            actor_type=AuditActorType.ADMIN,
            actor_id=self.actor_id,
            request_id=self.request_id,
            action=action,
            attempted_action=self.action if action != self.action else None,
            node_id=self.node_id,
            previous_status=self.observed.previous_status,
            previous_version=self.observed.previous_version,
            new_status=self.result.status if self.result else self.observed.previous_status,
            new_version=self.result.version if self.result else self.observed.previous_version,
            reason=self.reason,
            outcome=AuditOutcome.SUCCESS if error_code is None else AuditOutcome.FAILURE,
            error_code=error_code,
        )

    def committed_details(self) -> dict[str, bool | int]:
        if self.state_committed and self.result is not None:
            return {"state_committed": True, "version": self.result.version}
        return {}

    def committed_response(self, node: ComputeNode) -> TrustResponse:
        self.result = node.trust
        self.state_committed = True
        return TrustResponse.from_node(node)


class _TrustRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()
        action = AuditAction(self.name)

        async def audited(request: Request):
            writer = getattr(request.app.state, "audit_logger", None)
            request_id = uuid4()
            try:
                # FastAPI parses the request body before resolving route dependencies.
                actor_id = require_admin(request, await admin_bearer(request))
            except HTTPException as error:
                if error.status_code == 401:
                    await run_in_threadpool(
                        _write_audit,
                        writer,
                        actor_type=AuditActorType.ANONYMOUS,
                        request_id=request_id,
                        action=AuditAction.ADMIN_FAILURE,
                        outcome=AuditOutcome.FAILURE,
                        error_code=AuditErrorCode.INVALID_ADMIN_CREDENTIALS,
                    )
                    raise
                return _error_response(500, "internal_error", "Internal trust API error")
            except Exception:
                _log.error("Unexpected trust authentication failure")
                return _error_response(500, "internal_error", "Internal trust API error")

            authenticated = await run_in_threadpool(
                _write_audit,
                writer,
                actor_type=AuditActorType.ADMIN,
                actor_id=actor_id,
                request_id=request_id,
                action=AuditAction.ADMIN_SUCCESS,
                outcome=AuditOutcome.SUCCESS,
            )
            if not authenticated:
                return _error_response(500, "audit_unavailable", "Trust audit is unavailable")

            raw_node_id = request.path_params.get("node_id", "")
            node_id = raw_node_id if re.fullmatch(_NODE_ID_PATTERN, raw_node_id) else None
            context = _TrustRequest(writer, actor_id, request_id, action, node_id)
            request.state.trust_request = context

            try:
                response = await handle(request)
            except Exception as error:
                status, code, message = _public_failure(error)
                await run_in_threadpool(context.record, code)
                return _error_response(status, code.value, message, **context.committed_details())

            if await run_in_threadpool(context.record):
                return response
            if context.state_committed:
                return _error_response(
                    500,
                    "audit_write_failed_after_commit",
                    "Trust change applied, but the audit outcome could not be confirmed",
                    request_id=str(context.request_id),
                    **context.committed_details(),
                )
            return _error_response(500, "audit_unavailable", "Trust audit is unavailable")

        return audited


# The route handler authenticates before parsing the body. This dependency exposes
# the same Bearer scheme to OpenAPI without performing another verification.
router = APIRouter(
    prefix="/api/trust/nodes",
    tags=["trust"],
    route_class=_TrustRoute,
    dependencies=[Depends(admin_bearer)],
)


def _registry(request: Request) -> NodeRegistry:
    return request.app.state.node_registry


def _context(request: Request) -> _TrustRequest:
    return request.state.trust_request


_Registry = Annotated[NodeRegistry, Depends(_registry)]
_Context = Annotated[_TrustRequest, Depends(_context)]


def _safe_reason(reason: str, default: AuditReason) -> AuditReason:
    # Existing node responses include the stored reason. Persist only a known code.
    try:
        return AuditReason(reason)
    except ValueError:
        return default


@router.get("", name=AuditAction.TRUST_LIST.value, response_model=TrustListResponse)
def list_trust(registry: _Registry) -> TrustListResponse:
    return TrustListResponse([
        TrustResponse.from_node(node) for node in registry.list_nodes(refresh_runtime=False)
    ])


@router.get("/{node_id}", name=AuditAction.TRUST_GET.value, response_model=TrustResponse)
def get_trust(node_id: _NodeID, registry: _Registry, context: _Context) -> TrustResponse:
    node = registry.get(node_id, refresh_runtime=False)
    if node is None:
        raise NodeNotFound(node_id)
    context.result = node.trust
    return TrustResponse.from_node(node)


@router.post("/{node_id}/approve", name=AuditAction.TRUST_APPROVE.value, response_model=TrustResponse)
def approve_node(
    node_id: _NodeID, payload: TrustApproveRequest, registry: _Registry, context: _Context,
) -> TrustResponse:
    context.reason = _safe_reason(payload.reason, AuditReason.ADMINISTRATIVE_DECISION)
    return context.committed_response(registry.approve_node(
        node_id,
        expected_version=payload.expected_version,
        approved_by=context.actor_id,
        allowed_data_classes=payload.allowed_data_classes,
        expires_at=payload.expires_at,
        reason=context.reason.value,
        observation=context.observed,
    ))


@router.post("/{node_id}/reject", name=AuditAction.TRUST_REJECT.value, response_model=TrustResponse)
def reject_node(
    node_id: _NodeID, payload: TrustRejectRequest, registry: _Registry, context: _Context,
) -> TrustResponse:
    context.reason = _safe_reason(payload.reason, AuditReason.ADMINISTRATIVE_DECISION)
    return context.committed_response(registry.reject_node(
        node_id,
        expected_version=payload.expected_version,
        rejected_by=context.actor_id,
        reason=context.reason.value,
        observation=context.observed,
    ))


@router.post("/{node_id}/review", name=AuditAction.TRUST_REQUEST_REVIEW.value, response_model=TrustResponse)
def request_review(
    node_id: _NodeID, payload: TrustReviewRequest, registry: _Registry, context: _Context,
) -> TrustResponse:
    context.reason = _safe_reason(payload.reason, AuditReason.RE_REVIEW_REQUESTED)
    return context.committed_response(registry.request_review(
        node_id,
        expected_version=payload.expected_version,
        requested_by=context.actor_id,
        reason=context.reason.value,
        observation=context.observed,
    ))


@router.post("/{node_id}/revoke", name=AuditAction.TRUST_REVOKE.value, response_model=TrustResponse)
def revoke_node(
    node_id: _NodeID, payload: TrustRevokeRequest, registry: _Registry, context: _Context,
) -> TrustResponse:
    context.reason = _safe_reason(payload.reason, AuditReason.ACCESS_WITHDRAWN)
    return context.committed_response(registry.revoke_node(
        node_id,
        expected_version=payload.expected_version,
        revoked_by=context.actor_id,
        reason=context.reason.value,
        observation=context.observed,
    ))
