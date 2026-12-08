"""Centralized, non-raising audit event generation helpers."""

import logging

from pydantic import ValidationError

from backend.audit.audit_logger import AuditLogger, AuditWriteError
from backend.audit.audit_models import (
    AuditAction,
    AuditActorType,
    AuditEvent,
    AuditOutcome,
    AuditReason,
)


_log = logging.getLogger(__name__)


def write_audit_event(writer: AuditLogger | None, **fields: object) -> bool:
    """Build and persist one canonical event; report failure without raising.

    Diagnostic logging never includes the event fields, exception text, request
    data or credentials. Callers decide whether failure is fail-closed or a
    post-commit diagnostic based on their own transaction boundary.
    """
    if writer is None:
        _log.error("Security audit writer is unavailable")
        return False
    try:
        writer.write(AuditEvent(**fields))
    except (AuditWriteError, ValidationError):
        _log.error("Security audit event could not be recorded")
        return False
    except Exception:
        _log.error("Unexpected security audit writer failure")
        return False
    return True


def write_controller_recovery_complete(writer: AuditLogger | None) -> bool:
    """Record one safe system summary after persistent recovery publication."""
    return write_audit_event(
        writer,
        actor_type=AuditActorType.SYSTEM,
        actor_id="controller",
        action=AuditAction.RECOVERY_COMPLETE,
        reason=AuditReason.SYSTEM_POLICY,
        outcome=AuditOutcome.SUCCESS,
    )
