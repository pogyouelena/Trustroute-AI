"""Bounded JSON encoding for a Worker HTTP execution grant."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from pydantic_core import TzInfo

from backend.models.execution import ExecutionOffer
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import DataClassification
from backend.security.execution_body import canonical_execution_body


class ExecutionWireError(ValueError):
    """The stored task cannot be represented by the HTTP execution protocol."""


def encode_execution_grant(offer: ExecutionOffer, request: TaskRequest) -> bytes:
    """Encode the complete grant without invoking arbitrary payload serializers."""
    if (
        type(request) is not TaskRequest
        or type(request.task_type) is not TaskType
        or type(request.data_class) is not DataClassification
        or type(request.created_at) is not datetime
        or type(request.created_at.tzinfo) not in (type(None), timezone, ZoneInfo, TzInfo)
    ):
        raise ExecutionWireError("Task input cannot be sent through the Worker API")

    # Read native values directly. The canonical encoder checks their exact
    # types and bounds the whole response before any grant is published.
    fields = {name: getattr(request, name) for name in TaskRequest.model_fields}
    fields.update(
        task_type=request.task_type.value,
        data_class=request.data_class.value,
        created_at=request.created_at.isoformat(),
    )
    try:
        return canonical_execution_body({"offer": offer.model_dump(mode="json"), "request": fields})
    except ValueError:
        raise ExecutionWireError("Task input cannot be sent through the Worker API") from None
