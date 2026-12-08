"""Authenticated Controller task management API.

The API is a thin authenticated front door over the existing in-process
``TaskService`` and ``ExecutionDispatcher``. It does not implement a second
task execution or scheduling mechanism: subscription queues the task and the
existing execution runner/dispatcher performs scheduling.
"""

import json
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Request,
    Response,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from backend.api.audit_dependencies import (
    require_admin_audited,
    write_admin_management_event,
)
from backend.api.dependencies import (
    get_execution_dispatcher,
    get_task_service,
)
from backend.audit.audit_models import (
    AuditAction,
    AuditErrorCode,
    AuditOutcome,
)
from backend.models.task import TaskRequest, TaskStatus, TaskType
from backend.models.task_api import (
    MANDATORY_CAPABILITIES,
    MAX_CAPABILITIES,
    SUPPORTED_TASK_TYPES,
    TaskAttemptResponse,
    TaskCancelRequest,
    TaskResultResponse,
    TaskStatusResponse,
    TaskSubmitRequest,
)
from backend.security.admin_auth import require_admin
from backend.security.classifier import ClassificationLimitExceeded
from backend.services.attempt_registry import AttemptConflict
from backend.services.execution import ExecutionDispatcher
from backend.tasks.registry import TaskNotFound, TaskVersionConflict
from backend.tasks.service import TaskService
from backend.tasks.state_machine import InvalidTaskTransition


router = APIRouter(prefix="/api/v1/tasks", tags=["Tasks"])

MAX_TASK_REQUEST_BYTES = 256 * 1024
MAX_TASK_PAYLOAD_BYTES = 64 * 1024

# The deployed CUDA embedding Handler declares requires_gpu=True and
# min_gpu_memory_gb=2.0. Embedding API submissions therefore default to that
# GPU-memory floor so they participate in Stage 4.5 capacity reservations.
EMBEDDING_GPU_MEMORY_FLOOR_GB = 2.0

_TERMINAL_STATUSES = frozenset({
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.REJECTED,
    TaskStatus.CANCELLED,
})
_NO_STORE = {"Cache-Control": "no-store"}


def _reject_json_constant(_value):
    raise ValueError("Non-finite JSON value")


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


async def _read_json_object(request: Request) -> dict:
    """Read one bounded, strictly parsed JSON object from the request body."""

    body = bytearray()

    async for chunk in request.stream():

        if len(body) + len(chunk) > MAX_TASK_REQUEST_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Task request body is too large",
            )

        body.extend(chunk)

    if not body:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Task request body is required",
        )

    try:
        text = body.decode("utf-8")
        data = json.loads(
            text,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Task request body is not valid JSON",
        ) from None

    if type(data) is not dict:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Task request body must be a JSON object",
        )

    return data


def _build_task_request(submission: TaskSubmitRequest) -> TaskRequest:
    """Validate task-type capabilities and build the existing TaskRequest."""

    if submission.task_type not in SUPPORTED_TASK_TYPES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Unsupported task type for this deployment",
        )

    mandatory = MANDATORY_CAPABILITIES[submission.task_type]

    if submission.required_capabilities is None:
        required_capabilities = list(mandatory)
    else:
        required_capabilities = list(dict.fromkeys(
            submission.required_capabilities
        ))
        if len(required_capabilities) > MAX_CAPABILITIES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Too many required capabilities",
            )
        if not set(mandatory).issubset(required_capabilities):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Required capabilities do not match the task type",
            )

    try:
        payload_bytes = json.dumps(
            submission.payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Task payload is not valid JSON",
        ) from None

    if len(payload_bytes) > MAX_TASK_PAYLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Task payload is too large",
        )

    requires_gpu = submission.requires_gpu
    min_gpu_memory_gb = submission.min_gpu_memory_gb

    if submission.task_type is TaskType.EMBEDDING:
        # Embedding is a CUDA-only task type. It must always require GPU
        # metrics and reserve at least the Handler's declared GPU-memory floor.
        requires_gpu = True
        requested_memory = (
            submission.min_gpu_memory_gb
            if submission.min_gpu_memory_gb is not None
            else 0.0
        )
        min_gpu_memory_gb = max(
            EMBEDDING_GPU_MEMORY_FLOOR_GB,
            requested_memory,
        )

    return TaskRequest(
        task_type=submission.task_type,
        payload=submission.payload,
        data_class=submission.data_class,
        required_capabilities=required_capabilities,
        priority=submission.priority,
        requires_gpu=requires_gpu,
        min_gpu_memory_gb=min_gpu_memory_gb,
        max_latency_ms=submission.max_latency_ms,
    )


@router.post(
    "",
    response_model=TaskStatusResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        401: {"description": "Admin authentication required"},
        413: {"description": "Task request body or payload is too large"},
        422: {"description": "Invalid task submission"},
        503: {"description": "Execution services are unavailable"},
    },
)
async def submit_task(
    request: Request,
    response: Response,
    task_service: Annotated[TaskService, Depends(get_task_service)],
    _admin_id: Annotated[str, Depends(require_admin)],
) -> TaskStatusResponse:

    data = await _read_json_object(request)

    try:
        submission = TaskSubmitRequest.model_validate(data)
    except ValidationError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid task submission",
        ) from None

    task_request = _build_task_request(submission)

    try:
        record = await run_in_threadpool(
            task_service.submit_task, task_request,
        )
    except ClassificationLimitExceeded:
        # Fail closed: the payload could not be fully inspected for
        # classification, so no task is created. The response contains only
        # a stable code and never echoes payload content.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": ClassificationLimitExceeded.reason_code,
                "message": "Task data could not be fully classified",
            },
        ) from None

    response.headers.update(_NO_STORE)
    return TaskStatusResponse.from_record(record)


@router.get(
    "/{task_id}",
    response_model=TaskStatusResponse,
    responses={
        401: {"description": "Admin authentication required"},
        404: {"description": "Task not found"},
        503: {"description": "Execution services are unavailable"},
    },
)
def get_task(
    task_id: Annotated[str, Path(min_length=1, max_length=128)],
    response: Response,
    task_service: Annotated[TaskService, Depends(get_task_service)],
    _admin_id: Annotated[str, Depends(require_admin)],
) -> TaskStatusResponse:

    try:
        record = task_service.get_task(task_id)
    except TaskNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        ) from None

    response.headers.update(_NO_STORE)
    return TaskStatusResponse.from_record(record)


@router.post(
    "/{task_id}/cancel",
    response_model=TaskStatusResponse,
    status_code=status.HTTP_200_OK,
    responses={
        401: {"description": "Admin authentication required"},
        404: {"description": "Task not found"},
        409: {"description": "Task cancellation conflict"},
        422: {"description": "Invalid cancellation request"},
        503: {"description": "Execution services are unavailable"},
    },
)
def cancel_task(
    request: Request,
    task_id: Annotated[str, Path(min_length=1, max_length=128)],
    payload: TaskCancelRequest,
    response: Response,
    dispatcher: Annotated[
        ExecutionDispatcher, Depends(get_execution_dispatcher)
    ],
    _admin_id: Annotated[str, Depends(require_admin_audited)],
) -> TaskStatusResponse | JSONResponse:
    """Cancel a Task (including a blocked recovered queue head) by admin."""

    def record_failure(error_code: AuditErrorCode) -> None:
        write_admin_management_event(
            request,
            action=AuditAction.TASK_CANCEL,
            outcome=AuditOutcome.FAILURE,
            error_code=error_code,
        )

    try:
        record = dispatcher.cancel(task_id, payload.expected_version)
    except TaskNotFound:
        record_failure(AuditErrorCode.TASK_NOT_FOUND)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        ) from None
    except (TaskVersionConflict, InvalidTaskTransition, AttemptConflict):
        record_failure(AuditErrorCode.TASK_CANCELLATION_CONFLICT)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Task cancellation conflicts with current state",
        ) from None
    except Exception:
        record_failure(AuditErrorCode.INTERNAL_ERROR)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Task cancellation failed",
        ) from None

    audited = write_admin_management_event(
        request,
        action=AuditAction.TASK_CANCEL,
        outcome=AuditOutcome.SUCCESS,
    )
    if not audited:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            headers=_NO_STORE,
            content={
                "detail": {
                    "code": "audit_write_failed_after_commit",
                    "message": (
                        "Task cancellation was applied, but the audit outcome "
                        "could not be confirmed"
                    ),
                    "task_id": record.task_id,
                    "task_status": record.status.value,
                    "task_version": record.task_version,
                    "request_id": str(
                        getattr(request.state, "audit_request_id", "")
                    ),
                },
            },
        )

    response.headers.update(_NO_STORE)
    return TaskStatusResponse.from_record(record)


@router.get(
    "/{task_id}/result",
    response_model=TaskResultResponse,
    responses={
        401: {"description": "Admin authentication required"},
        404: {"description": "Task not found"},
        409: {"description": "Task result is not available yet"},
        503: {"description": "Execution services are unavailable"},
    },
)
def get_task_result(
    task_id: Annotated[str, Path(min_length=1, max_length=128)],
    response: Response,
    dispatcher: Annotated[
        ExecutionDispatcher, Depends(get_execution_dispatcher)
    ],
    _admin_id: Annotated[str, Depends(require_admin)],
) -> TaskResultResponse:

    try:
        snapshot = dispatcher.get_execution_snapshot(task_id)
    except TaskNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        ) from None

    task = snapshot.task

    if task.status not in _TERMINAL_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Task result is not available yet",
        )

    response.headers.update(_NO_STORE)
    return TaskResultResponse(
        task_id=task.task_id,
        status=task.status,
        error_code=task.error_code,
        result=task.result,
        receipt=snapshot.receipt,
        finished_at=task.finished_at,
    )


@router.get(
    "/{task_id}/attempt",
    response_model=TaskAttemptResponse,
    responses={
        401: {"description": "Admin authentication required"},
        404: {"description": "Task or attempt not found"},
        503: {"description": "Execution services are unavailable"},
    },
)
def get_task_attempt(
    task_id: Annotated[str, Path(min_length=1, max_length=128)],
    response: Response,
    dispatcher: Annotated[
        ExecutionDispatcher, Depends(get_execution_dispatcher)
    ],
    _admin_id: Annotated[str, Depends(require_admin)],
) -> TaskAttemptResponse:

    try:
        snapshot = dispatcher.get_execution_snapshot(task_id)
    except TaskNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        ) from None

    if snapshot.attempt is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task attempt not found",
        )

    task = snapshot.task
    response.headers.update(_NO_STORE)
    return TaskAttemptResponse(
        task_id=task.task_id,
        status=task.status,
        selected_node_id=task.selected_node_id,
        selected_trust_version=task.selected_trust_version,
        attempt=snapshot.attempt,
        receipt=snapshot.receipt,
    )
