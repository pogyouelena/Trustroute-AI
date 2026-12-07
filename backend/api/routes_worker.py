"""Worker execution authentication, offers, grants, and result submission."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, WithJsonSchema, field_validator,
)

from backend.api.dependencies import get_execution_dispatcher
from backend.models.execution import ExecutionRequest, ExecutionResponse, ResultReceipt
from backend.models.execution_wire import ExecutionWireError
from backend.security.execution_body import (
    MAX_EXECUTION_BODY_BYTES, ExecutionBodyTooLarge, canonical_execution_body,
)
from backend.security.identity import ChallengeCapacityExceeded
from backend.services.attempt_registry import AttemptConflict, AttemptExpired, AttemptNotFound, ResultConflict
from backend.services.execution import ExecutionDenied, ExecutionDispatcher
from backend.tasks.registry import TaskExecutionOwned, TaskNotFound, TaskVersionConflict
from backend.tasks.state_machine import InvalidTaskTransition


MAX_WORKER_CHALLENGE_BODY_BYTES = 4096
MAX_WORKER_POLL_BODY_BYTES = 4096
MAX_WORKER_START_BODY_BYTES = 4096
WorkerChallengePurpose = Literal["worker_poll", "worker_start", "worker_result"]
WorkerNodeID = Annotated[
    str, Field(strict=True, min_length=3, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
]
WorkerProofHex = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$")]

router = APIRouter(prefix="/api/v1/worker", tags=["Worker"])


class WorkerChallengeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    node_id: WorkerNodeID
    purpose: WorkerChallengePurpose


class WorkerChallengeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: WorkerNodeID
    nonce: WorkerProofHex
    purpose: WorkerChallengePurpose


class WorkerPollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    node_id: WorkerNodeID
    nonce: WorkerProofHex
    signature: WorkerProofHex = Field(repr=False)


class WorkerPollResponse(BaseModel):
    task_id: str
    attempt_id: UUID
    controller_epoch: UUID
    expires_at: AwareDatetime


class WorkerStartRequest(WorkerPollRequest):
    task_id: Annotated[str, Field(strict=True, min_length=1, max_length=256)]
    attempt_id: Annotated[UUID, Field(strict=True)]
    controller_epoch: Annotated[UUID, Field(strict=True)]


class WorkerResultRequest(WorkerStartRequest, ExecutionResponse):
    # The inline OpenAPI body schema needs no reference to a local JsonValue definition.
    output: Annotated[JsonValue, WithJsonSchema({})] = Field(default=None, repr=False)
    error_message: Annotated[str, Field(strict=True, max_length=1024)] | None = Field(default=None, repr=False)

    @field_validator("error_code", mode="before")
    @classmethod
    def bound_error_code(cls, value: object) -> object:
        # Enforce the wire limit before ExecutionResponse trims the diagnostic code.
        if isinstance(value, str) and len(value) > 100:
            raise ValueError("Worker result error code is too long")
        return value


async def _read_worker_body(request: Request, *, limit: int, size_error: str) -> bytes:
    # A normal FastAPI body parameter would read the complete request first.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=size_error,
            )
        body.extend(chunk)
    return bytes(body)


async def _read_challenge_request(request: Request) -> WorkerChallengeRequest:
    body = await _read_worker_body(
        request, limit=MAX_WORKER_CHALLENGE_BODY_BYTES,
        size_error="Worker challenge request body is too large",
    )
    try:
        return WorkerChallengeRequest.model_validate_json(canonical_execution_body(body))
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid Worker challenge request",
        ) from None


@router.post(
    "/challenge",
    response_model=WorkerChallengeResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": WorkerChallengeRequest.model_json_schema()}},
        },
    },
    responses={
        401: {"description": "Authentication failed"},
        413: {"description": "Request body too large"},
        422: {"description": "Invalid Worker challenge request"},
        429: {"description": "Pending challenge capacity exhausted"},
        503: {"description": "Worker challenge service unavailable"},
    },
)
def request_worker_challenge(
    payload: Annotated[WorkerChallengeRequest, Depends(_read_challenge_request)],
    request: Request,
) -> WorkerChallengeResponse:
    registry = getattr(request.app.state, "node_registry", None)
    authenticator = getattr(request.app.state, "identity_authenticator", None)
    if registry is None or authenticator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Worker challenge service is unavailable",
        )

    if registry.get(payload.node_id, refresh_runtime=False) is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication failed")

    try:
        challenge = authenticator.issue_challenge(payload.node_id, purpose=payload.purpose)
    except ChallengeCapacityExceeded:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many pending authentication challenges",
        ) from None
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication failed",
        ) from None

    return WorkerChallengeResponse(
        node_id=challenge.node_id, nonce=challenge.nonce, purpose=challenge.purpose,
    )


async def _read_poll_request(request: Request) -> tuple[WorkerPollRequest, bytes]:
    body = await _read_worker_body(
        request, limit=MAX_WORKER_POLL_BODY_BYTES,
        size_error="Worker Poll request body is too large",
    )
    try:
        return WorkerPollRequest.model_validate_json(canonical_execution_body(body)), body
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid Worker Poll request",
        ) from None


def _authenticate_poll(
    request: Request,
    signed_request: Annotated[tuple[WorkerPollRequest, bytes], Depends(_read_poll_request)],
) -> str:
    payload, body = signed_request
    return _authenticate_worker(request, payload, body, purpose="worker_poll")


def _authenticate_worker(
    request: Request, payload: WorkerPollRequest, body: bytes, *, purpose: WorkerChallengePurpose,
) -> str:
    authenticator = getattr(request.app.state, "identity_authenticator", None)
    registry = getattr(request.app.state, "node_registry", None)
    if authenticator is None or registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Worker authentication services are unavailable",
        )

    worker_id = authenticator.verify_execution(
        payload.node_id, payload.nonce, payload.signature,
        purpose=purpose, body=body, body_contains_signature=True,
    )
    if worker_id is None or registry.get(worker_id, refresh_runtime=False) is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication failed")
    return worker_id


@router.post(
    "/poll",
    response_model=WorkerPollResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": WorkerPollRequest.model_json_schema()}},
        },
    },
    responses={
        204: {"description": "No eligible offer for the authenticated Worker"},
        401: {"description": "Authentication failed"},
        413: {"description": "Request body too large"},
        422: {"description": "Invalid Worker Poll request"},
        500: {"description": "Worker offer lookup failed"},
        503: {"description": "Worker Poll service unavailable"},
    },
)
def poll_worker_offer(
    worker_id: Annotated[str, Depends(_authenticate_poll)],
    dispatcher: Annotated[ExecutionDispatcher, Depends(get_execution_dispatcher)],
) -> WorkerPollResponse | Response:
    try:
        offer = dispatcher.get_offer_for_worker(worker_id)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to look up Worker offer",
        ) from None
    if offer is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return WorkerPollResponse(
        task_id=offer.task_id, attempt_id=offer.attempt_id,
        controller_epoch=offer.controller_epoch, expires_at=offer.expires_at,
    )


def _grant_worker_start(request: Request, body: bytes, payload: WorkerStartRequest) -> bytes:
    worker_id = _authenticate_worker(request, payload, body, purpose="worker_start")
    dispatcher = get_execution_dispatcher(request)
    try:
        return dispatcher.start_http(
            payload.task_id, payload.attempt_id, worker_id, controller_epoch=payload.controller_epoch,
        )
    except (AttemptNotFound, TaskNotFound):
        raise HTTPException(status_code=404, detail="Execution attempt not found") from None
    except AttemptExpired:
        raise HTTPException(status_code=410, detail="Execution attempt expired") from None
    except (AttemptConflict, TaskExecutionOwned, TaskVersionConflict, InvalidTaskTransition):
        raise HTTPException(status_code=409, detail="Execution attempt cannot be started") from None
    except ExecutionDenied as error:
        if error.reason_code in {"task_mismatch", "worker_mismatch"}:
            raise HTTPException(status_code=404, detail="Execution attempt not found") from None
        if error.reason_code in {"attempt_not_offered", "selection_mismatch", "controller_epoch_mismatch"}:
            raise HTTPException(status_code=409, detail="Execution attempt cannot be started") from None
        raise HTTPException(status_code=403, detail="Execution authorization denied") from None
    except ExecutionWireError:
        raise HTTPException(status_code=500, detail="Execution request cannot be sent") from None


@router.post(
    "/start",
    response_model=ExecutionRequest,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": WorkerStartRequest.model_json_schema()}},
        },
    },
    responses={
        200: {"headers": {"Cache-Control": {"schema": {"type": "string", "enum": ["no-store"]}}}},
        401: {"description": "Authentication failed"},
        403: {"description": "Execution authorization denied"},
        404: {"description": "Execution attempt not found"},
        409: {"description": "Execution attempt cannot be started"},
        410: {"description": "Execution attempt expired"},
        413: {"description": "Request body too large"},
        422: {"description": "Invalid Worker Start request"},
        500: {"description": "Execution request could not be granted"},
        503: {"description": "Worker Start service unavailable"},
    },
)
async def start_worker_execution(request: Request) -> Response:
    headers = {"Cache-Control": "no-store"}
    try:
        body = await _read_worker_body(
            request, limit=MAX_WORKER_START_BODY_BYTES,
            size_error="Worker Start request body is too large",
        )
        try:
            payload = WorkerStartRequest.model_validate_json(canonical_execution_body(body))
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid Worker Start request") from None

        grant = await run_in_threadpool(_grant_worker_start, request, body, payload)
    except HTTPException as error:
        raise HTTPException(
            status_code=error.status_code, detail=error.detail,
            headers={**(error.headers or {}), **headers},
        ) from None
    except Exception:
        raise HTTPException(status_code=500, detail="Unable to start Worker execution", headers=headers) from None
    return Response(content=grant, media_type="application/json", headers=headers)


_RESULT_SIZE_ERROR = "Worker Result request body is too large"


def _submit_worker_result(request: Request, body: bytes) -> ResultReceipt:
    try:
        payload = WorkerResultRequest.model_validate_json(canonical_execution_body(body))
    except ExecutionBodyTooLarge:
        raise HTTPException(status_code=413, detail=_RESULT_SIZE_ERROR) from None
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid Worker Result request") from None

    worker_id = _authenticate_worker(request, payload, body, purpose="worker_result")
    dispatcher = get_execution_dispatcher(request)
    result = ExecutionResponse.model_validate(payload.model_dump(exclude={"node_id", "nonce", "signature"}))
    try:
        return dispatcher.submit_result(worker_id, result)
    except (AttemptNotFound, TaskNotFound):
        raise HTTPException(status_code=404, detail="Execution attempt not found") from None
    except AttemptExpired:
        raise HTTPException(status_code=410, detail="Execution attempt expired") from None
    except (AttemptConflict, ResultConflict, TaskExecutionOwned, TaskVersionConflict, InvalidTaskTransition):
        raise HTTPException(status_code=409, detail="Execution result conflicts with the attempt") from None
    except ExecutionDenied as error:
        if error.reason_code in {"task_mismatch", "worker_mismatch"}:
            raise HTTPException(status_code=404, detail="Execution attempt not found") from None
        if error.reason_code in {"controller_epoch_mismatch", "attempt_not_running", "selection_mismatch"}:
            raise HTTPException(status_code=409, detail="Execution result conflicts with the attempt") from None
        raise HTTPException(status_code=500, detail="Unable to accept Worker result") from None
    except Exception:
        raise HTTPException(status_code=500, detail="Unable to accept Worker result") from None


@router.post(
    "/result",
    response_model=ResultReceipt,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": WorkerResultRequest.model_json_schema()}},
        },
    },
    responses={
        200: {"headers": {"Cache-Control": {"schema": {"type": "string", "enum": ["no-store"]}}}},
        401: {"description": "Authentication failed"},
        404: {"description": "Execution attempt not found"},
        409: {"description": "Execution result conflicts with the attempt"},
        410: {"description": "Execution attempt expired"},
        413: {"description": "Request body too large"},
        422: {"description": "Invalid Worker Result request"},
        500: {"description": "Result acceptance failed"},
        503: {"description": "Worker Result service unavailable"},
    },
)
async def submit_worker_result(request: Request) -> Response:
    headers = {"Cache-Control": "no-store"}
    try:
        body = await _read_worker_body(request, limit=MAX_EXECUTION_BODY_BYTES, size_error=_RESULT_SIZE_ERROR)
        receipt = await run_in_threadpool(_submit_worker_result, request, body)
        content = ResultReceipt.model_validate(receipt).model_dump_json()
    except HTTPException as error:
        raise HTTPException(
            status_code=error.status_code, detail=error.detail,
            headers={**(error.headers or {}), **headers},
        ) from None
    except Exception:
        raise HTTPException(status_code=500, detail="Unable to accept Worker result", headers=headers) from None
    return Response(content=content, media_type="application/json", headers=headers)
