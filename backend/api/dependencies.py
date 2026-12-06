"""FastAPI dependencies for the active execution lifespan."""

from fastapi import HTTPException, Request, status

from backend.services.execution import ExecutionDispatcher
from backend.tasks.service import TaskService


_EXECUTION_UNAVAILABLE = "Execution services are unavailable"


def get_task_service(request: Request) -> TaskService:
    """Return the application-scoped task service."""
    service: TaskService | None = getattr(request.app.state, "task_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_EXECUTION_UNAVAILABLE,
        )
    return service


def get_execution_dispatcher(request: Request) -> ExecutionDispatcher:
    """Return the application-scoped execution dispatcher."""
    dispatcher: ExecutionDispatcher | None = getattr(
        request.app.state, "execution_dispatcher", None
    )
    if dispatcher is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_EXECUTION_UNAVAILABLE,
        )
    return dispatcher
