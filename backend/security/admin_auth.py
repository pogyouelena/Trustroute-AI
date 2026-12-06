import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.core.config import AdminCredentials


_admin_bearer = HTTPBearer(scheme_name="AdminBearer", auto_error=False)


def require_admin(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_admin_bearer)],
) -> str:
    """Return the server-configured admin ID after authenticating the request."""
    admin: AdminCredentials | None = getattr(request.app.state, "admin_credentials", None)
    if (
        admin is not None
        and credentials is not None
        and len(request.headers.getlist("authorization")) == 1
        and secrets.compare_digest(
            credentials.credentials.encode("utf-8"),
            admin.token.encode("ascii"),
        )
    ):
        return admin.admin_id

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Admin authentication required",
        headers={"WWW-Authenticate": 'Bearer realm="admin"'},
    )
