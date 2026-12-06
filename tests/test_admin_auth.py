from functools import partial
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from backend.core.config import load_admin_credentials
from backend.main import create_app
from backend.security.admin_auth import require_admin


ADMIN_ID = "test-admin"
ADMIN_TOKEN = "test-only-admin-token-0123456789abcdef"
WORKER_SECRET = "a" * 64
NODE_SECRETS = {"test-worker": WORKER_SECRET}


@pytest.fixture
def admin_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.delenv("TRUSTROUTE_ADMIN_ID", raising=False)
    monkeypatch.delenv("TRUSTROUTE_ADMIN_TOKEN", raising=False)
    monkeypatch.setattr(
        "backend.main.load_admin_credentials",
        partial(load_admin_credentials, env_file=env_file),
    )
    return env_file


def admin_test_client(app: FastAPI) -> TestClient:
    @app.post("/test/admin")
    def admin_probe(admin_id: Annotated[str, Depends(require_admin)]):
        return {"admin_id": admin_id}

    return TestClient(app)


@pytest.fixture
def client(admin_env_file, monkeypatch):
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    return admin_test_client(create_app(node_secrets=NODE_SECRETS))


def assert_unauthorized(response):
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="admin"'
    assert response.json() == {"detail": "Admin authentication required"}


@pytest.mark.parametrize("scheme", ["Bearer ", "bearer  "])
def test_valid_admin_uses_server_identity(client, scheme):
    response = client.post(
        "/test/admin",
        headers={"Authorization": scheme + ADMIN_TOKEN, "X-Admin-Id": "spoofed"},
        params={"admin_id": "spoofed"},
        json={"admin_id": "spoofed"},
    )

    assert response.status_code == 200
    assert response.json() == {"admin_id": ADMIN_ID}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer   "},
        {"Authorization": "Basic " + ADMIN_TOKEN},
        {"Authorization": "Bearer test-wrong-admin-token"},
        {"Authorization": "Bearer " + WORKER_SECRET},
        {"Authorization": "Bearer " + ADMIN_TOKEN + ", other"},
        {"Authorization": b"Bearer \xff"},
        [("Authorization", "Bearer " + ADMIN_TOKEN), ("Authorization", "Bearer other")],
    ],
    ids=[
        "missing-header", "missing-token", "spaces-only", "wrong-scheme",
        "wrong-token", "worker-secret", "combined-header", "non-ascii-token",
        "duplicate-header",
    ],
)
def test_invalid_authorization_is_rejected(client, headers):
    assert_unauthorized(client.post("/test/admin", headers=headers))


def test_credentials_in_query_or_body_are_rejected(client):
    response = client.post(
        "/test/admin",
        params={"access_token": ADMIN_TOKEN},
        json={"access_token": ADMIN_TOKEN},
    )

    assert_unauthorized(response)


@pytest.mark.parametrize(
    ("admin_id", "token"),
    [
        (None, None),
        (None, ADMIN_TOKEN),
        (ADMIN_ID, None),
        ("  ", ADMIN_TOKEN),
        (ADMIN_ID, ""),
        (ADMIN_ID, f"{ADMIN_TOKEN} invalid"),
        (ADMIN_ID, ADMIN_TOKEN[:31]),
        (ADMIN_ID, WORKER_SECRET),
    ],
    ids=[
        "missing-both", "missing-id", "missing-token", "blank-id", "blank-token",
        "malformed-token", "short-token", "worker-secret-collision",
    ],
)
def test_unusable_configuration_disables_admin_auth(
    admin_env_file, monkeypatch, admin_id, token,
):
    if admin_id is not None:
        monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", admin_id)
    if token is not None:
        monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", token)
    client = admin_test_client(create_app(node_secrets=NODE_SECRETS))

    response = client.post(
        "/test/admin",
        headers={"Authorization": "Bearer " + (token or ADMIN_TOKEN)},
    )

    assert_unauthorized(response)
    assert client.get("/health").status_code == 200


def test_unconfigured_fastapi_app_rejects_admin_request():
    client = admin_test_client(FastAPI())

    response = client.post(
        "/test/admin", headers={"Authorization": "Bearer " + ADMIN_TOKEN},
    )

    assert_unauthorized(response)


def test_admin_config_loads_dotenv_and_hides_token_in_repr(admin_env_file):
    admin_env_file.write_text(
        f"TRUSTROUTE_ADMIN_ID={ADMIN_ID}\nTRUSTROUTE_ADMIN_TOKEN={ADMIN_TOKEN}\n",
        encoding="utf-8",
    )

    credentials = load_admin_credentials(NODE_SECRETS, env_file=admin_env_file)

    assert credentials is not None
    assert credentials.admin_id == ADMIN_ID
    assert credentials.token == ADMIN_TOKEN
    assert ADMIN_TOKEN not in repr(credentials)


def test_admin_config_environment_overrides_dotenv(admin_env_file, monkeypatch):
    file_token = "file-test-token-0123456789abcdef"
    admin_env_file.write_text(
        f"TRUSTROUTE_ADMIN_ID=file-admin\nTRUSTROUTE_ADMIN_TOKEN={file_token}\n",
        encoding="utf-8",
    )
    assert load_admin_credentials(NODE_SECRETS, env_file=admin_env_file) is not None
    monkeypatch.setenv("TRUSTROUTE_ADMIN_ID", ADMIN_ID)
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", ADMIN_TOKEN)
    client = admin_test_client(create_app(node_secrets=NODE_SECRETS))

    response = client.post(
        "/test/admin", headers={"Authorization": "Bearer " + ADMIN_TOKEN},
    )

    assert response.status_code == 200
    assert response.json() == {"admin_id": ADMIN_ID}
    monkeypatch.setenv("TRUSTROUTE_ADMIN_TOKEN", "")
    disabled_client = admin_test_client(create_app(node_secrets=NODE_SECRETS))
    assert_unauthorized(disabled_client.post(
        "/test/admin", headers={"Authorization": "Bearer " + file_token},
    ))
