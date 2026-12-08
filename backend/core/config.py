
import json
import os
import re
import secrets

from pathlib import Path
from collections.abc import Mapping
from dataclasses import dataclass, field

from dotenv import dotenv_values


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

ENV_FILE = BASE_DIR / ".env"

SECRET_CONFIG_KEY = "TRUSTROUTE_NODE_SECRETS"
ADMIN_ID_CONFIG_KEY = "TRUSTROUTE_ADMIN_ID"
ADMIN_TOKEN_CONFIG_KEY = "TRUSTROUTE_ADMIN_TOKEN"
DATABASE_URL_CONFIG_KEY = "DATABASE_URL"


def load_database_url(
    env_file: Path = ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Return the configured SQLite URL, or None when persistence is disabled.

    This only reads configuration. It never opens or creates a database file;
    URL validation is performed by ``backend.database.db.parse_database_url``.
    System environment values take precedence over the env file.
    """

    if environ is None:
        environ = os.environ

    file_config = dotenv_values(env_file, interpolate=False)
    raw = environ.get(
        DATABASE_URL_CONFIG_KEY,
        file_config.get(DATABASE_URL_CONFIG_KEY),
    )

    if not isinstance(raw, str):
        return None

    value = raw.strip()
    return value or None


@dataclass(frozen=True)
class AdminCredentials:
    admin_id: str
    token: str = field(repr=False)


def load_admin_credentials(
    node_secrets: Mapping[str, str],
    env_file: Path = ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> AdminCredentials | None:
    """Load a complete, distinct admin credential pair or disable admin auth."""
    if environ is None:
        environ = os.environ

    file_config = dotenv_values(env_file, interpolate=False)
    admin_id = (
        environ.get(ADMIN_ID_CONFIG_KEY, file_config.get(ADMIN_ID_CONFIG_KEY)) or ""
    ).strip()
    token = environ.get(
        ADMIN_TOKEN_CONFIG_KEY, file_config.get(ADMIN_TOKEN_CONFIG_KEY),
    )

    if not admin_id or not token:
        return None

    # Bearer tokens use the b64token syntax defined in RFC 6750.
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", token):
        return None

    if len(token) < 32:
        return None

    token_bytes = token.encode("ascii")
    if any(
        secrets.compare_digest(token_bytes, node_secret.encode("utf-8"))
        for node_secret in node_secrets.values()
    ):
        return None

    return AdminCredentials(admin_id=admin_id, token=token)


def validate_unique_node_secrets(node_secrets: Mapping[str, str]) -> None:
    """Require a distinct secret for each configured Worker."""
    if len(set(node_secrets.values())) != len(node_secrets):
        raise ValueError("Worker secrets must be unique per node")


def load_node_secrets(
    env_file: Path = ENV_FILE,
    environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """
    Load and validate individual node secrets.

    System environment variables take precedence
    over values stored in the .env file.
    """

    if environ is None:
        environ = os.environ

    # Read local configuration
    file_config = dotenv_values(
        env_file,
        interpolate=False
    )

    raw_config = environ.get(
        SECRET_CONFIG_KEY,
        file_config.get(SECRET_CONFIG_KEY, "{}")
    )

    # Parse JSON configuration
    try:
        node_secrets = json.loads(raw_config)

    except (json.JSONDecodeError, TypeError):
        raise ValueError(
            "Invalid node secret configuration"
        ) from None

    # Validate configuration type
    if not isinstance(node_secrets, dict):
        raise ValueError(
            "Node secrets must be a JSON object"
        )

    # Validate each node credential
    for node_id, secret in node_secrets.items():

        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}",
            node_id
        ):
            raise ValueError(
                "Invalid node ID in secret configuration"
            )

        if not isinstance(secret, str):
            raise ValueError(
                "Node secret must be a string"
            )

        if not re.fullmatch(r"[0-9a-f]{64}", secret):
            raise ValueError(
                "Node secret must contain 64 lowercase hex characters"
            )

    validate_unique_node_secrets(node_secrets)
    return node_secrets
