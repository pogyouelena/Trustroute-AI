
import json
import os
import re

from pathlib import Path
from collections.abc import Mapping

from dotenv import dotenv_values


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

ENV_FILE = BASE_DIR / ".env"

SECRET_CONFIG_KEY = "TRUSTROUTE_NODE_SECRETS"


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

    return node_secrets
