
import math
import re

from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from backend.models.identity import (
    NodeIdentity,
    NodeType
)


BASE_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class WorkerConfig:

    identity: NodeIdentity

    secret: str = field(repr=False)

    controller_url: str

    gpu_index: int

    heartbeat_interval: float

    http_timeout: float


def load_worker_config(
    path: Path = BASE_DIR / ".env.worker"
) -> WorkerConfig:

    values = dotenv_values(
        path,
        interpolate=False,
        encoding="utf-8-sig"
    )

    def required(key):

        value = values.get(key)

        if not value or not value.strip():
            raise ValueError(
                f"Missing worker configuration: {key}"
            )

        return value.strip()

    node_id = required("WORKER_NODE_ID")

    secret = required("WORKER_NODE_SECRET")

    if not re.fullmatch(r"[0-9a-f]{64}", secret):
        raise ValueError("Invalid worker secret format")

    node_type = NodeType(
        required("WORKER_NODE_TYPE")
    )

    if node_type == NodeType.LOCAL_GPU:

        capabilities = [
            "embedding",
            "gpu_compute",
            "local_processing"
        ]

    elif node_type == NodeType.EDGE_WORKER:

        capabilities = [
            "cpu_compute",
            "local_processing"
        ]

    elif node_type == NodeType.CLOUD_LLM:

        capabilities = [
            "cloud_llm",
            "llm_generation"
        ]

    else:

        raise ValueError(
            "Unsupported physical worker type"
        )

    identity = NodeIdentity(
        node_id=node_id,
        name=required("WORKER_NODE_NAME"),
        node_type=node_type,
        endpoint=required("WORKER_ENDPOINT"),
        capabilities=capabilities
    )

    interval = float(
        required("WORKER_HEARTBEAT_INTERVAL")
    )

    timeout = float(
        required("WORKER_HTTP_TIMEOUT")
    )

    gpu_index = int(
        required("WORKER_GPU_INDEX")
    )

    if not math.isfinite(interval) or not 1 <= interval <= 10:
        raise ValueError("Invalid heartbeat interval")

    if not math.isfinite(timeout) or not 0 < timeout <= 30:
        raise ValueError("Invalid HTTP timeout")

    if gpu_index < 0:
        raise ValueError("Invalid GPU index")

    return WorkerConfig(
        identity=identity,
        secret=secret,
        controller_url=required(
            "WORKER_CONTROLLER_URL"
        ),
        gpu_index=gpu_index,
        heartbeat_interval=interval,
        http_timeout=timeout
    )
