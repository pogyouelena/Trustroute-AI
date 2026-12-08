"""Launch one standalone Worker profile against a running Controller.

Profiles:

* ``cpu``       - CPU sentiment classification Handler
* ``gpu``       - CUDA embedding Handler (requires the CUDA-enabled interpreter)
* ``cloud-llm`` - OpenAI-compatible Cloud LLM Handler (requires LLM environment)

Each profile reads its own worker environment file (identity, secret,
Controller URL, transport settings). The same Controller must hold those
Node IDs and secrets in ``TRUSTROUTE_NODE_SECRETS``. Trust approval remains an
explicit administrator action.

Examples (PowerShell):

    python -m scripts.run_worker --profile cpu --env-file .env.worker.cpu
    D:\\Coding\\python.exe -m scripts.run_worker --profile gpu --env-file .env.worker.gpu
    python -m scripts.run_worker --profile cloud-llm --env-file .env.worker.cloud-llm
"""

import argparse

from pathlib import Path

from backend.models.identity import NodeType
from backend.monitoring.resource_monitor import ResourceMonitor

from worker.agent import WorkerAgent
from worker.config import BASE_DIR, load_worker_config
from worker.handlers import (
    create_cloud_llm_capability_policy,
    create_cloud_llm_handler_registry,
    create_cpu_capability_policy,
    create_cpu_handler_registry,
    create_gpu_embedding_capability_policy,
    create_gpu_embedding_handler_registry,
)
from worker.transport import HttpTransport


_PROFILES = {
    "cpu": (
        NodeType.EDGE_WORKER,
        create_cpu_handler_registry,
        create_cpu_capability_policy,
    ),
    "gpu": (
        NodeType.LOCAL_GPU,
        create_gpu_embedding_handler_registry,
        create_gpu_embedding_capability_policy,
    ),
    "cloud-llm": (
        NodeType.CLOUD_LLM,
        create_cloud_llm_handler_registry,
        create_cloud_llm_capability_policy,
    ),
}


def _default_env_file(profile):
    return BASE_DIR / f".env.worker.{profile}"


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(
        description="Launch one TrustRoute standalone Worker profile"
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=sorted(_PROFILES),
        help="Worker profile to launch",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Worker environment file (defaults to .env.worker.<profile>)",
    )
    args = parser.parse_args(argv)

    expected_node_type, registry_factory, policy_factory = (
        _PROFILES[args.profile]
    )
    env_file = (
        Path(args.env_file)
        if args.env_file is not None
        else _default_env_file(args.profile)
    )

    try:
        config = load_worker_config(env_file)
    except (OSError, ValueError) as error:
        print(f"[WORKER] configuration error: {error}")
        return 2

    if config.identity.node_type is not expected_node_type:
        print(
            "[WORKER] identity node type does not match profile "
            f"(expected {expected_node_type.value})"
        )
        return 2

    try:
        registry = registry_factory()
        policy = policy_factory()
    except (OSError, ValueError) as error:
        print(f"[WORKER] handler configuration error: {error}")
        return 2

    transport = HttpTransport(
        config.controller_url,
        timeout=config.http_timeout,
    )
    monitor = ResourceMonitor(gpu_index=config.gpu_index)

    agent = WorkerAgent(
        config.identity,
        config.secret,
        transport.post,
        monitor.get_all_metrics,
        interval=config.heartbeat_interval,
        handler_registry=registry,
        capability_policy=policy,
        execution_transport=transport,
    )

    if not agent._verified_task_types:
        print(
            "[WORKER] no verified compute capability for this profile; "
            "check CUDA/PyTorch (gpu) or TRUSTROUTE_LLM_* (cloud-llm)"
        )
        return 2

    print("=" * 60)
    print(f"TrustRoute AI - {args.profile.upper()} Worker")
    print("=" * 60)
    print("Node ID:", config.identity.node_id)
    print("Node type:", config.identity.node_type.value)
    print("Controller:", config.controller_url)
    print("Verified capabilities:", sorted(agent.identity.capabilities))
    print("Heartbeat interval:", config.heartbeat_interval)

    try:
        agent.run_forever()
    except KeyboardInterrupt:
        print("\n[WORKER] stopped")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
