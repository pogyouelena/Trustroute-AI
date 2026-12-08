"""Manual Cloud LLM smoke test against a real configured API.

This is intentionally not collected by pytest and never runs in CI. Configure
the Worker environment first:

    TRUSTROUTE_LLM_BASE_URL=https://your-provider.example/v1
    TRUSTROUTE_LLM_API_KEY=...            # never commit this value
    TRUSTROUTE_LLM_MODEL=your-model-name

Then run:

    python -m scripts.cloud_llm_smoke --prompt "Explain AI compute scheduling."

Only the model name, finish reason, token usage, and a short text preview are
printed. The API key, endpoint credentials, and request headers are never
printed.
"""

import argparse
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from backend.models.execution import ExecutionOffer, ExecutionRequest
from backend.models.task import TaskRequest, TaskType

from worker.handlers.cloud_llm import (
    CloudLlmConfig,
    CloudLlmError,
    CloudLlmHandler,
)


def build_grant(payload: dict) -> ExecutionRequest:
    task_id = f"smoke-{uuid4().hex}"
    offer = ExecutionOffer(
        task_id=task_id,
        attempt_id=uuid4(),
        worker_id="cloud-llm-smoke-worker",
        controller_epoch=uuid4(),
        selected_trust_version=1,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )
    return ExecutionRequest(
        offer=offer,
        request=TaskRequest(
            task_id=task_id,
            task_type=TaskType.LLM_INFERENCE,
            payload=payload,
        ),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Manual Cloud LLM smoke test (uses real API credentials)"
    )
    parser.add_argument(
        "--prompt",
        default="Explain how AI compute scheduling works in one sentence.",
    )
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    args = parser.parse_args(argv)

    payload = {"schema_version": 1, "prompt": args.prompt}
    if args.system_prompt is not None:
        payload["system_prompt"] = args.system_prompt
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        payload["temperature"] = args.temperature

    try:
        config = CloudLlmConfig.from_env()
        handler = CloudLlmHandler(config=config)
        handler.initialize()
        outcome = handler(build_grant(payload))
    except CloudLlmError as error:
        print(f"[SMOKE] FAILED: {type(error).__name__}")
        return 1
    except KeyboardInterrupt:
        print("[SMOKE] interrupted")
        return 130

    output = outcome.output
    preview = output["text"][:240].replace("\n", " ")

    print("[SMOKE] model:", output["model"])
    print("[SMOKE] finish_reason:", output["finish_reason"])
    print("[SMOKE] usage:", output["usage"])
    print("[SMOKE] text_length:", len(output["text"]))
    print("[SMOKE] text_preview:", preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
