
import time


def measure_round_trip(
    operation,
    clock=time.monotonic
):
    """Measure application-level request round-trip time."""

    start = clock()

    result = operation()

    elapsed = clock() - start

    latency_ms = round(
        max(0.0, elapsed * 1000),
        3
    )

    return result, latency_ms
