
from subprocess import CompletedProcess

from backend.monitoring import resource_monitor

from backend.monitoring.resource_monitor import (
    ResourceMonitor
)


def test_cpu_metrics():

    monitor = ResourceMonitor()

    result = monitor.get_cpu_metrics()

    assert 0 <= result["cpu_usage"] <= 100


def test_memory_metrics():

    monitor = ResourceMonitor()

    result = monitor.get_memory_metrics()

    assert 0 <= result["memory_usage"] <= 100

    assert result["memory_total_gb"] > 0


def test_gpu_metrics_parsing(monkeypatch):

    monkeypatch.setattr(
        resource_monitor.shutil,
        "which",
        lambda name: "nvidia-smi"
    )

    def fake_run(*args, **kwargs):

        return CompletedProcess(
            args=args,
            returncode=0,
            stdout=(
                "NVIDIA Test GPU, "
                "580.00, 30, 8192, 2048, 45\n"
            ),
            stderr=""
        )

    monkeypatch.setattr(
        resource_monitor.subprocess,
        "run",
        fake_run
    )

    monitor = ResourceMonitor()

    result = monitor.get_gpu_metrics()

    assert result["gpu_metrics_available"] is True

    assert result["gpu_usage"] == 30

    assert result["gpu_memory_usage"] == 25


def test_gpu_unavailable(monkeypatch):

    monkeypatch.setattr(
        resource_monitor.shutil,
        "which",
        lambda name: None
    )

    monitor = ResourceMonitor()

    result = monitor.get_gpu_metrics()

    assert result["gpu_metrics_available"] is False

    assert result["gpu_usage"] is None

    assert result["gpu_error"] is not None
