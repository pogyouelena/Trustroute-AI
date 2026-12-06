
import csv
import shutil
import subprocess

from datetime import datetime, timezone

import psutil


class ResourceMonitor:
    """
    Collect real CPU, memory and NVIDIA GPU metrics.
    """

    def __init__(self, gpu_index: int = 0):

        self.gpu_index = gpu_index

    # ======================================
    # CPU Monitoring
    # ======================================

    def get_cpu_metrics(self):

        return {
            "cpu_usage": psutil.cpu_percent(
                interval=0.2
            ),
            "cpu_count": psutil.cpu_count(
                logical=True
            )
        }

    # ======================================
    # Memory Monitoring
    # ======================================

    def get_memory_metrics(self):

        memory = psutil.virtual_memory()

        return {
            "memory_usage": memory.percent,

            "memory_total_gb": round(
                memory.total / (1024 ** 3), 2
            ),

            "memory_available_gb": round(
                memory.available / (1024 ** 3), 2
            )
        }

    # ======================================
    # GPU Monitoring
    # ======================================

    @staticmethod
    def parse_number(value):

        try:
            return float(value.strip())

        except (ValueError, TypeError):
            return None

    def get_gpu_metrics(self):

        metrics = {
            "gpu_metrics_available": False,
            "gpu_index": self.gpu_index,
            "gpu_name": None,
            "driver_version": None,
            "gpu_usage": None,
            "gpu_memory_total_mib": None,
            "gpu_memory_used_mib": None,
            "gpu_memory_usage": None,
            "gpu_temperature": None,
            "gpu_error": None
        }

        executable = shutil.which("nvidia-smi")

        if executable is None:

            metrics["gpu_error"] = (
                "nvidia-smi not found"
            )

            return metrics

        command = [
            executable,
            f"--id={self.gpu_index}",
            "--query-gpu=name,driver_version,"
            "utilization.gpu,memory.total,"
            "memory.used,temperature.gpu",
            "--format=csv,noheader,nounits"
        ]

        try:

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=5,
                check=True
            )

            rows = list(
                csv.reader(
                    result.stdout.strip().splitlines()
                )
            )

            if len(rows) != 1 or len(rows[0]) != 6:
                raise ValueError("Invalid GPU response")

            values = [
                value.strip()
                for value in rows[0]
            ]

            gpu_name = values[0]
            driver_version = values[1]

            gpu_usage = self.parse_number(values[2])

            memory_total = self.parse_number(values[3])

            memory_used = self.parse_number(values[4])

            temperature = self.parse_number(values[5])

            memory_usage = None

            if (
                memory_total is not None
                and memory_total > 0
                and memory_used is not None
            ):
                memory_usage = round(
                    memory_used / memory_total * 100,
                    2
                )

            metrics.update({
                "gpu_metrics_available": True,
                "gpu_name": gpu_name,
                "driver_version": driver_version,
                "gpu_usage": gpu_usage,
                "gpu_memory_total_mib": memory_total,
                "gpu_memory_used_mib": memory_used,
                "gpu_memory_usage": memory_usage,
                "gpu_temperature": temperature
            })

        except subprocess.TimeoutExpired:

            metrics["gpu_error"] = (
                "GPU monitoring timed out"
            )

        except (
            subprocess.CalledProcessError,
            OSError,
            ValueError
        ):

            metrics["gpu_error"] = (
                "Unable to collect GPU metrics"
            )

        return metrics

    # ======================================
    # Combined Resource Snapshot
    # ======================================

    def get_all_metrics(self):

        return {
            **self.get_cpu_metrics(),
            **self.get_memory_metrics(),
            **self.get_gpu_metrics(),

            "collected_at": datetime.now(
                timezone.utc
            ).isoformat()
        }


# ======================================
# Independent Module Test
# ======================================

if __name__ == "__main__":

    import json

    monitor = ResourceMonitor()

    metrics = monitor.get_all_metrics()

    print(
        json.dumps(
            metrics,
            indent=4,
            ensure_ascii=False
        )
    )
