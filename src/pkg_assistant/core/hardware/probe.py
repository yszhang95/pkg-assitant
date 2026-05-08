from __future__ import annotations

import platform
import sys

import psutil

from .schemas import GPUInfo, HardwareInfo


def _probe_gpus() -> list[GPUInfo]:
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return []

    try:
        pynvml.nvmlInit()
    except Exception:
        return []

    gpus: list[GPUInfo] = []
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpus.append(
                GPUInfo(
                    index=i,
                    name=name,
                    total_memory_gb=mem.total / 1024**3,
                    free_memory_gb=mem.free / 1024**3,
                    driver_version=driver,
                )
            )
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return gpus


def probe_hardware() -> HardwareInfo:
    vmem = psutil.virtual_memory()
    return HardwareInfo(
        cpu_count_logical=psutil.cpu_count(logical=True) or 1,
        cpu_count_physical=psutil.cpu_count(logical=False) or 1,
        ram_total_gb=vmem.total / 1024**3,
        ram_available_gb=vmem.available / 1024**3,
        gpus=_probe_gpus(),
        platform=platform.platform(),
        python_version=sys.version.split()[0],
    )
