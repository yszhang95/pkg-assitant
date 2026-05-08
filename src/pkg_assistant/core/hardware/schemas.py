from __future__ import annotations

from pydantic import BaseModel, Field


class GPUInfo(BaseModel):
    index: int
    name: str
    total_memory_gb: float
    free_memory_gb: float
    driver_version: str | None = None


class HardwareInfo(BaseModel):
    cpu_count_logical: int
    cpu_count_physical: int
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[GPUInfo] = Field(default_factory=list)
    platform: str
    python_version: str

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpus)

    @property
    def total_vram_gb(self) -> float:
        return sum(g.total_memory_gb for g in self.gpus)
