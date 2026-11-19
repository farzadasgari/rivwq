from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

MEMINFO = Path("/proc/meminfo")
MEM_AVAILABLE = "MemAvailable:"
BYTES_PER_KIB = 1024
BYTES_PER_GIB = 1024**3


class MemoryReadError(RuntimeError):
    pass


def read_mem_available(path: Path = MEMINFO) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(MEM_AVAILABLE):
            return int(line.split()[1]) * BYTES_PER_KIB
    raise MemoryReadError(f"{path} has no {MEM_AVAILABLE} line")


def gib(value: float) -> float:
    return round(value / BYTES_PER_GIB, 3)


@dataclass(frozen=True)
class MemoryGuard:
    min_available_bytes: int
    reader: Callable[[], int] = field(default=read_mem_available)

    def describe(self) -> dict:
        return {"min_available_gib": gib(self.min_available_bytes), "source": MEM_AVAILABLE}


def memory_guard(settings: dict, reader: Callable[[], int] | None = None) -> MemoryGuard:
    limit = int(float(settings["memory_guard"]["min_available_gib"]) * BYTES_PER_GIB)
    return MemoryGuard(limit, reader or read_mem_available)
