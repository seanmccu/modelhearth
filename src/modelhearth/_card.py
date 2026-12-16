"""This computer's graphics card, as nvidia-smi describes it. It is asked on the computer itself, not where Docker runs,
so it can be looked at before anything is installed."""

from __future__ import annotations

from dataclasses import dataclass

from ._errors import CommandFailed, NotRunning
from ._runner import Runner


@dataclass(frozen=True)
class Card:
    name: str
    driver: str                # like 610.88
    memory_mib: int
    compute: float | None      # its compute capability, like 12.0; None: a driver too old to say

    @property
    def driver_major(self) -> int:
        major = self.driver.partition(".")[0]
        return int(major) if major.isdigit() else 0

    def __str__(self) -> str:
        return f"{self.name}, {self.memory_mib / 1024:.0f} GB, driver {self.driver}"


def this_card(runner: Runner, platform: str) -> Card | None:
    """The first NVIDIA card, or None when there is none or its driver isn't installed."""
    if platform == "darwin":
        return None
    for extra in (["compute_cap"], []):
        fields = ["driver_version", "memory.total", *extra, "name"]
        try:
            done = runner.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                              check=False, timeout=30)
        except (OSError, CommandFailed, NotRunning):
            return None
        lines = done.stdout.strip().splitlines()
        values = [v.strip() for v in lines[0].split(",", len(fields) - 1)] if done.ok and lines else []
        if len(values) == len(fields):
            memory = int(values[1]) if values[1].isdigit() else 0
            return Card(values[-1], values[0], memory, _number(values[2]) if extra else None)
    return None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None
