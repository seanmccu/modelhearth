"""What the local AI stack's commands return."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ._settings import Part

# off: not used (a cloud-only stack, or one on a Mac, has no local model)
PartState = Literal["running", "starting", "stopped", "missing", "off"]


@dataclass(frozen=True)
class PartStatus:
    part: Part
    state: PartState
    url: str | None          # where clients on this computer reach it
    detail: str              # like "model loading (3 min)" or "pinned digest"


@dataclass(frozen=True)
class Share:
    url: str                 # http://<pc>.<tailnet>.ts.net:4000/v1/
    target: str              # http://127.0.0.1:4000/v1/
    ours: bool               # False: another project's share, left alone


@dataclass(frozen=True)
class ModelStatus:
    """A local model in the model list."""

    name: str
    title: str
    engine: str              # like vLLM
    context: int
    in_use: bool
    downloaded: bool | None  # None: Docker doesn't answer, so it can't tell
    engine_here: bool | None


@dataclass(frozen=True)
class KeyStatus:
    name: str
    models: tuple[str, ...]
    budget: float | None     # USD a month; None: config.toml has no table for it any more, but the key still works
    made: bool
    spent: float | None      # this month, when LiteLLM runs


@dataclass(frozen=True)
class NewKey:
    """What an app needs to use the models."""

    name: str
    key: str
    url: str                 # as apps on this computer reach LiteLLM
    models: tuple[str, ...]


@dataclass(frozen=True)
class BenchResult:
    decode_tok_s: list[float] = field(default_factory=list)          # one request at a time
    at_once_tok_s: dict[int, float] = field(default_factory=dict)    # by requests at once: their total
    prefill_tok_s: float | None = None
    cache: dict[str, Any] = field(default_factory=dict)  # the engine's own counters
    vram_mib: int | None = None
    report_path: Path | None = None
