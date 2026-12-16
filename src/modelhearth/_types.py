"""What the local AI stack's commands return."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ._settings import Part

# off: not used (a cloud-only stack has no local model, and Open WebUI can be turned off)
PartState = Literal["running", "starting", "stopped", "missing", "off"]


@dataclass(frozen=True)
class PartStatus:
    part: Part
    state: PartState
    url: str | None          # where clients on this computer reach it
    detail: str              # like "model loading (3 min)" or "pinned digest"


@dataclass(frozen=True)
class Share:
    url: str                 # https://<pc>.<tailnet>.ts.net:8443/
    target: str              # http://127.0.0.1:3000
    ours: bool               # False: another project's share, left alone


@dataclass(frozen=True)
class PinResult:
    image: str
    tag: str
    digest: str
    verified: bool           # the cosign signature was checked
    changed: bool            # the defaults had a different digest


@dataclass(frozen=True)
class BenchResult:
    decode_tok_s: list[float] = field(default_factory=list)          # one request at a time
    at_once_tok_s: dict[int, float] = field(default_factory=dict)    # by requests at once: their total
    prefill_tok_s: float | None = None
    cache: dict[str, Any] = field(default_factory=dict)  # the engine's own counters
    vram_mib: int | None = None
    report_path: Path | None = None
