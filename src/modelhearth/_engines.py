"""Which engine runs the local model in use."""

from __future__ import annotations

from ._engine import Engine
from ._settings import Settings
from ._vllm import VllmEngine


def engine_for(settings: Settings) -> Engine | None:
    """The local model in use with its engine; None for a cloud-only stack."""
    local = settings.local_model
    return VllmEngine(settings, local) if local else None
