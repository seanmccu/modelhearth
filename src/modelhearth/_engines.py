"""Which engine runs the local model in use."""

from __future__ import annotations

from ._basalt import BasaltEngine
from ._engine import Engine
from ._settings import Settings
from ._vllm import VllmEngine


def engine_for(settings: Settings) -> Engine | None:
    """The local model in use with its engine; None for a cloud-only stack."""
    local = settings.local_model
    if local is None:
        return None
    return BasaltEngine(settings, local) if local.basalt else VllmEngine(settings, local)
