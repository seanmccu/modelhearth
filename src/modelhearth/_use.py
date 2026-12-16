"""Which local model is in use: [model] use in the user's config.toml, written by modelhearth use (_userconfig.py)."""

from __future__ import annotations

from pathlib import Path

from . import _userconfig
from ._errors import SettingsError
from ._settings import Settings


def check(settings: Settings, name: str) -> None:
    """SettingsError when the model isn't a local one in the list."""
    local = [m.name for m in settings.litellm.models if not m.cloud]
    if name not in local:
        raise SettingsError([f"{name} isn't a local model in {settings.litellm.models_file} "
                             f"({'it has ' + ', '.join(local) if local else 'it has none'})"])


def write(config: Path, name: str) -> None:
    """Sets [model] use in the user's config.toml, which is made when it isn't there."""
    _userconfig.write(config, "model", "use", name,
                      "modelhearth setup, modelhearth restart model and modelhearth restart litellm")
