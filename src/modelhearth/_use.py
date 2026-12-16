"""Which local model is in use: [model] use in the user's config.toml, written by modelhearth use (_userconfig.py)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from . import _config, _userconfig
from ._errors import SettingsError
from ._settings import ENV_PREFIX, Settings


def check(settings: Settings, name: str, environ: Mapping[str, str]) -> None:
    """SettingsError when the model can't be put in use: not a local one in the list, or an environment variable sets
    another."""
    local = [m.name for m in settings.litellm.models if not m.cloud]
    if name not in local:
        raise SettingsError([f"{name} isn't a local model in {settings.litellm.models_file} "
                             f"({'it has ' + ', '.join(local) if local else 'it has none'})"])
    variable = _config.env_name(ENV_PREFIX, ("model", "use"))
    if environ.get(variable, name) != name:
        raise SettingsError([f"the environment variable {variable} is {environ[variable]}, which wins over "
                             "config.toml: unset it first"])


def write(config: Path, name: str) -> None:
    """Sets [model] use in the user's config.toml, which is made when it isn't there."""
    _userconfig.write(config, "model", "use", name,
                      "modelhearth setup, modelhearth restart model and modelhearth restart litellm")
