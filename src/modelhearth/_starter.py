"""Starter settings for a stack with cloud models only: the config.toml and models.toml that modelhearth
setup --models cloud writes, so a first setup needs no hand-written files. It never replaces a file that's already
there."""

from __future__ import annotations

from pathlib import Path

from ._errors import SettingsError
from ._models import MODELS_NAME

# Two OpenRouter models: a cheap one for everyday work and a stronger one for reviews and plans. The privacy and
# provider filters go on every cloud model in code (_models.py), so they aren't written here.
STARTER_MODELS = """\
# Your model list, written by modelhearth setup --models cloud. The default one, defaults/models.toml in the modelhearth
# package, describes each field.
# Cloud models only: there is no model with an engine, so modelhearth leaves the GPU out.
# Add a model here, then name it in a client key's models in config.toml ([litellm.keys.<name>]) and run:
# modelhearth restart litellm

[[model]]
name = "cloud/deepseek-v4.1-flash"
title = "DeepSeek V4.1 Flash"
openrouter = "deepseek/deepseek-v4.1-flash"
open_weights = true
context = 1000000
output = 32000

[[model]]
name = "cloud/glm-5.3"
title = "GLM 5.3"
openrouter = "z-ai/glm-5.3"
open_weights = true
context = 1000000
output = 32000
"""

STARTER_CONFIG = """\
# Your settings, read on top of the defaults (defaults/config.toml in the modelhearth package; its comments describe
# each one), written by modelhearth setup --models cloud.
#
# Each app that uses the models needs a key of its own. Take the # off these lines to make one (budget: USD per 30
# days), then run modelhearth start, and modelhearth key myapp prints it:
# [litellm.keys.myapp]
# budget = 10
# models = ["cloud/deepseek-v4.1-flash", "cloud/glm-5.3"]
"""


def write_starter(config: Path) -> list[Path]:
    """Writes config (the user's config.toml) and models.toml beside it for cloud models only, and returns what it
    wrote: nothing when both are there already (setup run again). SettingsError, and nothing written, when only one
    is."""
    files = {config: STARTER_CONFIG, config.parent / MODELS_NAME: STARTER_MODELS}
    there = [str(path) for path in files if path.exists()]
    if len(there) == len(files):
        return []
    if there:
        raise SettingsError([f"{there[0]} is already there, without the rest of the starter settings: add the cloud "
                             "models to it by hand (README.md, Cloud only). Nothing was written."])
    config.parent.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    return list(files)
