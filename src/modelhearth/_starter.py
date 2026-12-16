"""Starter settings for a stack with cloud models only: the config.toml and models.toml that modelhearth
setup --models cloud writes, so a first setup needs no hand-written files. A file that's already there stays, apart
from the setting that says which local model is in use."""

from __future__ import annotations

import tempfile
import tomllib
from pathlib import Path

from . import _userconfig
from ._errors import SettingsError
from ._models import MODELS_NAME
from ._settings import load_settings

# Two OpenRouter models: a cheap one for everyday work and a stronger one for reviews and plans. The privacy and
# provider filters go on every cloud model in code (_models.py), so they aren't written here.
STARTER_MODELS = """\
# Your model list, written by modelhearth setup --models cloud. The default one, defaults/models.toml in the modelhearth
# package, describes each field.
# Cloud models only: there is no model with an engine, so modelhearth leaves the GPU out.
# Add a model here, then name it in the models of the keys that should use it ([keys.<name>] in config.toml) and run:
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
# Each app that uses the models needs a key of its own. With LiteLLM running, modelhearth key add NAME makes one, saves
# what it may use here, and prints it.
"""


def switch_to_cloud(config: Path, defaults: Path) -> list[str]:
    """Makes the user's settings a stack with cloud models only, and returns what it did, in lines: nothing when they
    are one already. It writes the files that are missing, config (the user's config.toml) and models.toml beside it,
    and takes the local model out of use. SettingsError, and nothing written, when a file that's there would need
    another change: that is the user's to make."""
    models = config.parent / MODELS_NAME
    there, listed = config.is_file(), models.is_file()
    text = config.read_text(encoding="utf-8-sig") if there else STARTER_CONFIG
    try:
        used = tomllib.loads(text).get("model", {}).get("use") if there else ""
    except (tomllib.TOMLDecodeError, AttributeError) as e:
        raise SettingsError([f"{config}: {e}"]) from e
    change = _userconfig.setting(config, "model", "use", "", "modelhearth setup --models cloud again") if used else None
    # Tried out in another folder first, so that nothing is written unless it works
    with tempfile.TemporaryDirectory() as folder:
        trial = Path(folder).resolve()
        (trial / config.name).write_text(change.text if change else text, encoding="utf-8")
        (trial / MODELS_NAME).write_text(models.read_text(encoding="utf-8-sig") if listed else STARTER_MODELS,
                                         encoding="utf-8")
        try:
            settings = load_settings(trial / config.name, defaults=defaults, environ={})
            local = [m.name for m in settings.litellm.models if not m.cloud]
            problems = [f"{models} has {', '.join(local)}: take the local models out of it, or rename it to get a new "
                        "list with cloud models"] if local else []
        except SettingsError as e:
            text = str(e) if listed else str(e).replace(str(trial / MODELS_NAME), "the new list with cloud models")
            problems = text.replace(str(trial), str(config.parent)).splitlines()
    if problems:
        raise SettingsError([*problems, "Nothing was written. Change that, then run modelhearth setup --models cloud "
                             "again"])
    done = []
    config.parent.mkdir(parents=True, exist_ok=True)
    if not listed:
        models.write_text(STARTER_MODELS, encoding="utf-8", newline="\n")
        done.append(f"wrote {models}")
    if not there:
        config.write_text(STARTER_CONFIG, encoding="utf-8", newline="\n")
        done.append(f"wrote {config}")
    if change:
        change.save()
        done.append(f'{used} isn\'t in use any more (use = "" under [model] in {config})')
    return done
