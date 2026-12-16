"""Which local model is in use: [model] use in the user's config.toml, written by modelhearth use. The rest of the file,
comments included, stays as it is."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import _config
from ._errors import SettingsError
from ._models import MODELS_NAME
from ._settings import ENV_PREFIX, Settings

_TABLE = re.compile(r"(?m)^[ \t]*\[[ \t]*model[ \t]*\][ \t]*(#.*)?$")
_ANY_TABLE = re.compile(r"(?m)^[ \t]*\[")
_USE = re.compile(r"(?m)^([ \t]*use[ \t]*=[ \t]*)(\"[^\"\n]*\"|'[^'\n]*')")
NEW_FILE = """\
# Your settings, read on top of the defaults (defaults/config.toml in the modelhearth package; its comments describe
# each one). Made by modelhearth use.
"""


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


def check_list(config: Path, models_file: Path | None) -> None:
    """SettingsError when making the user's config.toml would put another model list in use: one beside it that isn't
    read yet, because there is no config.toml."""
    beside = config.parent / MODELS_NAME
    if not config.is_file() and beside.is_file() and beside != models_file:
        raise SettingsError([f"{beside} isn't in use, since there's no {config.name} beside it, and modelhearth use "
                             f"would make one: rename {beside.name}, or make an empty {config.name} to use that list"])


def with_use(text: str, name: str) -> str | None:
    """config.toml's text with [model] use set to the name; None when that can't be done without changing
    something else."""
    before = tomllib.loads(text)
    line = f'use = "{name}"'
    table = _TABLE.search(text)
    if table is None:
        gap = "" if not text.strip() else "\n" if text.endswith("\n") else "\n\n"
        new = f"{text}{gap}[model]\n{line}\n"
    else:
        following = _ANY_TABLE.search(text, table.end())
        end = following.start() if following else len(text)
        body = text[table.end():end]
        new_body, changed = _USE.subn(lambda m: f'{m[1]}"{name}"', body, count=1)
        new = text[:table.end()] + (new_body if changed else f"\n{line}{body}") + text[end:]
    # Nothing else may have changed, whatever the file looked like
    want: dict[str, Any] = {**before, "model": {**before.get("model", {}), "use": name}} \
        if isinstance(before.get("model", {}), dict) else {}
    try:
        return new if tomllib.loads(new) == want else None
    except tomllib.TOMLDecodeError:
        return None


def write(config: Path, name: str) -> None:
    """Sets [model] use in the user's config.toml, which is made when it isn't there."""
    raw = config.read_bytes().decode("utf-8") if config.is_file() else NEW_FILE
    crlf = "\r\n" in raw
    text = with_use(raw.replace("\r\n", "\n"), name)
    if text is None:
        raise SettingsError([f'can\'t change {config} safely: set use = "{name}" under [model] in it, then modelhearth '
                             f"setup, modelhearth restart model and modelhearth restart litellm"])
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
