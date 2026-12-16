"""Writes one setting to the user's config.toml: [model] use for modelhearth use, [openwebui] enabled for modelhearth
setup. The rest of the file, comments included, stays as it is."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

from ._errors import SettingsError
from ._models import MODELS_NAME

_ANY_TABLE = re.compile(r"(?m)^[ \t]*\[")
NEW_FILE = """\
# Your settings, read on top of the defaults (defaults/config.toml in the modelhearth package; its comments describe
# each one). Made by modelhearth.
"""


def check_list(config: Path, models_file: Path | None, command: str) -> None:
    """SettingsError when making the user's config.toml would put another model list in use: one beside it that isn't
    read yet, because there is no config.toml. command: what would make it, for the message."""
    beside = config.parent / MODELS_NAME
    if not config.is_file() and beside.is_file() and beside != models_file:
        raise SettingsError([f"{beside} isn't in use, since there's no {config.name} beside it, and {command} "
                             f"would make one: rename {beside.name}, or make an empty {config.name} to use that list"])


def line(key: str, value: str | bool) -> str:
    """The setting as a line of TOML."""
    return f"{key} = {json.dumps(value)}"


def with_setting(text: str, table: str, key: str, value: str | bool) -> str | None:
    """config.toml's text with [table] key set to the value; None when that can't be done without changing
    something else."""
    before = tomllib.loads(text)
    header = re.search(rf"(?m)^[ \t]*\[[ \t]*{re.escape(table)}[ \t]*\][ \t]*(#.*)?$", text)
    if header is None:
        gap = "" if not text.strip() else "\n" if text.endswith("\n") else "\n\n"
        new = f"{text}{gap}[{table}]\n{line(key, value)}\n"
    else:
        following = _ANY_TABLE.search(text, header.end())
        end = following.start() if following else len(text)
        body = text[header.end():end]
        there = re.compile(rf"(?m)^([ \t]*{re.escape(key)}[ \t]*=[ \t]*)(\"[^\"\n]*\"|'[^'\n]*'|true|false)")
        new_body, changed = there.subn(lambda m: m[1] + json.dumps(value), body, count=1)
        new = text[:header.end()] + (new_body if changed else f"\n{line(key, value)}{body}") + text[end:]
    # Nothing else may have changed, whatever the file looked like
    want: dict[str, Any] = {**before, table: {**before.get(table, {}), key: value}} \
        if isinstance(before.get(table, {}), dict) else {}
    try:
        return new if tomllib.loads(new) == want else None
    except tomllib.TOMLDecodeError:
        return None


def write(config: Path, table: str, key: str, value: str | bool, then: str) -> None:
    """Sets [table] key in the user's config.toml, which is made when it isn't there. then: what to run after setting
    it by hand, for the error when the file can't be changed safely."""
    raw = config.read_bytes().decode("utf-8") if config.is_file() else NEW_FILE
    crlf = "\r\n" in raw
    text = with_setting(raw.replace("\r\n", "\n"), table, key, value)
    if text is None:
        raise SettingsError([f"can't change {config} safely: set {line(key, value)} under [{table}] in it, then "
                             f"{then}"])
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
