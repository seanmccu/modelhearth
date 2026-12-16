"""Changes the user's config.toml: [model] use, and the [keys.<name>] tables. The rest of the file, comments included,
stays as it is. A file that can't be changed that way is left alone, with an error that says what to do by hand."""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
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
    return new if _loads(new) == want else None


def _loads(text: str) -> dict[str, Any] | None:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None


@dataclass(frozen=True)
class Change:
    """A new text for the user's config.toml, not written yet."""

    config: Path
    text: str
    crlf: bool               # the file has Windows line endings

    def save(self) -> None:
        self.config.parent.mkdir(parents=True, exist_ok=True)
        self.config.write_bytes((self.text.replace("\n", "\r\n") if self.crlf else self.text).encode("utf-8"))


def _read(config: Path) -> tuple[str, bool]:
    """config.toml's text (a new one's when it isn't there), and whether it has Windows line endings."""
    raw = config.read_bytes().decode("utf-8") if config.is_file() else NEW_FILE
    return raw.replace("\r\n", "\n"), "\r\n" in raw


def setting(config: Path, table: str, key: str, value: str | bool, then: str) -> Change:
    """The user's config.toml with [table] key set. then: what to run after setting it by hand, for the error when the
    file can't be changed safely."""
    before, crlf = _read(config)
    text = with_setting(before, table, key, value)
    if text is None:
        raise SettingsError([f"can't change {config} safely: set {line(key, value)} under [{table}] in it, then "
                             f"{then}"])
    return Change(config, text, crlf)


def write(config: Path, table: str, key: str, value: str | bool, then: str) -> None:
    """Sets [table] key in the user's config.toml, which is made when it isn't there."""
    setting(config, table, key, value, then).save()


def with_table(config: Path, table: str, values: Mapping[str, Any]) -> Change:
    """The user's config.toml with a new table at its end, like keys.myapp. values: text, numbers and lists of text."""
    before, crlf = _read(config)
    new = "\n".join([f"[{table}]", *(f"{key} = {json.dumps(value)}" for key, value in values.items())]) + "\n"
    text = before.rstrip("\n") + ("\n\n" if before.strip() else "") + new
    group, _, name = table.partition(".")
    want = tomllib.loads(before)
    want[group] = {**want.get(group, {}), name: dict(values)}
    if _loads(text) != want:
        raise SettingsError([f"can't add [{table}] to {config} safely: add it by hand, with "
                             f"{' and '.join(new.splitlines()[1:])}, then run modelhearth start litellm"])
    return Change(config, text, crlf)


def without_table(config: Path, table: str) -> Change:
    """The user's config.toml without a table. The comments around it stay: they may be about more than this table."""
    before, crlf = _read(config)
    group, _, name = table.partition(".")
    want = tomllib.loads(before)
    want[group] = {k: v for k, v in want.get(group, {}).items() if k != name}
    if not want[group]:
        del want[group]
    header = re.search(rf"(?m)^[ \t]*\[[ \t]*{re.escape(table)}[ \t]*\][ \t]*(#.*)?$", before)
    text = before
    if header is not None:
        following = _ANY_TABLE.search(before, header.end())
        end = following.start() if following else len(before)
        body = before[header.end():end].splitlines(keepends=True)[1:]
        # The blank and comment lines at its end belong to what follows
        last = len(body)
        while last and (not body[last - 1].strip() or body[last - 1].lstrip().startswith("#")):
            last -= 1
        text = before[:header.start()] + "".join(body[last:]).lstrip("\n") + before[end:]
    if _loads(text) != want:
        raise SettingsError([f"can't take [{table}] out of {config} safely. Remove it by hand, then run "
                             f"modelhearth key remove {name} again to revoke the key"])
    return Change(config, text.rstrip("\n") + "\n", crlf)
