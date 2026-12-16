"""Reading the settings, in two layers:

1. the package's defaults, defaults/config.toml: what works for anyone, and the pins (the only layer that sets them);
2. the user's config.toml on top: the file --config or <TOOL>_CONFIG names, else config.toml in the tool's home folder
   (~/.<tool>, or the folder <TOOL>_HOME names) when there is one.

Settings are TOML tables, merged one key at a time: a key the user's file sets replaces the default's, a list
included. A setting is named by its path, ("vllm", "port") or "vllm.port".
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._errors import SettingsError

CONFIG_NAME = "config.toml"
# Pins stay in the package's defaults, where Renovate and CI check them: the user's file can't change
# a setting whose last name is one of these
PINNED = re.compile(r"image|tag|image_tag|image_repo|repo|version|commit|\w*sha256")
_BARE = re.compile(r"[A-Za-z0-9_-]+")

Key = tuple[str, ...]


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


def key_of(path: str | Key) -> Key:
    """("vllm", "port") from "vllm.port"; a tuple is taken as it is (for a name with a dot, like a model's)."""
    return tuple(path.split(".")) if isinstance(path, str) else path


def dotted(key: Key) -> str:
    """The name as TOML writes it: vllm.port, gateway.limits."cloud/glm-5.3".context"""
    return ".".join(k if _BARE.fullmatch(k) else json.dumps(k) for k in key)


def is_pin(key: Key) -> bool:
    return bool(key) and bool(PINNED.fullmatch(key[-1]))


def flatten(table: Mapping[str, Any], parent: Key = ()) -> dict[Key, Any]:
    """{("vllm", "port"): 8000, ...}: every value that isn't a table, by its path."""
    found: dict[Key, Any] = {}
    for name, value in table.items():
        if isinstance(value, dict):
            found.update(flatten(value, (*parent, name)))
        else:
            found[(*parent, name)] = value
    return found


def read(path: Path) -> dict[Key, Any]:
    try:
        return flatten(tomllib.loads(path.read_text(encoding="utf-8")))
    except OSError as e:
        raise SettingsError([f"can't read {path}: {e.strerror or e}"]) from e
    except tomllib.TOMLDecodeError as e:
        raise SettingsError([f"{path} is not TOML: {e}"]) from e


def find_config(explicit: Path | None, env_var: str, home: Path,
                environ: Mapping[str, str] = os.environ) -> Path | None:
    """The user's config.toml: the file given (--config), else the one env_var names, else config.toml in the home
    folder when there is one, else None (the defaults alone). A file that's named must be there, so a typo doesn't
    quietly leave every setting at its default."""
    if explicit is not None:
        if not explicit.is_file():
            raise SettingsError([f"{explicit} does not exist"])
        return explicit.resolve()
    named = environ.get(env_var)
    if named:
        path = Path(named)
        if not path.is_file():
            raise SettingsError([f"{env_var} names {path}, which does not exist"])
        return path.resolve()
    path = home / CONFIG_NAME
    return path.resolve() if path.is_file() else None


def nested(values: Mapping[Key, Any]) -> dict[str, Any]:
    """The tables flatten() took apart: {"vllm": {"port": 8000}, ...}."""
    tables: dict[str, Any] = {}
    for (*parents, name), value in values.items():
        table = tables
        for parent in parents:
            table = table.setdefault(parent, {})
        table[name] = value
    return tables


@dataclass(frozen=True)
class Loaded:
    defaults: Path                   # the package's defaults
    config: Path | None              # the user's config.toml read on top, if any
    values: dict[Key, Any]           # both, the user's winning
    personal: frozenset[Key]         # the settings the user's file sets


def load(defaults: Path, config: Path | None) -> Loaded:
    """The defaults with the user's config.toml on top. A pin there is refused."""
    values = read(defaults)
    personal = read(config) if config else {}
    pins = sorted(k for k in personal if is_pin(k))
    if pins:
        raise SettingsError([f"{config} sets {dotted(k)}: pins stay in {defaults}" for k in pins])
    return Loaded(defaults, config, {**values, **personal}, frozenset(personal))


class Values:
    """Typed reads of the settings, collecting every problem so they can all be reported at once."""

    def __init__(self, values: Mapping[Key, Any], source: Path | str = CONFIG_NAME) -> None:
        self.values = dict(values)
        self.source = str(source)
        self.problems: list[str] = []
        self.used: set[Key] = set()           # the settings read so far

    def problem(self, text: str) -> None:
        self.problems.append(text)

    def check(self) -> None:
        """Raises SettingsError with every problem found so far."""
        if self.problems:
            raise SettingsError(self.problems)

    def _get(self, path: str | Key) -> tuple[Any, str]:
        """The value and the name to show for it."""
        key = key_of(path)
        self.used.add(key)
        return self.values.get(key, MISSING), dotted(key)

    def children(self, path: str | Key) -> tuple[str, ...]:
        """The names in a table, like the client keys in keys, in order."""
        key = key_of(path)
        names: dict[str, None] = {}
        for k in self.values:
            if len(k) > len(key) and k[:len(key)] == key:
                names[k[len(key)]] = None
        return tuple(names)

    def unused(self, keys: frozenset[Key], where: Path | str) -> None:
        """A problem for each of keys nothing has read: a misspelt name in the user's file would otherwise leave the
        setting at its default without a word."""
        for key in sorted(keys - self.used):
            self.problem(f"{where} sets {dotted(key)}, which isn't one of these settings (or isn't used with them)")

    def has(self, path: str | Key) -> bool:
        value, _ = self._get(path)
        if value is MISSING:
            return False
        return bool(value.strip()) if isinstance(value, str) else bool(value) or value == 0

    def text(self, path: str | Key, *, required: bool = True, default: str = "") -> str:
        value, name = self._get(path)
        if value is MISSING:
            if required:
                self.problem(f"{self.source} has no {name}")
            return default
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if not isinstance(value, str):
            self.problem(f"{name} must be text, in quotes")
            return default
        if required and not value.strip():
            self.problem(f"{name} is empty")
        return value or default

    def words(self, path: str | Key, *, required: bool = False) -> tuple[str, ...]:
        """A list of text."""
        value, name = self._get(path)
        if value is MISSING:
            if required:
                self.problem(f"{self.source} has no {name}")
            return ()
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            self.problem(f'{name} must be a list of text, like ["a", "b"]')
            return ()
        found = tuple(item.strip() for item in value if item.strip())
        if required and not found:
            self.problem(f"{name} is empty")
        return found

    def match(self, path: str | Key, pattern: str, what: str, *, required: bool = True) -> str:
        value = self.text(path, required=required)
        if value and not re.fullmatch(pattern, value):
            self.problem(f"{dotted(key_of(path))}: '{value}' is not {what}")
        return value

    def optional_integer(self, path: str | Key, *, minimum: int = 1, maximum: int | None = None) -> int | None:
        """None when the setting is missing or "" (empty)."""
        value, name = self._get(path)
        return self._integer(value, name, minimum, maximum)

    def _integer(self, value: Any, name: str, minimum: int, maximum: int | None) -> int | None:
        if value is MISSING or value == "":
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum or (
                maximum is not None and value > maximum):
            upper = f" and at most {maximum}" if maximum is not None else ""
            self.problem(f"{name} must be a whole number of at least {minimum}{upper}, not '{value}'")
            return None
        return value

    def integer(self, path: str | Key, *, minimum: int = 1, maximum: int | None = None) -> int:
        """A required whole number (0 when it is missing or wrong: check() then fails)."""
        value, name = self._get(path)
        if value is MISSING:
            self.problem(f"{self.source} has no {name}")
            return 0
        if value == "":
            self.problem(f"{name} is empty")
            return 0
        return self._integer(value, name, minimum, maximum) or 0

    def port(self, path: str | Key) -> int:
        return self.integer(path, minimum=1, maximum=65535)

    def optional_port(self, path: str | Key) -> int | None:
        return self.optional_integer(path, minimum=1, maximum=65535)

    def number(self, path: str | Key) -> float:
        """A required number above 0, like 2 or 0.5 (0 when it is missing or wrong: check() then fails)."""
        value, name = self._get(path)
        if value is MISSING:
            self.problem(f"{self.source} has no {name}")
            return 0.0
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            self.problem(f"{name} must be a number above 0, not '{value}'")
            return 0.0
        return float(value)

    def choice(self, path: str | Key, options: tuple[str, ...], *, required: bool = True, default: str = "") -> str:
        value = self.text(path, required=required, default=default)
        if value and value not in options:
            self.problem(f"{dotted(key_of(path))} must be one of {', '.join(options)}, not '{value}'")
        return value
