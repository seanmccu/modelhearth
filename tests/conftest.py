"""Shared fixtures: the package's defaults, a user's config.toml, and fakes for programs and HTTP."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from modelhearth._config import Key, read
from modelhearth._http import Response
from modelhearth._runner import Completed
from modelhearth._settings import DEFAULTS

# DEFAULTS is the package's own: src/modelhearth/defaults/config.toml.
# A folder like a user's home folder: its config.toml (MINE) is read on top of DEFAULTS by the tests that need more
# than the defaults, and its models.toml replaces the defaults' model list
SETTINGS = Path(__file__).resolve().parent / "settings"
MINE = SETTINGS / "config.toml"


@pytest.fixture(autouse=True)
def home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The PC running the tests may have its own settings: no MODELHEARTH_* variable, and an empty home folder, so its
    ~/.modelhearth/config.toml is never read. The tests use only DEFAULTS and MINE, unless they say otherwise."""
    for name in list(os.environ):
        if name.startswith("MODELHEARTH_"):
            monkeypatch.delenv(name)
    folder = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("MODELHEARTH_HOME", str(folder))
    return folder


class FakeRunner:
    """Records each command; answers from `replies` (first matching prefix wins), else exit 0 with no output."""

    def __init__(self, replies: Mapping[tuple[str, ...], Completed] | None = None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.replies = dict(replies or {})

    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = None, env: Mapping[str, str] | None = None,
            cwd: Path | None = None) -> Completed:
        self.calls.append(tuple(args))
        for prefix, reply in self.replies.items():
            if tuple(args[:len(prefix)]) == prefix:
                return reply
        return Completed(tuple(args), 0, "", "")

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        self.calls.append(tuple(args))
        return 0


class FakeHttp:
    """Records each request; `handler(method, url, json)` returns (status, body)."""

    def __init__(self, handler: Callable[[str, str, Any], tuple[int, Any]] | None = None) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.handler = handler or (lambda method, url, body: (200, {}))

    def request(self, method: str, url: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30) -> Response:
        self.calls.append((method, url, json))
        status, body = self.handler(method, url, json)
        raw = body if isinstance(body, bytes) else _dumps(body)
        return Response(status, raw)


def _dumps(body: Any) -> bytes:
    return json.dumps(body).encode()


@pytest.fixture
def config_values() -> dict[Key, Any]:
    """DEFAULTS' values, with MINE's on top."""
    return {**read(DEFAULTS), **read(MINE)}
