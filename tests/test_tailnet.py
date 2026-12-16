"""The tailnet share (Tailscale serve)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from conftest import MINE, FakeRunner

from modelhearth import _tailnet
from modelhearth._errors import ModelhearthError, NotRunning
from modelhearth._runner import Completed
from modelhearth._settings import load_settings

SETTINGS = load_settings(MINE, environ={})   # at import, before conftest clears the environment

SERVE_STATUS = {
    "TCP": {"4000": {"HTTP": True}, "8443": {"HTTPS": True}, "8444": {"HTTPS": True}},
    "Web": {
        "pc.tail1.ts.net:4000": {"Handlers": {"/v1/": {"Proxy": "http://127.0.0.1:4000/v1/"}}},
        "pc.tail1.ts.net:8443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}},
        "pc.tail1.ts.net:8444": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8100"}}},
    },
}


def test_shares_are_marked_ours() -> None:
    shares = _tailnet.parse_shares(json.dumps(SERVE_STATUS), SETTINGS)
    assert [(s.url, s.target, s.ours) for s in shares] == [
        ("http://pc.tail1.ts.net:4000/v1/", "http://127.0.0.1:4000/v1/", True),
        ("https://pc.tail1.ts.net:8443/", "http://127.0.0.1:3000", False),
        ("https://pc.tail1.ts.net:8444/", "http://127.0.0.1:8100", False),
    ]
    assert _tailnet.parse_shares("not json", SETTINGS) == []


def test_share_and_unshare(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_tailnet, "tailscale_exe", lambda: "tailscale")
    runner = FakeRunner({("tailscale", "serve", "status"): Completed((), 0, json.dumps(SERVE_STATUS), "")})
    ours = _tailnet.share(runner, SETTINGS)
    assert ("tailscale", "serve", "--bg", "--http=4000", "--set-path=/v1/", "http://127.0.0.1:4000/v1/") in runner.calls
    assert [s.url for s in ours] == ["http://pc.tail1.ts.net:4000/v1/"]
    _tailnet.unshare(runner, SETTINGS)
    assert ("tailscale", "serve", "--http=4000", "off") in runner.calls
    assert len([c for c in runner.calls if "off" in c]) == 1   # other projects' shares stay


def test_tailscale_failing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_tailnet, "tailscale_exe", lambda: "tailscale")
    down = FakeRunner({("tailscale", "serve", "status"): Completed((), 1, "", "not running")})
    with pytest.raises(NotRunning, match="is Tailscale running"):
        _tailnet.shares(down, SETTINGS)
    refused = FakeRunner({("tailscale", "serve", "--bg"): Completed((), 1, "", "not signed in")})
    with pytest.raises(ModelhearthError, match="tailscale serve failed"):
        _tailnet.share(refused, SETTINGS)
    mine = tmp_path / "config.toml"
    mine.write_text('[tailnet]\nlitellm_http_port = ""\n', encoding="utf-8")
    nothing = load_settings(mine)
    with pytest.raises(ModelhearthError, match="nothing to share"):
        _tailnet.share(FakeRunner(), nothing)
    assert _tailnet.parse_shares("[]", SETTINGS) == []


def test_without_tailscale(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(NotRunning, match="Install Tailscale"):
        _tailnet.tailscale_exe()
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/tailscale")
    assert _tailnet.tailscale_exe() == "/usr/bin/tailscale"
