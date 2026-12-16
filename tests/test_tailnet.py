"""The tailnet share (Tailscale serve)."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from conftest import MINE, FakeHttp, FakeRunner

from modelhearth import _tailnet
from modelhearth._errors import ModelhearthError, NoTailscale
from modelhearth._report import Report
from modelhearth._runner import Completed
from modelhearth._settings import load_settings
from modelhearth._stack import Stack

SETTINGS = load_settings(MINE, environ={})   # at import, before conftest clears the environment

SERVE_STATUS: dict[str, Any] = {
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


NOTHING = json.dumps({"TCP": {}, "Web": {}})
SHARED = json.dumps(SERVE_STATUS)
OTHERS = json.dumps({**SERVE_STATUS, "Web": {k: v for k, v in SERVE_STATUS["Web"].items() if ":4000" not in k}})


class Tailscale(FakeRunner):
    """tailscale on: what it shares, and whether it takes a change."""

    def __init__(self, *, state: str = "Running", serve: str = NOTHING, refuses: str = "") -> None:
        super().__init__()
        self.state, self.serve, self.refuses = state, serve, refuses

    def run(self, args: Sequence[str], **kwargs: Any) -> Completed:
        args = tuple(args)
        self.calls.append(args)
        if args[1:] == ("status", "--json"):
            return Completed(args, 0, json.dumps({"BackendState": self.state}), "")
        if args[1:] == ("serve", "status", "--json"):
            return Completed(args, 0, self.serve, "")
        if self.refuses:
            return Completed(args, 1, "", self.refuses)
        self.serve = OTHERS if args[-1] == "off" else SHARED
        return Completed(args, 0, "", "")


@pytest.fixture(autouse=True)
def installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: name)


def texts(report: Report) -> list[str]:
    return [line.text for line in report.lines]


def test_share_and_unshare() -> None:
    runner, r = Tailscale(), Report()
    _tailnet.share(runner, SETTINGS, r)
    assert ("tailscale", "serve", "--bg", "--http=4000", "--set-path=/v1/", "http://127.0.0.1:4000/v1/") in runner.calls
    assert r.ok and texts(r)[0] == "shared on your tailnet: http://pc.tail1.ts.net:4000/v1"
    r = Report()
    _tailnet.unshare(runner, SETTINGS, r)
    assert ("tailscale", "serve", "--http=4000", "off") in runner.calls
    assert len([c for c in runner.calls if "off" in c]) == 1   # other projects' shares stay
    assert r.ok and texts(r) == ["stopped sharing http://pc.tail1.ts.net:4000/v1"]
    r = Report()
    _tailnet.unshare(runner, SETTINGS, r)   # again: nothing to stop
    assert r.ok and texts(r) == ["LiteLLM isn't shared"]
    assert len([c for c in runner.calls if "off" in c]) == 1


def test_a_share_that_stays_up_is_a_failure() -> None:
    """Tailscale refusing used to print nothing and exit 0, so a share could stay up unnoticed."""
    r = Report()
    _tailnet.unshare(Tailscale(serve=SHARED, refuses="access denied"), SETTINGS, r)
    assert not r.ok
    assert texts(r) == ["still shared: http://pc.tail1.ts.net:4000/v1 (Tailscale said: access denied)"]


# What Tailscale 1.106.6 says on Linux to a user who may not change shares
DENIED = """sending serve config: Access denied: serve config denied

Use 'sudo tailscale serve --bg --http=4000 --set-path=/v1/ http://127.0.0.1:4000/v1/'.
To not require root, use 'sudo tailscale set --operator=$USER' once.
"""


def test_linux_lets_only_root_share_until_told_otherwise() -> None:
    allow = r"Allow it once with: sudo tailscale set --operator=\$USER"
    with pytest.raises(ModelhearthError, match=allow) as e:
        _tailnet.share(Tailscale(refuses=DENIED), SETTINGS, Report())
    assert "sudo tailscale serve" not in str(e.value)
    r = Report()
    _tailnet.unshare(Tailscale(serve=SHARED, refuses=DENIED), SETTINGS, r)
    assert not r.ok and "sudo tailscale set --operator=$USER" in texts(r)[0]


def test_a_share_tailscale_does_not_list_is_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_tailnet, "shares", lambda runner, settings: [])
    r = Report()
    _tailnet.share(Tailscale(), SETTINGS, r)
    assert not r.ok


def test_share_says_when_litellm_is_not_running() -> None:
    warning = "LiteLLM isn't running, so nothing answers there yet: modelhearth start"
    for status, warnings in ((200, []), (503, [warning])):
        http = FakeHttp(lambda method, url, body, status=status: (status, {}))
        report = Stack(SETTINGS, runner=Tailscale(), http=http).share()
        assert report.ok and [line.text for line in report.warnings] == warnings


def test_tailscale_failing(tmp_path: Path) -> None:
    with pytest.raises(ModelhearthError, match="tailscale serve failed: no permission"):
        _tailnet.share(Tailscale(refuses="no permission"), SETTINGS, Report())
    mine = tmp_path / "config.toml"
    mine.write_text('[tailnet]\nlitellm_http_port = ""\n', encoding="utf-8")
    with pytest.raises(ModelhearthError, match="nothing to share"):
        _tailnet.share(Tailscale(), load_settings(mine), Report())
    assert _tailnet.parse_shares("[]", SETTINGS) == []


@pytest.mark.parametrize(("state", "why"), [("NeedsLogin", "Tailscale isn't signed in"),
                                            ("Stopped", "Tailscale isn't running")])
def test_tailscale_that_is_not_on(state: str, why: str) -> None:
    runner = Tailscale(state=state)
    with pytest.raises(NoTailscale, match="tailscale up") as e:
        _tailnet.share(runner, SETTINGS, Report())
    assert e.value.why == why and not any("--bg" in c for c in runner.calls)


@pytest.mark.parametrize(("platform", "command"), [("linux", "(or run: sudo tailscale up)"),
                                                   ("win32", "(or run: tailscale up)")])
def test_signing_in_needs_root_on_linux(platform: str, command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    for state in ("NeedsLogin", "Stopped"):
        with pytest.raises(NoTailscale) as e:
            _tailnet.share(Tailscale(state=state), SETTINGS, Report())
        assert command in str(e.value)


def test_tailscale_whose_service_does_not_answer() -> None:
    down = FakeRunner({("tailscale", "status"): Completed((), 1, "", "failed to connect to local tailscaled")})
    with pytest.raises(NoTailscale, match="failed to connect to local tailscaled") as e:
        _tailnet.shares(down, SETTINGS)
    assert e.value.why == "Tailscale isn't running"


def test_without_tailscale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(NoTailscale, match="use http://localhost:4000/v1") as e:
        _tailnet.share(FakeRunner(), SETTINGS, Report())
    assert "https://tailscale.com/download" in str(e.value) and e.value.why == "Tailscale isn't installed"
