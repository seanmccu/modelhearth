"""LiteLLM's /v1 on the tailnet (tailscale serve). Tailscale keeps shares across
reboots. Shares other projects made on this computer are listed and left alone."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from ._errors import ModelhearthError, NoTailscale
from ._report import Report
from ._runner import Runner
from ._settings import Settings
from ._types import Share

_WINDOWS = Path(r"C:\Program Files\Tailscale\tailscale.exe")


def _up() -> str:
    """The command that signs in or connects. On Linux only root may."""
    return "sudo tailscale up" if sys.platform.startswith("linux") else "tailscale up"


def _said(text: str) -> str:
    """What Tailscale said when it refused a change. On Linux it lets only root change what is shared, until it is told
    to let a user: its own advice is to run its command with sudo, which modelhearth share stop then couldn't undo."""
    if "Access denied" in text:
        return ("you may not change what this computer shares. Allow it once with: sudo tailscale set "
                "--operator=$USER, then try again")
    return text.strip()[:300]


def _ready(runner: Runner, settings: Settings) -> str:
    """The Tailscale program, when Tailscale is on. NoTailscale says what is missing and what to do."""
    found = shutil.which("tailscale")
    if not found and sys.platform == "win32" and _WINDOWS.exists():
        found = str(_WINDOWS)
    if not found:
        raise NoTailscale("Tailscale isn't installed", "It is optional: it lets your other devices reach the models. "
                          f"Apps on this computer don't need it, they use http://localhost:{settings.litellm.port}/v1. "
                          "To share, install it from https://tailscale.com/download, sign in, and run "
                          "modelhearth share start")
    done = runner.run([found, "status", "--json"], check=False, timeout=60)
    try:
        state = json.loads(done.stdout).get("BackendState", "")
    except (ValueError, AttributeError):
        state = ""
    if state in ("NeedsLogin", "NeedsMachineAuth"):
        raise NoTailscale("Tailscale isn't signed in", f"Open Tailscale and sign in (or run: {_up()}), then "
                          "try again")
    if not done.ok or state not in ("", "Running"):
        said = done.stderr.strip()[:200]
        raise NoTailscale("Tailscale isn't running", f"Start Tailscale and connect (or run: {_up()}), then "
                          "try again" + (f" (it said: {said})" if said else ""))
    return found


def _litellm_target(settings: Settings) -> str:
    return f"http://127.0.0.1:{settings.litellm.port}/v1/"


def parse_shares(serve_status_json: str, settings: Settings) -> list[Share]:
    """Every share in `tailscale serve status --json`, marked ours when it is this stack's."""
    try:
        data = json.loads(serve_status_json or "{}")
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    tcp = data.get("TCP") or {}
    ours = (settings.tailnet.litellm_port, _litellm_target(settings).rstrip("/"))
    shares = []
    for site, value in (data.get("Web") or {}).items():
        host, _, port_text = str(site).rpartition(":")
        if not port_text.isdigit() or not isinstance(value, dict):
            continue
        port = int(port_text)
        scheme = "https" if (tcp.get(port_text) or {}).get("HTTPS") else "http"
        for path, handler in (value.get("Handlers") or {}).items():
            target = str((handler or {}).get("Proxy", "")) if isinstance(handler, dict) else ""
            if target:
                shares.append(Share(f"{scheme}://{host}:{port}{path}", target,
                                    (port, target.rstrip("/").replace("localhost", "127.0.0.1")) == ours))
    return shares


def shares(runner: Runner, settings: Settings) -> list[Share]:
    """Every share on this computer. NoTailscale when Tailscale can't say."""
    exe = _ready(runner, settings)
    done = runner.run([exe, "serve", "status", "--json"], check=False, timeout=60)
    if not done.ok:
        raise ModelhearthError(f"tailscale serve status failed: {done.stderr.strip()[:200]}")
    return parse_shares(done.stdout, settings)


def share(runner: Runner, settings: Settings, r: Report) -> None:
    """Publishes LiteLLM's /v1 over HTTP (clients bring their own key)."""
    port = settings.tailnet.litellm_port
    if not port:
        raise ModelhearthError("nothing to share: tailnet.litellm_http_port is empty in your config.toml")
    exe = _ready(runner, settings)
    done = runner.run([exe, "serve", "--bg", f"--http={port}", "--set-path=/v1/", _litellm_target(settings)],
                      check=False, timeout=60)
    if not done.ok:
        raise ModelhearthError(f"tailscale serve failed: {_said(done.stderr.strip() or done.stdout)}")
    ours = [s for s in shares(runner, settings) if s.ours]
    if not ours:
        r.bad("Tailscale took the share, but doesn't list it (tailscale serve status)")
    for s in ours:
        r.good(f"shared on your tailnet: {s.url.rstrip('/')}")
    if ours:
        r.say("Your other devices use this address, each with a key of its own. The share stays until "
              "modelhearth share stop, also after a reboot")


def unshare(runner: Runner, settings: Settings, r: Report) -> None:
    """Turns this stack's share off, and checks that it is gone."""
    before = [s for s in shares(runner, settings) if s.ours]
    if not before:
        r.good("LiteLLM isn't shared")
        return
    done = runner.run([_ready(runner, settings), "serve", f"--http={settings.tailnet.litellm_port}", "off"],
                      check=False, timeout=60)
    left = [s for s in shares(runner, settings) if s.ours]
    for s in left:
        r.bad(f"still shared: {s.url.rstrip('/')}" + (f" (Tailscale said: {said})"
                                                     if (said := _said(done.stderr)) else ""))
    if not left:
        r.good(f"stopped sharing {before[0].url.rstrip('/')}")
