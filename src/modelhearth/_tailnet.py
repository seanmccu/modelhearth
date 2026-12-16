"""LiteLLM's /v1 and Open WebUI on the tailnet (tailscale serve; it replaced tailscale.ps1). Tailscale keeps
shares across reboots. Shares other projects made on this computer are listed and left alone."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from ._errors import ModelhearthError, NotRunning
from ._runner import Runner
from ._settings import Settings
from ._types import Share

_WINDOWS = Path(r"C:\Program Files\Tailscale\tailscale.exe")


def tailscale_exe() -> str:
    found = shutil.which("tailscale")
    if found:
        return found
    if sys.platform == "win32" and _WINDOWS.exists():
        return str(_WINDOWS)
    raise NotRunning("Tailscale CLI not found. Install Tailscale first.")


def _litellm_target(settings: Settings) -> str:
    return f"http://127.0.0.1:{settings.litellm.port}/v1/"


def _openwebui_target(settings: Settings) -> str:
    return f"http://127.0.0.1:{settings.openwebui.port}"


def parse_shares(serve_status_json: str, settings: Settings) -> list[Share]:
    """Every share in `tailscale serve status --json`, marked ours when it is this stack's."""
    try:
        data = json.loads(serve_status_json or "{}")
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    tcp = data.get("TCP") or {}
    ours = {(settings.tailnet.litellm_port, _litellm_target(settings).rstrip("/")),
            (settings.tailnet.openwebui_https_port, _openwebui_target(settings).rstrip("/"))}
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
                                    (port, target.rstrip("/").replace("localhost", "127.0.0.1")) in ours))
    return shares


def shares(runner: Runner, settings: Settings) -> list[Share]:
    exe = tailscale_exe()
    done = runner.run([exe, "serve", "status", "--json"], check=False, timeout=60)
    if not done.ok:
        raise NotRunning(f"tailscale serve status failed: is Tailscale running? {done.stderr.strip()[:200]}")
    return parse_shares(done.stdout, settings)


def share(runner: Runner, settings: Settings, *, openwebui: bool = True) -> list[Share]:
    """Publishes LiteLLM's /v1 over HTTP (clients bring their own key) and Open WebUI over HTTPS, unless
    it is off."""
    exe = tailscale_exe()
    t = settings.tailnet
    commands = []
    if t.litellm_port:
        commands.append([exe, "serve", "--bg", f"--http={t.litellm_port}", "--set-path=/v1/",
                         _litellm_target(settings)])
    if openwebui and settings.openwebui.enabled and t.openwebui_https_port:
        commands.append([exe, "serve", "--bg", f"--https={t.openwebui_https_port}", _openwebui_target(settings)])
    if not commands:
        if t.openwebui_https_port:
            raise ModelhearthError("nothing to share: tailnet.litellm_http_port is empty and Open WebUI is "
                                   + ("left out" if settings.openwebui.enabled else "off (openwebui.enabled)"))
        raise ModelhearthError("nothing to share: tailnet.litellm_http_port and tailnet.openwebui_https_port are empty")
    for command in commands:
        done = runner.run(command, check=False, timeout=60)
        if not done.ok:
            raise ModelhearthError(f"tailscale serve failed (is Tailscale signed in?): {done.stderr.strip()[:300]}")
    return [s for s in shares(runner, settings) if s.ours]


def unshare(runner: Runner, settings: Settings, *, openwebui: bool = True) -> None:
    exe = tailscale_exe()
    t = settings.tailnet
    if t.litellm_port:
        runner.run([exe, "serve", f"--http={t.litellm_port}", "off"], check=False, timeout=60)
    if openwebui and t.openwebui_https_port:
        runner.run([exe, "serve", f"--https={t.openwebui_https_port}", "off"], check=False, timeout=60)
