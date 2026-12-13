"""The stack's one compose project, rendered from the settings (it replaced the PowerShell version's compose.yaml and
start-vllm.sh's `docker run`).

No host paths: the data (Postgres, the model, the expert-cache extension, vLLM's compile cache, Open WebUI's accounts
and chats) is in named volumes
and LiteLLM's config goes in inline (compose `configs:` with `content:`), so the same file works on every Docker
engine. Secrets go in as environment values; the file is sent on stdin and never written to disk.

vLLM is in the `gpu` profile: a plain `up` leaves it out, and naming it starts it. LiteLLM reaches it and Postgres,
and Open WebUI reaches LiteLLM, on the project's network by service name. Every port is published on loopback only:
vLLM's, LiteLLM's and Open WebUI's on IPv6's [::1] too, since Windows tries localhost's ::1 first and takes 2 s to give
up on it (WSL forwards only what Docker publishes).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from . import _models, _openwebui, _vllm
from ._settings import Settings

PROJECT = "modelhearth"
# The volumes, as compose names them; Docker's names are <project>_<volume>
DB_VOLUME = "litellm-db"         # LiteLLM's keys and spend (Postgres)
MODEL_VOLUME = "models"          # the local model's weights, in its folder (VllmModel.folder)
EXT_VOLUME = "vllm-ext"          # the expert-cache extension, a git checkout of vllm.extension.commit
CACHE_VOLUME = "vllm-cache"      # vLLM's compile cache (makes every boot after the first faster)
OWUI_VOLUME = "openwebui"        # Open WebUI's accounts, chats and settings (its webui.db) and uploads
VOLUMES = (DB_VOLUME, MODEL_VOLUME, EXT_VOLUME, CACHE_VOLUME, OWUI_VOLUME)


def volume(name: str) -> str:
    """A volume's name in Docker."""
    return f"{PROJECT}_{name}"


def loopback(host_port: int, container_port: int) -> list[str]:
    """A port published on this computer's loopback only, IPv4 and IPv6 (so localhost answers at once)."""
    return [f"127.0.0.1:{host_port}:{container_port}", f"[::1]:{host_port}:{container_port}"]


def litellm_config(settings: Settings) -> str:
    """LiteLLM's config, made from the model list (models.toml)."""
    return _models.litellm_config(settings.litellm.models)


def _literal(text: str) -> str:
    """A value compose must not interpolate: each $ doubled."""
    return text.replace("$", "$$")


def render(settings: Settings, litellm_env: Mapping[str, str], db_password: str, vllm_key: str | None, *,
           owui_secret: str = "", owui_key: str | None = None) -> str:
    """The compose file as JSON (which compose reads as YAML). litellm_env: litellm.env's values (master key, salt
    key, OPENROUTER_API_KEY; empty before LiteLLM is set up); db_password: Postgres'; vllm_key: vLLM's key, or None
    for none; owui_secret: Open WebUI's WEBUI_SECRET_KEY (its logins); owui_key: its LiteLLM key, or None."""
    ll = settings.litellm
    v = settings.vllm
    environment = {k: _literal(val) for k, val in litellm_env.items()}
    environment.update({
        # On the project's network: the service names, and the ports inside the containers
        "DATABASE_URL": _literal(f"postgresql://litellm:{db_password}@db:5432/litellm"),
        "VLLM_API_BASE": f"http://vllm:{_vllm.CONTAINER_PORT}/v1",
        "VLLM_API_KEY": _literal(vllm_key or "none"),
    })
    compose: dict[str, Any] = {
        "name": PROJECT,
        "services": {
            "db": {
                "image": ll.postgres_image.pinned,
                "restart": "unless-stopped",
                "environment": {"POSTGRES_USER": "litellm", "POSTGRES_DB": "litellm",
                                "POSTGRES_PASSWORD": _literal(db_password)},
                "volumes": [f"{DB_VOLUME}:/var/lib/postgresql/data"],
                # For admin tools on this computer; LiteLLM uses db:5432 on the project's network
                "ports": [f"127.0.0.1:{ll.db_port}:5432"],
                "healthcheck": {"test": ["CMD-SHELL", "pg_isready -U litellm -d litellm"],
                                "interval": "5s", "timeout": "3s", "retries": 30},
            },
            "litellm": {
                "image": ll.image.pinned,
                "restart": "unless-stopped",
                # Published on loopback only; with Docker in WSL, Windows reaches it at localhost:<litellm.port>
                # through WSL's localhost forwarding (and the tailnet share and the agents' sandboxes through that)
                "ports": loopback(ll.port, ll.port),
                "depends_on": {"db": {"condition": "service_healthy"}},
                "environment": environment,
                "configs": [{"source": "litellm-config", "target": "/app/config.yaml"}],
                "command": ["--config", "/app/config.yaml", "--host", "0.0.0.0", "--port", str(ll.port)],
            },
            "vllm": {
                "image": v.image.pinned,
                "profiles": ["gpu"],
                "restart": "on-failure:3",
                "deploy": {"resources": {"reservations": {"devices": [
                    {"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}}},
                "ipc": "host",
                "ulimits": {"memlock": {"soft": -1, "hard": -1}},
                # Loopback only, for tools on this computer (benchmarks, the activity view); the tailnet reaches
                # the model through LiteLLM and its keys, never here
                "ports": loopback(v.port, _vllm.CONTAINER_PORT),
                "environment": _vllm.environment(settings),
                "volumes": ([f"{EXT_VOLUME}:/ext:ro"] if _vllm.expert_cache(settings) else [])
                + [f"{MODEL_VOLUME}:/models:ro", f"{CACHE_VOLUME}:/root/.cache"],
                # A cloud-only stack keeps the service, so stop still stops a vLLM left from before, without a model
                **({"command": [_literal(a) for a in _vllm.args(settings, vllm_key)]}
                   if settings.litellm.local_model else {}),
            },
            "openwebui": {
                "image": settings.openwebui.image.pinned,
                "restart": "unless-stopped",
                # Loopback only; the tailnet reaches it through modelhearth share (Open WebUI's login protects it)
                "ports": loopback(settings.openwebui.port, _openwebui.CONTAINER_PORT),
                "environment": {k: _literal(val) for k, val in _openwebui.environment(
                    settings, secret_key=owui_secret, litellm_key=owui_key, vllm_key=vllm_key).items()},
                "volumes": [f"{OWUI_VOLUME}:{_openwebui.DATA}"],
            },
        },
        "configs": {"litellm-config": {"content": _literal(litellm_config(settings))}},
        "volumes": {name: {} for name in VOLUMES},
    }
    return json.dumps(compose, indent=2) + "\n"
