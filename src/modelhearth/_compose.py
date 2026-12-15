"""The stack's one compose project, rendered from the settings (it replaced the PowerShell version's compose.yaml and
start-vllm.sh's `docker run`).

No host paths: the data (Postgres, the models, the expert-cache extension, vLLM's compile cache, Open WebUI's
accounts and chats) is in named volumes and LiteLLM's config goes in inline (compose `configs:` with `content:`), so
the same file works on every Docker engine. Secrets go in as environment values; the file is sent on stdin and never
written to disk.

The local model's service, `model`, is in the `gpu` profile: a plain `up` leaves it out, and naming it starts it. Its
engine says what runs in it (_engine.py). LiteLLM reaches it and Postgres, and Open WebUI reaches LiteLLM, on the
project's network by service name. Every port is published on loopback only: the model's, LiteLLM's and Open WebUI's
on IPv6's [::1] too, since Windows tries localhost's ::1 first and takes 2 s to give up on it (WSL forwards only what
Docker publishes).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from . import _models, _openwebui, _project
from ._engines import engine_for
from ._project import (
    DB_VOLUME,
    MODEL_PORT,
    MODEL_SERVICE,
    MODEL_URL,
    OLD_MODEL_SERVICE,
    OWUI_VOLUME,
    PROJECT,
    VOLUMES,
)
from ._settings import Settings


def loopback(host_port: int, container_port: int) -> list[str]:
    """A port published on this computer's loopback only, IPv4 and IPv6 (so localhost answers at once)."""
    return [f"127.0.0.1:{host_port}:{container_port}", f"[::1]:{host_port}:{container_port}"]


def litellm_config(settings: Settings) -> str:
    """LiteLLM's config, made from the model list (models.toml)."""
    return _models.litellm_config(settings.offered)


def _literal(text: str) -> str:
    """A value compose must not interpolate: each $ doubled."""
    return text.replace("$", "$$")


def render(settings: Settings, litellm_env: Mapping[str, str], db_password: str, model_key: str | None, *,
           owui_secret: str = "", owui_key: str | None = None) -> str:
    """The compose file as JSON (which compose reads as YAML). litellm_env: litellm.env's values (master key, salt
    key, OPENROUTER_API_KEY; empty before LiteLLM is set up); db_password: Postgres'; model_key: the model server's
    key, or None for none; owui_secret: Open WebUI's WEBUI_SECRET_KEY (its logins); owui_key: its LiteLLM key, or
    None."""
    ll = settings.litellm
    engine = engine_for(settings)
    # A cloud-only stack keeps the service, so stop still stops a model server left from before, without a command
    runs: dict[str, Any] = engine.service(model_key) if engine else {"image": settings.vllm.image.pinned}
    if "command" in runs:
        runs = {**runs, "command": [_literal(a) for a in runs["command"]]}
    environment = {k: _literal(val) for k, val in litellm_env.items()}
    environment.update({
        # On the project's network: the service names, and the ports inside the containers
        "DATABASE_URL": _literal(f"postgresql://litellm:{db_password}@db:5432/litellm"),
        "MODEL_API_BASE": f"{MODEL_URL}/v1",
        "MODEL_API_KEY": _literal(model_key or "none"),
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
            MODEL_SERVICE: {
                "profiles": ["gpu"],
                "restart": "on-failure:3",
                "deploy": {"resources": {"reservations": {"devices": [
                    {"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}}},
                "ipc": "host",
                "ulimits": {"memlock": {"soft": -1, "hard": -1}},
                # Loopback only, for tools on this computer (benchmarks, the activity view); the tailnet reaches
                # the model through LiteLLM and its keys, never here
                "ports": loopback(settings.model.port, MODEL_PORT),
                # Its old name still works on the network, for a connection Open WebUI's database keeps
                "networks": {"default": {"aliases": [OLD_MODEL_SERVICE]}},
                # Which model it runs, for modelhearth status: the settings may name another by now
                "labels": {_project.MODEL_LABEL: settings.local_model.name if settings.local_model else ""},
                **runs,
            },
            "openwebui": {
                "image": settings.openwebui.image.pinned,
                "restart": "unless-stopped",
                # Loopback only; the tailnet reaches it through modelhearth share (Open WebUI's login protects it)
                "ports": loopback(settings.openwebui.port, _openwebui.CONTAINER_PORT),
                "environment": {k: _literal(val) for k, val in _openwebui.environment(
                    settings, secret_key=owui_secret, litellm_key=owui_key, model_key=model_key).items()},
                "volumes": [f"{OWUI_VOLUME}:{_openwebui.DATA}"],
            },
        },
        "configs": {"litellm-config": {"content": _literal(litellm_config(settings))}},
        "volumes": {name: {} for name in VOLUMES},
    }
    return json.dumps(compose, indent=2) + "\n"
