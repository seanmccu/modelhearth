"""Names the modules share: the compose project, its volumes and the service that runs the local model."""

from __future__ import annotations

from importlib.resources import files

PROJECT = "modelhearth"
# The compose service that runs the local model, whatever engine runs it, and the port every engine listens on inside
# its container. LiteLLM and Open WebUI reach it as http://model:8000; model.port is where this computer does.
MODEL_SERVICE = "model"
MODEL_PORT = 8000
MODEL_LABEL = "modelhearth.model"   # the container's label with the name of the model it runs
MODEL_URL = f"http://{MODEL_SERVICE}:{MODEL_PORT}"
# What the service was called when vLLM was the only engine: its container is removed when a new one starts
OLD_MODEL_SERVICE = "vllm"
# The volumes, as compose names them; Docker's names are <project>_<volume>
DB_VOLUME = "litellm-db"         # LiteLLM's keys and spend (Postgres)
MODEL_VOLUME = "models"          # the local models' files, each in its folder
EXT_VOLUME = "vllm-ext"          # the expert-cache extension, a git checkout of vllm.extension.commit
CACHE_VOLUME = "vllm-cache"      # vLLM's compile cache (makes every boot after the first faster)
BASALT_VOLUME = "basalt"         # Basalt's home folder: its engine log, and what it keeps between starts
OWUI_VOLUME = "openwebui"        # Open WebUI's accounts, chats and settings (its webui.db) and uploads
VOLUMES = (DB_VOLUME, MODEL_VOLUME, EXT_VOLUME, CACHE_VOLUME, BASALT_VOLUME, OWUI_VOLUME)


def volume(name: str) -> str:
    """A volume's name in Docker."""
    return f"{PROJECT}_{name}"


def payload(name: str) -> str:
    """A file the package copies in somewhere (src/modelhearth/payload), as text."""
    return files("modelhearth").joinpath(f"payload/{name}").read_text(encoding="utf-8")
