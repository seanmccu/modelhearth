"""Prints the stack's compose file as modelhearth renders it, with made-up secrets, for CI's `docker compose config`.

    uv run python ci/render_compose.py | docker compose -f - config --quiet      (in the project's folder)
"""

from __future__ import annotations

import sys

from modelhearth._compose import render
from modelhearth._config import read
from modelhearth._settings import DEFAULTS, settings_from_values

if __name__ == "__main__":
    settings = settings_from_values(read(DEFAULTS), DEFAULTS)   # the defaults alone: no config.toml, no MODELHEARTH_*
    env = {"LITELLM_MASTER_KEY": "sk-ci", "LITELLM_SALT_KEY": "sk-ci$salt",
           "DATABASE_URL": "postgresql://litellm:ci@127.0.0.1:5433/litellm"}
    sys.stdout.write(render(settings, env, "ci-password", "none", owui_secret="ci-secret", owui_key="sk-ci"))
