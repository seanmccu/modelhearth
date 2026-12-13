"""Where a tool keeps its own files on this computer: its home folder, ~/.<tool>. It holds the owner's
config.toml and everything the tool makes: keys, secrets, rendered files and reports.

A copy of this file is in both packages (the projects share no code); tests/check_repo.py keeps them the same.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def home_dir(app: str, env_var: str, environ: Mapping[str, str] = os.environ) -> Path:
    """The tool's home folder: the one env_var (<TOOL>_HOME) names, else ~/.<app> (%USERPROFILE%\\.<app> on Windows,
    which the Claude desktop app shares with a real terminal, unlike %LOCALAPPDATA%)."""
    named = environ.get(env_var)
    return Path(named) if named else Path.home() / f".{app}"
