"""Where a tool keeps its own files on this computer: its home folder, ~/.<tool>. It holds the user's
config.toml and everything the tool makes: keys, secrets and reports."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path


def home_dir(app: str, env_var: str, environ: Mapping[str, str] = os.environ) -> Path:
    """The tool's home folder: the one env_var (<TOOL>_HOME) names, else ~/.<app> (%USERPROFILE%\\.<app> on Windows,
    which the Claude desktop app shares with a real terminal, unlike %LOCALAPPDATA%)."""
    named = environ.get(env_var)
    return Path(named) if named else Path.home() / f".{app}"


def private_dir(path: Path) -> Path:
    """A folder only you can read (mode 700 outside Windows; on Windows the home folder is under %USERPROFILE%,
    which only you, administrators and SYSTEM can read)."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        path.chmod(0o700)
    return path


def write_private(path: Path, text: str) -> None:
    """Writes a file only you can read, replacing it in one step."""
    private_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)
