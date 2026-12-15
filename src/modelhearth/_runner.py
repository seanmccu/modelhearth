"""Running programs (sbx, docker, gh, tailscale, wsl). Everything that runs one goes through a Runner, so tests
can pass a fake that records the calls and returns scripted output.

A copy of this file is in both packages (the projects share no code); tests/check_repo.py keeps them the same.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ._errors import CommandFailed, NotRunning


@dataclass(frozen=True)
class Completed:
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class Runner(Protocol):
    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = None, env: Mapping[str, str] | None = None,
            cwd: Path | None = None) -> Completed:
        """Runs a program and returns its output. With check, a non-zero exit raises CommandFailed.
        cwd: the folder it runs in (sbx wants a kit as a relative path)."""
        ...

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        """Runs a program on this terminal (a shell, a log that follows) and returns its exit code. With input, that
        text is its stdin, and only its output goes to the terminal."""
        ...


class SubprocessRunner:
    """The real runner. Output is decoded as UTF-8; env adds to this process's environment."""

    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = None, env: Mapping[str, str] | None = None,
            cwd: Path | None = None) -> Completed:
        merged = None if env is None else {**os.environ, **env}
        # Bytes both ways: in text mode Windows would turn each \n of the input into \r\n, which breaks a script
        # copied into Linux (sbx exec -i). Output is decoded as UTF-8 with \r\n read as \n.
        try:
            proc = subprocess.run(list(args), input=None if input is None else input.encode("utf-8"),
                                  capture_output=True, timeout=timeout, env=merged, cwd=cwd, check=False)
        except FileNotFoundError as e:
            raise NotRunning(f"{args[0]} is not installed or not on PATH") from e
        except subprocess.TimeoutExpired as e:
            raise CommandFailed(args, -1, f"timed out after {timeout:g} s") from e
        done = Completed(tuple(args), proc.returncode, _text(proc.stdout), _text(proc.stderr))
        if check and not done.ok:
            raise CommandFailed(args, done.returncode, done.stderr or done.stdout)
        return done

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        try:
            if input is None:
                return subprocess.call(list(args))
            return subprocess.run(list(args), input=input.encode("utf-8"), check=False).returncode   # bytes, as in run
        except FileNotFoundError as e:
            raise NotRunning(f"{args[0]} is not installed or not on PATH") from e


def _text(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", errors="replace").replace("\r\n", "\n")
