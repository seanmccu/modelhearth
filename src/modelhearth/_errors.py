"""The errors the local AI stack raises. Each message says what went wrong and what to do about it."""

from __future__ import annotations

from collections.abc import Sequence


class ModelhearthError(Exception):
    """Base class: catch this to handle any error the local AI stack raises on purpose."""


class SettingsError(ModelhearthError):
    """Settings are missing or wrong. problems lists every one found, not only the first."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


class CommandFailed(ModelhearthError):
    """A program (docker, wsl, tailscale, ...) exited with an error."""

    def __init__(self, args: Sequence[str], returncode: int, output: str) -> None:
        self.args_run = list(args)
        self.returncode = returncode
        self.output = output
        tail = "\n".join(output.strip().splitlines()[-10:])
        super().__init__(f"{' '.join(self.args_run)} failed (exit {returncode})" + (f":\n{tail}" if tail else ""))


class NotRunning(ModelhearthError):
    """Something a command needs is not running or does not answer (Docker, the local model, LiteLLM)."""


class NoTailscale(NotRunning):
    """Tailscale isn't installed, or isn't on. why says which, in a few words; the message adds what to do."""

    def __init__(self, why: str, fix: str) -> None:
        self.why = why
        super().__init__(f"{why}. {fix}")
