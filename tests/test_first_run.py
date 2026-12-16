"""What a new user gets: setup, start, status, test and a first key with the plain defaults, through the command line,
on each kind of computer."""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import pytest
from stackworld import CARD, make
from test_basalt import BasaltWorld
from test_setup import SetupWorld

from modelhearth import cli
from modelhearth._basalt_image import image_name
from modelhearth._docker import Docker
from modelhearth._errors import NoTailscale
from modelhearth._settings import DockerSettings, Settings, load_settings
from modelhearth._stack import Stack

PLAIN = load_settings(environ={})      # the defaults alone, before conftest's home folder
LOCAL = PLAIN.local_model
assert LOCAL is not None and LOCAL.basalt is not None
PACK = LOCAL.basalt
OLD = {**CARD, "name": "NVIDIA GeForce RTX 3080", "compute_cap": "8.6"}


class NewComputer(BasaltWorld, SetupWorld):
    """Nothing is installed yet, apart from WSL's distro on Windows."""

    def __init__(self, platform: str, card: dict[str, str] | None) -> None:
        super().__init__()
        self.platform, self.wsl, self.card = platform, platform == "win32", card
        self.host.update(systemd="init" if self.wsl else "systemd", docker="no", group="yes", toolkit="no")
        self.after_sudo = {"systemd": "systemd", "docker": "yes", "toolkit": "yes"}
        self.written, self.model_in_volume = "", False
        self.missing = {image_name(PLAIN)}
        self.missing_images = {PLAIN.litellm.image.pinned, PLAIN.litellm.postgres_image.pinned}
        self.hub = [{"type": "file", "path": PACK.file, "size": 34 * 10**9, "lfs": {"oid": PACK.sha256}}]
        self.image_digests = [PLAIN.litellm.image.pinned]
        self.image_tags = [image_name(PLAIN)]
        self.vllm_up, self.boot_after = False, 2

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        if "build" in args:
            self.calls.append(tuple(args))
            self.missing.discard(image_name(PLAIN))
            return 0
        code = super().interactive(args, input=input)
        if self.downloads:
            self.written = PACK.sha256
        return code


class User:
    """Runs commands in a terminal (replies: what the user types there), or without one (None)."""

    def __init__(self, world: NewComputer, home: Path, monkeypatch: pytest.MonkeyPatch,
                 replies: list[str] | None) -> None:
        self.world, self.home, self.replies = world, home, replies
        (home / "profile").mkdir()
        monkeypatch.setattr(cli, "_interactive", lambda: replies is not None)
        monkeypatch.setattr(cli, "_on_a_mac", lambda: world.platform == "darwin")
        monkeypatch.setattr("builtins.input", lambda prompt: self._reply())
        monkeypatch.setattr("getpass.getpass", lambda prompt: self._reply())

        def no_tailscale(*args: object) -> str:
            raise NoTailscale("Tailscale isn't installed", "")
        monkeypatch.setattr("modelhearth._tailnet._ready", no_tailscale)

    def _reply(self) -> str:
        assert self.replies, "asked one question too many"
        return self.replies.pop(0)

    def _stack(self, settings: Settings) -> Stack:
        stack = make(self.home, self.world, settings)
        stack._home, stack._which, stack._ram = self.home / "profile", lambda name: None, lambda: 64.0
        stack._docker = Docker(self.world, DockerSettings("wsl" if self.world.wsl else "native", "Ubuntu", None, None),
                               platform=self.world.platform, spawn=self.world.spawn)
        return stack

    def run(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        code = cli.main(list(argv), stack_factory=self._stack, out=out, err=out)
        return code, out.getvalue()


def use_it(user: User, model: str) -> None:
    """After setup: everything answers, and a first key works."""
    code, said = user.run("test")
    assert code == 0, said
    code, said = user.run("key", "add", "myapp")
    assert code == 0 and model in said and "http://localhost:4000/v1" in said, said
    code, said = user.run("test")
    assert code == 0 and "FAIL" not in said, said
    code, said = user.run("start", "litellm")
    assert code == 0 and "docs/apps.md" not in said, said      # someone with a key knows how
    code, said = user.run("status")
    assert code == 0 and "stopped" not in said and "missing" not in said, said


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_a_local_model(platform: str, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An RTX 50 series card: the choice, the engine, the model and the start are the only questions."""
    world = NewComputer(platform, dict(CARD))
    user = User(world, home, monkeypatch, ["local", "yes", "y", "yes"])
    code, said = user.run("setup")
    assert code == 0 and user.replies == [], said
    assert "Download Basalt (about 2 GB, 6 GB on disk)?" in said and f"Download {LOCAL.title} (34 GB)?" in said
    assert len(world.sudo) == 1 and len(world.downloads) == 1 and world.running == {"model", "litellm", "db"}
    assert "no OpenRouter key" not in said     # nothing cloud to warn about
    assert "no keys yet" in said and "modelhearth key add NAME" in said and "docs/apps.md" in said
    use_it(user, "local/default")
    assert [key.name for key in load_settings(home / "config.toml").keys] == ["myapp"]     # all it had to write


@pytest.mark.parametrize(("platform", "card", "replies"), [
    ("win32", None, ["yes"]), ("win32", OLD, ["yes"]), ("linux", None, ["yes"]), ("linux", OLD, ["yes"]),
    ("darwin", None, []), ("win32", dict(CARD), ["cloud"])])
def test_cloud_models(platform: str, card: dict[str, str] | None, replies: list[str], home: Path,
                      monkeypatch: pytest.MonkeyPatch) -> None:
    """A computer that can't run the local model, or a user who doesn't want it: no engine, model or NVIDIA tools."""
    world = NewComputer(platform, card)
    if platform == "darwin":
        world.host.update(docker="yes")
    user = User(world, home, monkeypatch, [*replies, "sk-or-v1-test-key", "yes"])
    code, said = user.run("setup")
    assert code == 0 and user.replies == [], said
    assert not world.downloads and not any("build" in c for c in world.calls)
    assert all(call[-1] == "0" for call in world.sudo)     # no NVIDIA toolkit
    assert world.running == {"litellm", "db"} and "no OpenRouter key" not in said
    use_it(user, "cloud/deepseek-v4.1-flash")


def test_a_script(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No terminal: --yes downloads, nothing at all sets up the rest and fails."""
    world = NewComputer("linux", dict(CARD))
    user = User(world, home, monkeypatch, None)
    code, said = user.run("setup")
    assert code == 1 and "add --yes to download it, or --skip-model to leave it out" in said, said
    assert len(world.pulls) == 2 and not world.downloads
    code, said = user.run("setup", "--yes")
    assert code == 0 and "next: modelhearth start" in said and not world.running, said
    assert user.run("start")[0] == 0
    use_it(user, "local/default")
