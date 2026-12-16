"""The model commands that don't switch: list, download and remove, and what they check first."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import MINE
from stackworld import CARD, SERVED, World, cloud_only, lines, make
from test_basalt import NAME, SHA, BasaltWorld, settings
from test_mac import mac_stack
from test_use import A, B, booted

from modelhearth import _disk, _hub
from modelhearth._basalt_image import image_name
from modelhearth._errors import ModelhearthError, NotRunning, SettingsError
from modelhearth._report import Report
from modelhearth._runner import Completed
from modelhearth._stack import Stack
from modelhearth._types import ModelStatus
from modelhearth.cli import main

GB = 10**9


class Answers:
    """Answers each question with the next reply, and keeps the questions."""

    def __init__(self, *replies: bool | None) -> None:
        self.replies = list(replies)
        self.asked: list[str] = []

    def __call__(self, question: str) -> bool | None:
        self.asked.append(question)
        return self.replies.pop(0)


def fresh(tmp_path: Path, *, engine: bool = False) -> tuple[BasaltWorld, Stack, str]:
    """A computer without the Basalt model, with its engine or not."""
    world = BasaltWorld()
    world.written = ""
    s = settings(tmp_path / "mine")
    if not engine:
        world.missing.add(image_name(s))
    world.volumes.add("modelhearth_models")
    return world, make(tmp_path / "data", world, s), image_name(s)


def said(report: Report) -> str:
    return "\n".join(lines(report))


def test_download_checks_then_asks_then_downloads(tmp_path: Path) -> None:
    world, stack, image = fresh(tmp_path)
    world.image_here = False
    ask = Answers(True, True)
    report = stack.download_model(NAME, ask=ask)
    assert report.ok, said(report)
    assert ask.asked == [f"{NAME} runs on Basalt, which isn't on this computer yet. Download Basalt (about 2 GB, 6 "
                         "GB on disk)?", f"Download {NAME} (34 GB)?"]
    assert "needs 40 GB of disk space, 500 GB is free" in said(report)
    assert any("build" in c and image in c for c in world.calls) and len(world.downloads) == 1
    assert world.checked[0][:4] == (sys.executable, "-I", "-", "--check")
    assert "next: modelhearth start" in said(report)      # it's the one in use


def test_download_again_asks_nothing(tmp_path: Path) -> None:
    world, stack, _ = fresh(tmp_path, engine=True)
    world.written = SHA
    report = stack.download_model(NAME)
    assert report.ok and not world.downloads and not world.checked, said(report)


def test_the_rest_of_a_stopped_download(tmp_path: Path) -> None:
    world, stack, _ = fresh(tmp_path, engine=True)
    world.in_folder = 12 * GB
    ask = Answers(True)
    assert stack.download_model(NAME, ask=ask).ok
    assert ask.asked == [f"Download the rest of {NAME} (22 GB of 34 GB)?"]


@pytest.mark.parametrize(("engine", "replies", "why"), [
    (False, [False], f"nothing downloaded: {NAME} can't run without Basalt"),
    (False, [None], "add --yes to download both"),
    (False, [True, False], "nothing downloaded"),
    (True, [False], "nothing downloaded"),
])
def test_a_no_downloads_nothing(tmp_path: Path, engine: bool, replies: list[bool | None], why: str) -> None:
    world, stack, _ = fresh(tmp_path, engine=engine)
    report = stack.download_model(NAME, ask=Answers(*replies))
    assert not report.ok and why in said(report)
    assert not world.downloads and not any("build" in c for c in world.calls)


def test_nobody_to_ask_downloads_the_model_when_its_engine_is_here(tmp_path: Path) -> None:
    world, stack, _ = fresh(tmp_path, engine=True)
    assert stack.download_model(NAME).ok and len(world.downloads) == 1


def test_what_stops_a_download_before_any_question(tmp_path: Path) -> None:
    world, stack, _ = fresh(tmp_path)
    nothing = Answers()        # a question would fail the test
    stack._free = lambda: 41 * GB
    report = stack.download_model(NAME, ask=nothing)
    assert not report.ok and "not enough disk space: this needs 40 GB, and 41 GB is free" in said(report)
    assert "nothing downloaded" not in said(report)
    world.card = {**CARD, "compute_cap": "8.9"}
    report = stack.download_model(NAME, ask=nothing)
    assert not report.ok and "Basalt, which runs local/basalt, needs a Blackwell card" in said(report)
    world.card = dict(CARD)
    world.refused = "its model's architecture is x, which this Basalt doesn't run"
    with pytest.raises(ModelhearthError, match="X.basalt: its model's architecture is x"):
        stack.download_model(NAME, ask=nothing)
    world.hub = [{"type": "file", "path": "X.basalt", "size": 1, "lfs": {"oid": "d" * 64}}]
    with pytest.raises(ModelhearthError, match="X.basalt's sha256 is d+ at 0+, and the model list says b+"):
        stack.download_model(NAME, ask=nothing)
    world.hub = [{"type": "file", "path": "Y.basalt", "size": 1}]
    with pytest.raises(ModelhearthError, match="org/X-Basalt has no X.basalt at 0+"):
        stack.download_model(NAME, ask=nothing)
    world.hub = []
    with pytest.raises(ModelhearthError, match=r"Hugging Face doesn't offer org/X-Basalt at 0+ .*HTTP 404"):
        stack.download_model(NAME, ask=nothing)
    assert not world.downloads and not any("build" in c for c in world.calls)


def test_free_space_that_can_not_be_told_is_a_warning(tmp_path: Path) -> None:
    _, stack, _ = fresh(tmp_path, engine=True)
    stack._free = lambda: None
    report = stack.download_model(NAME)
    assert report.ok and "can't tell how much disk space is free: this needs 34 GB" in said(report)


def test_a_vllm_model_is_downloaded_once(tmp_path: Path) -> None:
    world, stack = booted(tmp_path)
    record = tmp_path / "data" / "vllm" / "revisions" / SERVED.folder
    record.unlink()
    ask = Answers(True)
    report = stack.download_model(B, ask=ask)
    assert report.ok, said(report)
    assert ask.asked[0].endswith("(43 GB)?") and record.read_text().strip() == SERVED.revision
    assert f"next: modelhearth model use {B}" in said(report)
    assert stack.download_model(B, ask=Answers()).ok
    assert sum("snapshot_download" in c[-1] for c in world.calls) == 1


def test_the_list(tmp_path: Path) -> None:
    world, stack, image = fresh(tmp_path)
    here = {m.name: m for m in stack.models()}
    assert here[NAME] == ModelStatus(NAME, NAME, "Basalt", 131072, True, False, False)
    world.written = SHA                       # seen through Postgres' image, as Basalt's isn't here
    assert {m.name: m for m in stack.models()}[NAME].downloaded
    world.missing.clear()
    assert {m.name: m for m in stack.models()}[NAME].engine_here
    assert make(tmp_path / "cloud", World(), cloud_only()).models() == []


def test_the_list_as_printed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def status(name: str, in_use: bool, downloaded: bool | None, engine: bool | None) -> ModelStatus:
        return ModelStatus(name, "X", "Basalt", 1000, in_use, downloaded, engine)
    found = [status("local/a", True, True, True), status("local/b", False, True, False),
             status("local/c", False, False, True), status("local/d", False, None, None)]
    monkeypatch.setattr(Stack, "models", lambda self: found)
    out = io.StringIO()
    assert main(["--config", str(MINE), "model", "list"], out=out) == 0
    a, b, c, d = out.getvalue().splitlines()
    assert a.startswith("* local/a ") and a.endswith("X on Basalt, context 1000: downloaded")
    assert b.startswith("  local/b ") and b.endswith(": downloaded, but Basalt isn't")
    assert c.endswith(": not downloaded") and "Docker isn't running" in d


@pytest.mark.parametrize(("argv", "terminal", "reply", "answer"), [
    (["--yes"], False, "", True), ([], False, "", None), ([], True, "y", True), ([], True, "no", False)])
def test_how_the_commands_ask(argv: list[str], terminal: bool, reply: str, answer: bool | None,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[Any] = []

    def asks(self: Stack, name: str, *, ask: Any, on_line: Any) -> Report:
        got.append((name, ask("Sure?")))
        return Report()
    monkeypatch.setattr("modelhearth.cli._interactive", lambda: terminal)
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    monkeypatch.setattr(Stack, "download_model", asks)
    monkeypatch.setattr(Stack, "remove_model", asks)
    for action in ("download", "remove"):
        assert main(["--config", str(MINE), "model", action, "local/x", *argv], out=io.StringIO()) == 0
    assert got == [("local/x", answer)] * 2


# Deleting


def test_remove_deletes_the_files_and_keeps_the_entry(tmp_path: Path) -> None:
    world, stack, _ = fresh(tmp_path, engine=True)
    other = "local/qwen4-35b-a3b"
    world.in_folder = 43 * GB
    record = tmp_path / "data" / "vllm" / "revisions" / SERVED.folder
    record.parent.mkdir(parents=True)
    record.write_text("x")
    for reply, why in ((None, "add --yes"), (False, "nothing deleted")):
        report = stack.remove_model(other, ask=Answers(reply))
        assert not report.ok and why in said(report) and not world.removed and record.exists()
    ask = Answers(True)
    report = stack.remove_model(other, ask=ask)
    assert report.ok and "(43 GB)? It can be downloaded again." in ask.asked[0]
    assert world.removed == [f"/models/{SERVED.folder}"] and not record.exists()
    assert other in [m.name for m in stack.models()]
    report = stack.remove_model(other, ask=Answers())
    assert report.ok and "its files aren't on this computer" in said(report)


def test_remove_refuses_the_model_in_use(tmp_path: Path) -> None:
    world, stack, _ = fresh(tmp_path, engine=True)
    world.in_folder = GB
    with pytest.raises(SettingsError, match=f"{NAME} is the model in use: switch to another one first"):
        stack.remove_model(NAME, ask=Answers())
    # Not in use any more in config.toml, but still running
    world.running.add("model")
    world.created.add("model")
    world.labels = {"modelhearth.model": "local/qwen4-35b-a3b on vLLM"}
    with pytest.raises(SettingsError, match="local/qwen4-35b-a3b on vLLM is running: stop it first"):
        stack.remove_model("local/qwen4-35b-a3b", ask=Answers())
    # Two entries for the same files
    (tmp_path / "two").mkdir()
    _, two = booted(tmp_path / "two")
    with pytest.raises(SettingsError, match=f"{A}, which has the same files as {B}, is the model in use"):
        two.remove_model(B, ask=Answers())
    assert not world.removed


def test_on_a_mac(tmp_path: Path) -> None:
    stack = mac_stack(tmp_path, World(wsl=False))
    for command in (stack.download_model, stack.use_model):
        with pytest.raises(SettingsError, match="a Mac can't run the local model"):
            command(A)


# The disk and Hugging Face


class Df:
    """Docker in WSL whose df says this."""

    def __init__(self, text: str, *, platform: str = "win32", mode: str = "wsl", code: int = 0) -> None:
        self.text, self.platform, self.mode, self.code, self.distro = text, platform, mode, code, "Ubuntu"

    def on_host(self, args: Any, **more: Any) -> Completed:
        return Completed(tuple(args), self.code, self.text, "")


@pytest.mark.parametrize(("docker", "file", "free"), [
    (Df("/dev/sdd 250 700\n/dev/sdd 250 700\n"), (260, 100), 110),     # the drive has less, and 10 are in the file
    (Df("/dev/sdd 250 700\n/dev/sdd 250 700\n"), (260, 900), 700),     # WSL's disk has less
    (Df("/dev/sdd 250 700\n/dev/sdd 250 700\n"), None, 700),
    (Df("/dev/sde 250 700\n/dev/sdd 250 700\n"), (260, 100), 700),     # Docker's data is on another disk
    (Df("/dev/sda 250 700\n/dev/sdb 1 2\n", platform="linux", mode="native"), (260, 100), 700),
    (Df("", code=1), (260, 100), None),
    (Df("no such option\n"), (260, 100), None),
    (Df("", mode="native"), (260, 100), 100),                          # Docker Desktop
    (Df("", mode="native"), None, None),
])
def test_free_space_looks_at_the_drive_under_wsl(docker: Any, file: tuple[int, int] | None, free: int | None) -> None:
    assert _disk.free_bytes(docker, lambda distro: file) == free


def test_an_unknown_distro_has_no_disk_file() -> None:
    assert _disk.windows_disk_file("no-such-distro") is None


def test_hugging_face_s_list() -> None:
    world = World()
    found = _hub.files(world, "org/x", "a" * 40)
    assert found == {"config.json": _hub.HubFile(1000, ""), "model.safetensors": _hub.HubFile(43 * GB, "c" * 64)}
    assert world.urls == [f"https://huggingface.co/api/models/org/x/tree/{'a' * 40}?recursive=true"]
    world.hub = [{"type": "file"}]
    with pytest.raises(ModelhearthError, match="list of org/x's files can't be read"):
        _hub.files(world, "org/x", "a" * 40)

    class Offline(World):
        def request(self, *args: Any, **more: Any) -> Any:
            raise NotRunning("no route")
    with pytest.raises(ModelhearthError, match="can't reach Hugging Face, where the model comes from: no route"):
        _hub.files(Offline(), "org/x", "a" * 40)

