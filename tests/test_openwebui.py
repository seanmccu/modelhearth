"""Open WebUI, installed at the end of modelhearth setup as an app of its own."""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest
from conftest import MINE
from stackworld import lines
from test_setup import SetupWorld, done_before, setup_stack

from modelhearth import _openwebui
from modelhearth._local import Ask
from modelhearth._project import payload
from modelhearth._report import Report
from modelhearth._settings import DEFAULTS, load_settings
from modelhearth._stack import Stack
from modelhearth._starter import switch_to_cloud

SHIPPED = payload("compose.open-webui.yaml")
VOLUME = "open-webui_data"


def up(tmp_path: Path, world: SetupWorld) -> Stack:
    """A set-up stack with its gateway running, and a config.toml of the user's."""
    config = tmp_path / "config.toml"
    if not config.is_file():
        config.write_text("")
    stack = setup_stack(tmp_path, world, None if world.wsl else "linux", load_settings(config))
    stack.start("litellm")
    return stack


def install(stack: Stack, ask: Ask = lambda question: pytest.fail(f"asked {question}")) -> Report:
    report = Report()
    stack._open_webui(True, ask, report)
    return report


def said(report: Report) -> str:
    return "\n".join(lines(report))


def files(tmp_path: Path, world: SetupWorld) -> dict[str, str]:
    """What is in its folder."""
    if world.wsl:
        return world.webui_files
    folder = tmp_path / "home" / "open-webui"
    return {p.name: p.read_text(encoding="utf-8") for p in folder.iterdir()} if folder.is_dir() else {}


@pytest.mark.parametrize("wsl", [True, False])
def test_it_gets_its_own_folder_project_and_key(tmp_path: Path, wsl: bool) -> None:
    world = SetupWorld(wsl=wsl)
    report = install(up(tmp_path, world))
    assert report.ok, said(report)
    made = files(tmp_path, world)
    assert made["compose.yaml"] == SHIPPED and set(made) == {"compose.yaml", ".env"}
    assert re.fullmatch(r"OPENAI_API_KEY=sk-made-openwebui\nWEBUI_SECRET_KEY=[0-9a-f]{64}\n", made[".env"])
    key = load_settings(tmp_path / "config.toml").key("openwebui")
    assert key is not None and key.models == ("local/*",)
    # Neither the key nor the secret is in a command line or in the output
    secret = made[".env"].split("=")[-1].strip()
    shown = said(report) + repr(world.calls)
    assert "sk-made" not in shown and secret not in shown
    if not wsl and sys.platform != "win32":
        assert (tmp_path / "home" / "open-webui" / ".env").stat().st_mode & 0o777 == 0o600


def test_the_shipped_file_is_for_this_computer_only() -> None:
    assert '"127.0.0.1:3000:8080"' in SHIPPED and re.search(r"image: \S+:v[\d.]+@sha256:[0-9a-f]{64}\n", SHIPPED)
    # ${OPENAI_API_KEY} would take the one in the user's shell before the one in .env
    assert "env_file: .env" in SHIPPED and not re.search(r"(?m)^[^#]*\$\{", SHIPPED)


def test_another_port_for_the_gateway(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = up(tmp_path, world)
    app = _openwebui.OpenWebUI(stack._docker, world, home=tmp_path, data_dir=tmp_path, free=lambda: None,
                               sleep=lambda s: None)
    app.install(lambda: "sk-x", 4100, Report())
    assert "http://litellm:4100/v1" in world.webui_files["compose.yaml"]


def test_cloud_models_only(tmp_path: Path) -> None:
    """Its key may use every cloud model, since there is no local one."""
    world = SetupWorld()
    switch_to_cloud(tmp_path / "config.toml", DEFAULTS)
    stack = up(tmp_path, world)
    report = install(stack)
    assert report.ok and "the local model isn't running" not in said(report), said(report)
    assert world.keys["sk-made-openwebui"] == [m.name for m in stack.settings.litellm.models if m.cloud] != []


def test_the_offer(tmp_path: Path) -> None:
    """No terminal: nothing. A no is remembered. Nobody is asked before the gateway runs."""
    world = SetupWorld()
    stack = up(tmp_path, world)
    asked: list[str] = []

    def answer(reply: bool | None) -> Ask:
        return lambda question: asked.append(question) or reply    # type: ignore[func-returns-value]

    def offer(reply: bool | None) -> str:
        report = Report()
        stack._open_webui(False, answer(reply), report)
        assert report.ok
        return said(report)
    stack.stop("litellm")
    assert "after modelhearth start: modelhearth setup --open-webui" in offer(True) and not asked
    stack.start("litellm")
    assert offer(None) == "" and len(asked) == 1 and "1.5 GB" in asked[0] and "6.0 GB on the disk" in asked[0]
    assert "to install it later: modelhearth setup --open-webui" in offer(False) and len(asked) == 2
    assert offer(True) == "" and len(asked) == 2 and not world.webui_files
    assert install(stack).ok and world.containers                     # the switch still installs it
    assert offer(True) == "" and len(asked) == 2


def test_setup_with_the_switch_starts_the_gateway(tmp_path: Path) -> None:
    """For a script: nothing is asked, and only what Open WebUI needs is started."""
    world = SetupWorld(wsl=False)
    world.vllm_up = False
    shutil.copytree(MINE.parent, tmp_path, dirs_exist_ok=True)
    stack = setup_stack(tmp_path, world, "linux", load_settings(tmp_path / "config.toml"))
    done_before(tmp_path)
    report = stack.setup(open_webui=True)
    assert report.ok and world.containers and world.running == {"litellm", "db"}, said(report)
    assert "the local model isn't running, so it can't answer there yet: modelhearth start" in said(report)


def test_not_without_a_model_to_talk_to(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = up(tmp_path, world)
    report = stack.setup(open_webui=True, skip_model=True)
    assert not report.ok and "Open WebUI isn't installed: it needs the rest first" in said(report)
    assert not world.webui_files


def test_not_before_the_rest_is_set_up(tmp_path: Path) -> None:
    world = SetupWorld()
    world.distros = []
    report = setup_stack(tmp_path, world).setup(open_webui=True)
    assert not report.ok and "Open WebUI isn't installed: it needs the rest first" in said(report)
    assert not world.webui_files


@pytest.mark.parametrize("row", [
    ("open-webui-open-webui-1", "ghcr.io/open-webui/open-webui:v0.14.0", "running", "open-webui", "/mnt/c/elsewhere"),
    ("chat", "ghcr.io/open-webui/open-webui:main", "exited", "", ""),
    ("modelhearth-openwebui-1", "91698f9fdb11", "exited", "modelhearth", "/x")])
def test_another_one_is_left_alone(tmp_path: Path, row: tuple[str, str, str, str, str]) -> None:
    """From the recipe, from its own instructions, or from an older modelhearth."""
    world = SetupWorld()
    stack = up(tmp_path, world)
    world.containers = [row]
    report = install(stack)
    assert report.ok and f"has an Open WebUI already (the container {row[0]})" in said(report)
    assert world.containers == [row] and not world.webui_files and stack._settings.key("openwebui") is None
    asked = Report()
    stack._open_webui(False, lambda question: pytest.fail("asked"), asked)
    assert not asked.lines


def test_run_again_it_changes_nothing(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = up(tmp_path, world)
    assert install(stack).ok
    before = dict(world.webui_files), list(world.containers), dict(world.keys)
    assert "installed already, in /home/me/open-webui" in said(install(stack))
    world.containers[0] = (*world.containers[0][:2], "exited", *world.containers[0][3:])
    assert "docker start open-webui-open-webui-1" in said(install(stack))
    assert (world.webui_files, world.keys) == (before[0], before[2]) and len(world.containers) == 1


def test_it_goes_on_where_it_stopped(tmp_path: Path) -> None:
    """A download that failed keeps the key and the secret, and the next run uses them."""
    world = SetupWorld()
    world.webui_code = 1
    stack = up(tmp_path, world)
    report = install(stack)
    assert not report.ok and "Docker couldn't start it" in said(report)
    assert "The rest of modelhearth is set up. To try Open WebUI again: modelhearth setup --open-webui" in said(report)
    before = dict(world.webui_files)
    world.webui_code = 0
    assert install(stack).ok and world.webui_files == before and world.containers
    # Stopped between the two files: the key that was made is used
    world.containers, world.webui_files = [], {"compose.yaml": before["compose.yaml"]}
    stack._settings = load_settings(tmp_path / "config.toml")
    assert install(stack).ok and "OPENAI_API_KEY=sk-made-openwebui\n" in world.webui_files[".env"]


@pytest.mark.parametrize(("change", "problem"), [
    ({"webui_files": {"README.md": "a clone of its repo"}}, "/home/me/open-webui is there already"),
    ({"webui_files": {"compose.yaml": "services: {}"}}, "/home/me/open-webui is there already"),
    ({"volumes": {VOLUME}}, f"docker volume rm {VOLUME}"),
    ({"on_3000": True}, "another program answers on http://localhost:3000"),
    ({"webui_healthy": False}, "it doesn't answer on http://localhost:3000 yet")])
def test_what_it_stops_on(tmp_path: Path, change: dict[str, object], problem: str) -> None:
    world = SetupWorld()
    stack = up(tmp_path, world)
    for name, value in change.items():
        setattr(world, name, value)
    files_before = dict(world.webui_files)
    report = install(stack)
    assert not report.ok and problem in said(report), said(report)
    if "webui_healthy" not in change:
        assert world.webui_files == files_before and not world.containers


def test_not_enough_disk_space(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = up(tmp_path, world)
    stack._free = lambda: 7 * 10**9
    report = install(stack)
    assert "not enough disk space: this needs 6.0 GB" in said(report) and not world.webui_files


def test_a_file_where_its_folder_goes(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    stack = up(tmp_path, world)
    (tmp_path / "home" / "open-webui").write_text("x")
    assert "is there already and isn't from modelhearth" in said(install(stack))
