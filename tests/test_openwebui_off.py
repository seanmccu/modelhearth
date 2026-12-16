"""A stack with Open WebUI turned off ([openwebui] enabled): setup's question and switch, and what every command
leaves out. Its container, key and data from before stay."""

from __future__ import annotations

import argparse
import io
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import MINE, FakeRunner
from stackworld import SETTINGS, World, cloud_only, lines, make
from test_setup import SetupWorld, setup_stack

from modelhearth import Completed, ModelhearthError, NotRunning, Settings, SettingsError, _tailnet, cli, load_settings

OFF = replace(SETTINGS, openwebui=replace(SETTINGS.openwebui, enabled=False))
LEFT_OUT = "Open WebUI is off (openwebui.enabled), so this stack runs without it"


def text(report: object) -> str:
    return "\n".join(lines(report))


def state(tmp_path: Path, world: World, settings: Settings = OFF) -> tuple[str, str]:
    status = make(tmp_path, world, settings).status()[2]
    return status.state, status.detail


# The setting


def test_it_is_on_by_default_and_a_variable_turns_it_off(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_settings().openwebui.enabled
    monkeypatch.setenv("MODELHEARTH_OPENWEBUI_ENABLED", "false")
    assert not load_settings().openwebui.enabled


def test_what_it_needs_is_not_checked_while_it_is_off(tmp_path: Path) -> None:
    """A cloud-only list without a key of one's own for Open WebUI (the defaults' names local/*), and its port."""
    (tmp_path / "models.toml").write_text('[[model]]\nname = "cloud/x"\nopenrouter = "a/b"\ncontext = 1\n'
                                          "output = 1\n", encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text("[openwebui]\nenabled = false\n[litellm]\nport = 3000\n", encoding="utf-8")
    assert load_settings(config).clients == ()
    config.write_text("[litellm]\nport = 3000\n", encoding="utf-8")
    with pytest.raises(SettingsError) as e:
        load_settings(config)
    assert len(e.value.problems) == 2


# The parts


def test_start_and_test_leave_it_out_without_skip(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world, OFF)
    report = stack.start(skip={"model"})
    assert report.ok and LEFT_OUT in text(report), text(report)
    assert "openwebui" not in world.created and {"db", "litellm"} <= world.running
    assert "sk-made-opencode" in world.keys and "sk-made-openwebui" not in world.keys
    report = stack.test(skip={"model"})
    assert report.ok and LEFT_OUT in text(report) and "Open WebUI on" not in text(report), text(report)
    assert "no key for openwebui" not in text(report)
    with pytest.raises(NotRunning, match="no key for openwebui: Open WebUI is off"):
        stack.client_key("openwebui")
    assert LEFT_OUT not in text(stack.start(skip={"model", "openwebui"}))   # left out by --skip already


def test_restart_explains(tmp_path: Path) -> None:
    world = World()
    with pytest.raises(SettingsError, match="Open WebUI is off .*setup --openwebui yes turns it on"):
        make(tmp_path, world, OFF).restart("openwebui")
    assert not world.calls


def test_without_another_client_start_says_how_to_add_one(tmp_path: Path) -> None:
    litellm = replace(OFF.litellm, clients=tuple(c for c in OFF.litellm.clients if c.name == "openwebui"))
    world = World()
    stack = make(tmp_path, world, replace(OFF, litellm=litellm))
    report = stack.start(skip={"model"})
    assert report.ok and "none to make: add a [litellm.keys.<name>] table" in text(report)
    assert stack.test(skip={"model"}).ok and world.keys == {}


def test_turning_it_off_and_on_keeps_its_key_and_data(tmp_path: Path) -> None:
    world = World()
    assert make(tmp_path, world).start(skip={"model"}).ok
    key = make(tmp_path, world).client_key("openwebui")
    secret = (tmp_path / "openwebui" / "secret_key").read_text()

    off = make(tmp_path, world, OFF)
    found, detail = state(tmp_path, world)
    assert found == "running" and "still running (modelhearth stop --skip model,litellm)" in detail
    assert off.start(skip={"model"}).ok and "openwebui" in world.running   # start stops nothing
    assert off.stop(skip={"model", "litellm"}).ok and "openwebui" not in world.running
    assert state(tmp_path, world) == ("off", "turned off (openwebui.enabled)")
    assert off.client_key("openwebui") == key and key in world.keys

    made = world.made
    on = make(tmp_path, world)
    assert on.start(skip={"model"}).ok and "openwebui" in world.running
    assert world.made == made and on.client_key("openwebui") == key
    assert (tmp_path / "openwebui" / "secret_key").read_text() == secret
    assert "modelhearth_openwebui" in world.volumes
    assert not any("down" in c or c[1:3] == ("volume", "rm") for c in world.calls)


def test_status_when_docker_does_not_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = make(tmp_path, World(), OFF)

    def down() -> None:
        raise NotRunning("no Docker")
    monkeypatch.setattr(stack, "_compose", down)
    assert stack._openwebui_status().state == "off"


def test_share_leaves_it_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_tailnet, "tailscale_exe", lambda: "tailscale")
    runner = FakeRunner({("tailscale", "serve", "status"): Completed((), 0, "{}", "")})
    _tailnet.share(runner, OFF)
    shared = [c for c in runner.calls if "--bg" in c]
    assert len(shared) == 1 and "--http=4000" in shared[0]
    _tailnet.unshare(runner, OFF)   # a share from before it was turned off still goes
    assert ("tailscale", "serve", "--https=8443", "off") in runner.calls
    with pytest.raises(ModelhearthError, match=r"litellm_http_port is empty and Open WebUI is off"):
        _tailnet.share(runner, replace(OFF, tailnet=replace(OFF.tailnet, litellm_port=None)))


def test_setup_does_not_download_its_image(tmp_path: Path) -> None:
    world = SetupWorld()
    world.missing_images = {SETTINGS.litellm.image.pinned, SETTINGS.openwebui.image.pinned}
    report = setup_stack(tmp_path, world, settings=cloud_only(OFF)).setup()
    assert report.ok, text(report)
    assert world.pulls == [SETTINGS.litellm.image.pinned]
    assert "setting up LiteLLM only" in text(report) and "so not its image" in text(report)


# setup's question and --openwebui


def _args(models: str | None = None, openwebui: str | None = None, config: Path | None = None) -> argparse.Namespace:
    return argparse.Namespace(models=models, openwebui=openwebui, config=config, defaults=None)


def answer(monkeypatch: pytest.MonkeyPatch, *answers: str) -> None:
    """In a terminal, with these answers and no other question."""
    left = iter(answers)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_on_a_mac", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt: next(left))


def test_a_first_setup_asks_and_writes_no(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answer(monkeypatch, "local", "no")
    out = io.StringIO()
    settings, ask_key = cli._setup_settings(_args(), out)
    assert not settings.openwebui.enabled and not ask_key and settings.local_model is not None
    assert tomllib.loads((home / "config.toml").read_text()) == {"openwebui": {"enabled": False}}
    assert f"enabled = false under [openwebui] in {home / 'config.toml'}" in out.getvalue()
    answer(monkeypatch)   # asked once
    assert not cli._setup_settings(_args(), io.StringIO())[0].openwebui.enabled


def test_yes_is_the_default_so_nothing_is_written(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answer(monkeypatch, "local", "yes")
    assert cli._setup_settings(_args(), io.StringIO())[0].openwebui.enabled
    assert not (home / "config.toml").exists()


def test_no_goes_into_the_cloud_starter(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answer(monkeypatch, "n")
    settings, ask_key = cli._setup_settings(_args("cloud"), io.StringIO())
    assert ask_key and settings.local_model is None and not settings.openwebui.enabled
    assert "[litellm.keys.openwebui]" in (home / "config.toml").read_text()   # for when it's on again


def test_the_switch_answers_for_a_script_and_changes_it_later(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    config = home / "config.toml"
    config.write_text('# mine\n[openwebui]\nport = 3001   # moved\n[wsl]\nmemory = "8GB"\n')
    assert not cli._setup_settings(_args(openwebui="no"), io.StringIO())[0].openwebui.enabled
    assert config.read_text() == ('# mine\n[openwebui]\nenabled = false\nport = 3001   # moved\n[wsl]\n'
                                  'memory = "8GB"\n')
    before = config.read_text()
    assert not cli._setup_settings(_args(openwebui="no"), io.StringIO())[0].openwebui.enabled
    assert config.read_text() == before
    assert cli._setup_settings(_args(openwebui="yes"), io.StringIO())[0].openwebui.enabled
    assert config.read_text() == before.replace("false", "true")


def test_the_switch_does_not_fight_a_variable(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELHEARTH_OPENWEBUI_ENABLED", "true")
    with pytest.raises(SettingsError, match="MODELHEARTH_OPENWEBUI_ENABLED is true, which wins over"):
        cli._setup_settings(_args("local", "no"), io.StringIO())
    assert not (home / "config.toml").exists()


def test_the_config_command_shows_it() -> None:
    out = io.StringIO()
    assert cli.main(["--config", str(MINE), "config", "--json"], out=out) == 0
    assert json.loads(out.getvalue())["openwebui"]["enabled"] is True
