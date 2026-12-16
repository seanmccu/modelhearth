"""A stack on a Mac: no NVIDIA GPU, so it leaves vLLM out, even with the local model in its model list."""

from __future__ import annotations

from pathlib import Path

import pytest
from stackworld import World, lines, make

from modelhearth._docker import Docker
from modelhearth._errors import SettingsError
from modelhearth._settings import DockerSettings
from modelhearth._stack import Stack

MAC = "a Mac can't run the local model (it needs an NVIDIA GPU), so this stack runs without one"


def mac_stack(tmp_path: Path, world: World) -> Stack:
    stack = make(tmp_path, world)
    stack._docker = Docker(world, DockerSettings("native", "Ubuntu", None, None), platform="darwin",
                           spawn=world.spawn)
    return stack


def test_start_and_test_leave_vllm_out(tmp_path: Path) -> None:
    world = World(wsl=False)
    world.vllm_up = False
    world.model_in_volume = False
    s = mac_stack(tmp_path, world)
    report = s.start()
    text = "\n".join(lines(report))
    assert report.ok, text
    assert MAC in text
    assert "model" not in world.running and {"db", "litellm"} <= world.running
    assert "modelhearth setup downloads them" not in text
    text = "\n".join(lines(s.test()))
    assert MAC in text and "vLLM on" not in text


def test_status_says_vllm_is_off(tmp_path: Path) -> None:
    world = World(wsl=False)
    world.vllm_up = False
    status = mac_stack(tmp_path, world).status()[0]
    assert (status.state, status.detail) == ("off", "a Mac can't run the local model (no NVIDIA GPU)")


def test_restart_vllm_explains(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="a Mac can't run the local model"):
        mac_stack(tmp_path, World(wsl=False)).restart("model")


def test_naming_the_local_model_is_an_error(tmp_path: Path) -> None:
    """Left out it is skipped, but a script that asks for it should hear that it isn't there."""
    s = mac_stack(tmp_path, World(wsl=False))
    for command in (s.start, s.test):
        with pytest.raises(SettingsError, match="a Mac can't run the local model"):
            command("model")
