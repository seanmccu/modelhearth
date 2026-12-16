"""A stack with no local model in its model list leaves vLLM out."""

from __future__ import annotations

from pathlib import Path

import pytest
from stackworld import World, cloud_only, lines, make

from modelhearth._errors import SettingsError
from modelhearth._stack import Stack


def stack(tmp_path: Path, world: World) -> Stack:
    return make(tmp_path, world, cloud_only())


def test_start_and_test_leave_vllm_out(tmp_path: Path) -> None:
    world = World()
    world.vllm_up = False
    s = stack(tmp_path, world)
    report = s.start()
    text = "\n".join(lines(report))
    assert report.ok, text
    assert "there is no local model in the model list" in text
    assert "model" not in world.running and {"db", "litellm"} <= world.running
    path = tmp_path / "litellm" / "litellm.env"
    path.write_text(path.read_text() + "OPENROUTER_API_KEY=or-key\n")
    report = s.test()
    text = "\n".join(lines(report))
    assert "vLLM on" not in text
    assert "no local model in the model list (cloud-only), so no chat through to one" in text
    assert 'cloud/glm-5.3 (through OpenRouter): "ready"' in text
    assert "the local model isn't answering" not in text


def test_status_says_vllm_is_off(tmp_path: Path) -> None:
    world = World()
    world.vllm_up = False
    status = stack(tmp_path, world).status()[0]
    assert (status.state, status.detail) == ("off", "no local model in the model list (cloud-only)")


def test_restart_vllm_explains(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="no local model in the model list"):
        stack(tmp_path, World()).restart("model")


def test_stop_still_stops_a_vllm_left_from_before(tmp_path: Path) -> None:
    world = World()
    s = stack(tmp_path, world)
    report = s.stop()
    assert report.ok and any("The local model" in line for line in lines(report))


def test_naming_the_local_model_is_an_error(tmp_path: Path) -> None:
    """Left out it is skipped, but a script that asks for it should hear that it isn't there."""
    s = stack(tmp_path, World())
    for command in (s.start, s.test):
        with pytest.raises(SettingsError, match="no local model in the model list"):
            command("model")
