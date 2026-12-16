"""LiteLLM through modelhearth: the compose file, start, keys, the smoke test, status and stop, against a fake
Docker engine and a fake LiteLLM."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from stackworld import PINNED, SETTINGS, World, lines, make

from modelhearth._compose import render
from modelhearth._docker import Docker, parse_ps
from modelhearth._errors import ModelhearthError, NotRunning
from modelhearth._litellm import SecretStore, parse_env
from modelhearth._report import Report
from modelhearth._settings import DockerSettings
from modelhearth._stack import Stack


def test_compose_file_has_no_host_paths_and_escapes_dollars() -> None:
    text = render(SETTINGS, {"LITELLM_MASTER_KEY": "sk-a$b", "DATABASE_URL": "old"}, "p$w", None)
    data = json.loads(text)
    assert data["name"] == "modelhearth"
    db, litellm = data["services"]["db"], data["services"]["litellm"]
    assert db["image"] == SETTINGS.litellm.postgres_image.pinned and litellm["image"] == PINNED
    assert db["volumes"] == ["litellm-db:/var/lib/postgresql/data"]
    assert db["environment"]["POSTGRES_PASSWORD"] == "p$$w"
    assert litellm["environment"]["LITELLM_MASTER_KEY"] == "sk-a$$b"
    # On the project's network, not the host's: by service name, published on loopback only
    assert "network_mode" not in litellm
    assert litellm["environment"]["MODEL_API_BASE"] == "http://model:8000/v1"
    assert litellm["environment"]["MODEL_API_KEY"] == "none"
    assert litellm["environment"]["DATABASE_URL"] == "postgresql://litellm:p$$w@db:5432/litellm"
    assert litellm["ports"] == ["127.0.0.1:4000:4000", "[::1]:4000:4000"]
    assert db["ports"] == ["127.0.0.1:5433:5432"]
    assert '"model_list"' in data["configs"]["litellm-config"]["content"]
    assert litellm["command"][-3:] == ["0.0.0.0", "--port", "4000"]
    for service in data["services"].values():
        for mount in service.get("volumes", []):
            assert mount.split(":")[0] in data["volumes"], mount   # named volumes only, never a host path


def test_docker_modes() -> None:
    world = World()
    linux = Docker(world, DockerSettings("auto", "Ubuntu", None, None), platform="linux")
    assert linux.argv(["ps"]) == ["docker", "ps"]
    windows = Docker(world, DockerSettings("auto", "Ubuntu", None, None), platform="win32", which=lambda n: None)
    assert windows.argv(["ps"]) == ["wsl.exe", "-d", "Ubuntu", "--exec", "docker", "ps"]
    desktop = Docker(world, DockerSettings("auto", "Ubuntu", None, None), platform="win32", which=lambda n: "docker")
    assert desktop.mode == "native"
    with pytest.raises(ModelhearthError, match="Windows only"):
        _ = Docker(world, DockerSettings("wsl", "Ubuntu", None, None), platform="darwin").mode


def test_compose_ps_both_formats() -> None:
    row = {"ID": "a", "Service": "litellm", "State": "running", "Health": "healthy"}
    assert parse_ps(json.dumps(row) + "\n") == parse_ps(json.dumps([row]))
    assert parse_ps("")[:1] == []
    assert parse_ps(json.dumps(row))[0].state == "running"


def test_first_start_makes_secrets_and_keys(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world)
    report = stack.start("litellm")
    assert report.ok, lines(report)
    env = parse_env((tmp_path / "litellm" / "litellm.env").read_text())
    assert env["LITELLM_MASTER_KEY"].startswith("sk-") and "DATABASE_URL" not in env
    assert world.made == len(SETTINGS.keys)
    for client in SETTINGS.keys:
        assert stack.client_key(client.name) == f"sk-made-{client.name}"
    assert any(env["LITELLM_MASTER_KEY"] in text for text in world.inputs)   # secrets go in on stdin, not a file
    text = "\n".join(lines(report))
    assert "running the pinned image" in text and "no OpenRouter key yet" in text

    world.made = 0
    again = stack.start("litellm")
    assert again.ok and world.made == 0
    assert any("ok opencode: $10 a month" in line for line in lines(again))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no modes: the user's folder protects it")
def test_only_the_user_can_read_the_home_folder(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o755)
    SecretStore(home).ensure(Report())
    modes = {str(p.relative_to(tmp_path)): p.stat().st_mode & 0o777 for p in (home, *home.rglob("*"))}
    assert modes == {"home": 0o700, "home/litellm": 0o700, "home/litellm/keys": 0o700, "home/litellm/db.env": 0o600,
                     "home/litellm/litellm.env": 0o600}


def test_without_a_client_start_says_how_to_add_one(tmp_path: Path) -> None:
    """The defaults have no client keys."""
    world = World()
    stack = make(tmp_path, world, replace(SETTINGS, keys=()))
    report = stack.start("litellm")
    assert report.ok and any("modelhearth key add NAME" in line for line in lines(report))
    tested = stack.test("litellm")
    assert tested.ok and world.keys == {}
    assert any("no key may use a local model" in line for line in lines(tested))


def test_start_leaves_no_part_to_the_scripts(tmp_path: Path) -> None:
    report = make(tmp_path, World()).start("litellm")
    text = "\n".join(lines(report))
    assert report.ok, text
    assert "not in modelhearth yet" not in text and ".ps1" not in text


def test_start_reports_a_gateway_that_never_gets_ready(tmp_path: Path) -> None:
    world = World()
    world.ready = False
    stack = make(tmp_path, world)
    report = stack.start("litellm")
    assert not report.ok
    assert any("didn't become ready" in line for line in lines(report))
    assert any("litellm log line" in line for line in lines(report))


def test_a_wrong_image_fails(tmp_path: Path) -> None:
    world = World()
    world.image_digests = ["ghcr.io/berriai/litellm@sha256:" + "0" * 64]
    report = make(tmp_path, world).start("litellm")
    assert not report.ok and any("doesn't match litellm.image" in line for line in lines(report))


def test_client_key_before_the_first_start(tmp_path: Path) -> None:
    with pytest.raises(NotRunning, match="no key for opencode yet"):
        make(tmp_path, World()).client_key("opencode")


def _started(tmp_path: Path, world: World, *, cloud: bool = True) -> Stack:
    stack = make(tmp_path, world)
    assert stack.start("litellm").ok
    if cloud:
        path = tmp_path / "litellm" / "litellm.env"
        path.write_text(path.read_text() + "OPENROUTER_API_KEY=or-key\n")
    return stack


def test_smoke_test(tmp_path: Path) -> None:
    world = World()
    stack = _started(tmp_path, world)
    report = stack.test("litellm")
    text = "\n".join(lines(report))
    assert report.ok, text
    assert "requests without a key are refused" in text
    assert "key opencode allows exactly" in text
    assert 'chat through LiteLLM to local/qwen4-35b-a3b: "ready"' in text and \
        "tool call through LiteLLM to local/qwen4-35b-a3b: search_web" in text
    assert 'cloud/glm-5.3 (through OpenRouter): "ready"' in text
    assert "key brother is refused cloud/deepseek-v4-pro-0813 (401)" in text


def test_smoke_test_failures(tmp_path: Path) -> None:
    world = World()
    stack = _started(tmp_path, world)
    world.cloud_ok = False
    world.vllm_up = False
    world.keys["sk-made-zeroclaw"] = ["local/qwen4-35b-a3b"]
    report = stack.test("litellm")
    text = "\n".join(lines(report))
    assert not report.ok
    assert "FAIL key zeroclaw allows: local/qwen4-35b-a3b (keys.zeroclaw.models:" in text
    assert "FAIL cloud/glm-5.3 failed: HTTP 404" in text
    assert "!! the local model isn't answering on :8000" in text


def test_test_before_the_first_start(tmp_path: Path) -> None:
    report = make(tmp_path, World()).test("litellm")
    assert not report.ok and any("not set up yet" in line for line in lines(report))


def test_status_and_stop(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world)
    assert [s.state for s in stack.status()][1] == "missing"
    assert stack.start("litellm").ok
    statuses = {s.part.value: s for s in stack.status()}
    assert statuses["litellm"].state == "running" and statuses["model"].state == "running"
    assert "not this stack's container" in statuses["model"].detail
    assert stack.stop("litellm").ok
    assert any(c[-3:] == ("stop", "litellm", "db") for c in world.calls)
    assert not any("model" in c for c in world.calls if "stop" in c)
    assert {s.part.value: s for s in stack.status()}["litellm"].state == "stopped"
