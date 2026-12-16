"""modelhearth model use: switching between the model list's local models."""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import MINE
from stackworld import SERVED, VLLM_PINNED, World, cloud_only, lines, make

from modelhearth import _userconfig
from modelhearth._docker import repo_digest
from modelhearth._errors import ModelhearthError, SettingsError
from modelhearth._litellm import SecretStore
from modelhearth._report import Report
from modelhearth._server import ModelServer
from modelhearth._settings import Settings, load_settings
from modelhearth._stack import Stack

A, B = "local/qwen4-35b-a3b", "local/qwen4-small"


def two_models(folder: Path) -> Settings:
    """The test settings with a second local model, in a folder of their own."""
    folder.mkdir()
    shutil.copyfile(MINE, folder / "config.toml")
    text = (MINE.parent / "models.toml").read_text(encoding="utf-8")
    entry = text[text.index("[[model]]"):text.index("[model.expert_cache]")]
    (folder / "models.toml").write_text(f"{text}\n{entry.replace(A, B)}", encoding="utf-8")
    return load_settings(folder / "config.toml", environ={})


def write(config: Path, name: str) -> None:
    _userconfig.write(config, "model", "use", name, "modelhearth restart model")


def booted(tmp_path: Path, **state: object) -> tuple[World, Stack]:
    """A stack that runs the first model, with LiteLLM up."""
    world = World()
    world.vllm_up, world.boot_after = False, 3
    stack = make(tmp_path / "data", world, two_models(tmp_path / "mine"))
    assert stack.start().ok
    record = tmp_path / "data" / "vllm" / "revisions" / SERVED.folder     # both models are the same files
    record.parent.mkdir(parents=True)
    record.write_text(SERVED.revision + "\n")
    world.calls.clear()
    for name, value in state.items():
        setattr(world, name, value)
    return world, stack


def in_use(stack: Stack) -> str:
    model = stack.settings.local_model
    assert model is not None
    return model.name


def test_use_switches_the_model_and_litellm(tmp_path: Path) -> None:
    world, stack = booted(tmp_path)
    report = stack.use_model(B)
    text = "\n".join(lines(report))
    assert report.ok, text
    config = tmp_path / "mine" / "config.toml"
    assert tomllib.loads(config.read_text(encoding="utf-8"))["model"]["use"] == B
    assert in_use(stack) == B and in_use(Stack(load_settings(config, environ={}))) == B
    stopped = next(i for i, c in enumerate(world.calls) if c[-2:] == ("stop", "model"))
    started = next(i for i, c in enumerate(world.calls) if "up" in c and c[-1] == "model")
    gateway = next(i for i, c in enumerate(world.calls) if "up" in c and c[-1] == "litellm")
    assert stopped < started < gateway
    # LiteLLM offers the new one and local/default, not the old one
    services = json.loads(world.inputs[-1])
    offered = [m["model_name"] for m in json.loads(
        next(iter(services["configs"].values()))["content"])["model_list"]]
    assert offered[:2] == ["local/default", B] and A not in offered
    assert {s.part.value: s for s in stack.status()}["model"].detail == f"{B} on vLLM"
    # A key for local/* has it by its own name
    assert "chat: $10 a month, models: " + B + "" in text
    assert [B] in world.keys.values() and [A, B] not in world.keys.values()


def test_restart_litellm_gives_the_keys_the_model_in_use(tmp_path: Path) -> None:
    """After [model] use was changed by hand."""
    world, stack = booted(tmp_path)
    config = tmp_path / "mine" / "config.toml"
    write(config, B)
    changed = make(tmp_path / "data", world, load_settings(config, environ={}))
    assert changed.restart("litellm").ok
    assert [B] in world.keys.values()


def test_a_key_names_the_model_in_use_once(tmp_path: Path) -> None:
    s = two_models(tmp_path / "mine")
    client = s.keys[0]
    assert s.key_models(client) == (A,)
    assert s.key_models(replace(client, models=("local/default", "local/*", A, "cloud/x"))) == \
        ("local/default", A, "cloud/x")


def test_the_old_settings_say_another_model_runs(tmp_path: Path) -> None:
    """Switched by hand in config.toml: start and status say what runs, and don't restart it by themselves."""
    world, stack = booted(tmp_path)
    other = replace(stack.settings, model=replace(stack.settings.model, use=B))
    later = make(tmp_path / "data", world, other)
    detail = {s.part.value: s for s in later.status()}["model"].detail
    assert detail == f"{A} on vLLM, not {B} on vLLM, the model in use (modelhearth restart model)"
    started = "\n".join(lines(later.start("model")))
    assert f"{A} on vLLM runs, not {B} on vLLM, the model in use" in started
    assert not any("up" in c and c[-1] == "model" for c in world.calls)


def test_use_without_the_model_changes_nothing(tmp_path: Path) -> None:
    world, stack = booted(tmp_path)
    before = (tmp_path / "mine" / "config.toml").read_bytes()
    record = tmp_path / "data" / "vllm" / "revisions" / SERVED.folder

    def refused(why: str, name: str = B) -> None:
        report = stack.use_model(name)
        text = "\n".join(lines(report))
        assert not report.ok and why in text and f"nothing changed: {A} stays in use" in text
        assert (tmp_path / "mine" / "config.toml").read_bytes() == before and in_use(stack) == A
        assert not any(c[-2:] == ("stop", "model") for c in world.calls)
    world.ext_head = "0" * 40
    refused(f"vllm.extension.commit is {stack.settings.vllm.extension.commit[:12]}: modelhearth model download {A}", A)
    record.write_text("another revision\n")
    refused(f"{B} isn't on this computer yet: modelhearth model download {B}")
    record.write_text(SERVED.revision + "\n")
    world.missing.add(VLLM_PINNED)
    refused(f"{B} isn't on this computer yet: modelhearth model download {B}")


def test_a_model_that_does_not_start_says_how_to_go_back(tmp_path: Path) -> None:
    _, stack = booted(tmp_path, vllm_dies=True, boot_after=99)
    report = stack.use_model(B)
    text = "\n".join(lines(report))
    assert not report.ok and "the container stopped" in text and f"to go back: modelhearth model use {A}" in text


def test_an_error_halfway_says_how_to_go_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, stack = booted(tmp_path)

    def fail(self: ModelServer, r: Report, *, recreate: bool = False) -> bool:
        raise ModelhearthError("the port is taken")
    monkeypatch.setattr(ModelServer, "launch", fail)
    report = stack.use_model(B)
    text = "\n".join(lines(report))
    assert not report.ok and "the port is taken" in text and f"to go back: modelhearth model use {A}" in text


def test_use_does_not_put_an_unread_model_list_in_use(tmp_path: Path) -> None:
    unread = tmp_path / "models.toml"
    unread.write_text("", encoding="utf-8")
    with pytest.raises(SettingsError, match="isn't in use, since there's no config.toml beside it"):
        _userconfig.check_list(tmp_path / "config.toml", tmp_path / "defaults" / "models.toml", "modelhearth model use")
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    _userconfig.check_list(tmp_path / "config.toml", unread, "modelhearth model use")


@pytest.mark.parametrize("written", ["org/x@sha256:1", "docker.io/org/x@sha256:1", "org/x:tag@sha256:1",
                                     "docker.io/org/x:tag@sha256:1"])
def test_an_image_is_compared_the_way_docker_lists_it(written: str) -> None:
    assert repo_digest(written) == "org/x@sha256:1"
    assert repo_digest("localhost:5000/x@sha256:1") == "localhost:5000/x@sha256:1"
    assert repo_digest("modelhearth-basalt:0.7.3-abc") == "modelhearth-basalt:0.7.3-abc"


def test_use_leaves_a_stopped_litellm_alone(tmp_path: Path) -> None:
    world, stack = booted(tmp_path)
    world.running.discard("litellm")
    assert stack.use_model(B).ok and "litellm" not in world.running


def test_use_refuses_what_it_can_not_run(tmp_path: Path) -> None:
    _, stack = booted(tmp_path)
    with pytest.raises(SettingsError, match=f"local/nope isn't a local model in .*it has {A}, {B}"):
        stack.use_model("local/nope")
    with pytest.raises(SettingsError, match="cloud/glm-5.3 isn't a local model"):
        stack.use_model("cloud/glm-5.3")
    with pytest.raises(SettingsError, match="it has none"):
        make(tmp_path / "cloud", World(), cloud_only()).use_model(B)


@pytest.mark.parametrize(("text", "expected"), [
    ("", f'[model]\nuse = "{B}"\n'),
    ('[wsl]\nmemory = "8GB"\n', f'[wsl]\nmemory = "8GB"\n\n[model]\nuse = "{B}"\n'),
    ("[model]\nport = 8001   # mine\n\n[wsl]\n", f'[model]\nuse = "{B}"\nport = 8001   # mine\n\n[wsl]\n'),
    (f'[model]   # one\nport = 1\nuse = "{A}"   # two\n[wsl]\n',
     f'[model]   # one\nport = 1\nuse = "{B}"   # two\n[wsl]\n'),
    ("[model]\nuse = ''\n", f'[model]\nuse = "{B}"\n'),
    ("[model]", f'[model]\nuse = "{B}"'),
    (f'model.use = "{A}"\n', None),                 # written another way: left for the user
    ('model = {port = 1}\n', None),
])
def test_the_setting_goes_in_and_the_rest_stays(text: str, expected: str | None) -> None:
    assert _userconfig.with_setting(text, "model", "use", B) == expected


def test_write_makes_the_file_and_keeps_its_line_endings(tmp_path: Path) -> None:
    config = tmp_path / "new" / "config.toml"
    write(config, A)
    assert tomllib.loads(config.read_text(encoding="utf-8")) == {"model": {"use": A}}
    config.write_bytes(b"[model]\r\nport = 1\r\n")
    write(config, B)
    assert config.read_bytes() == f'[model]\r\nuse = "{B}"\r\nport = 1\r\n'.encode()
    config.write_text(f'model.use = "{A}"\n', encoding="utf-8")
    with pytest.raises(SettingsError, match="can't change .* safely"):
        write(config, B)


def test_local_default_needs_a_local_model(tmp_path: Path) -> None:
    (tmp_path / "models.toml").write_text('[[model]]\nname = "cloud/x"\nopenrouter = "a/b"\ncontext = 1\n'
                                          "output = 1\n", encoding="utf-8")
    (tmp_path / "config.toml").write_text('[keys.chat]\nbudget = 1\nmodels = ["local/*"]\n',
                                          encoding="utf-8")
    with pytest.raises(SettingsError, match=r"names local/\*, but .* has no local model"):
        load_settings(tmp_path / "config.toml", environ={})


def test_the_secret_store_is_untouched(tmp_path: Path) -> None:
    """Switching keeps every client's key."""
    _, stack = booted(tmp_path)
    store = SecretStore(tmp_path / "data")
    store.ensure(Report())
    before = {c.name: store.key(c.name) for c in stack.settings.keys}
    assert stack.use_model(B).ok
    assert {c.name: store.key(c.name) for c in stack.settings.keys} == before and all(before.values())
