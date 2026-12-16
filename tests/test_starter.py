"""A first setup with cloud models only: the starter config.toml and models.toml, the setup question
and OpenRouter's key without Notepad."""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import pytest
from conftest import FakeHttp, FakeRunner

from modelhearth import _starter, cli
from modelhearth._errors import SettingsError
from modelhearth._models import litellm_config, provider_filters
from modelhearth._settings import load_settings
from modelhearth._stack import Stack


def test_the_starter_is_a_cloud_only_stack(tmp_path: Path) -> None:
    config = tmp_path / "mine" / "modelhearth" / "config.toml"
    written = _starter.write_starter(config)
    assert [p.name for p in written] == ["config.toml", "models.toml"]
    settings = load_settings(config)
    lite = settings.litellm
    assert settings.local_model is None
    assert [m.name for m in lite.models] == ["cloud/deepseek-v4.1-flash", "cloud/glm-5.3"]
    # The key it shows as an example works once its # are off
    assert lite.clients == ()
    text = config.read_text()
    config.write_text(re.sub(r"(?m)^# (\[litellm|budget|models)", r"\1", text))
    example = load_settings(config).litellm.client("myapp")
    assert example is not None and set(example.models) == {m.name for m in lite.models}
    # The privacy and provider filters go on in code, so the starter list doesn't need to carry them
    for model, entry in zip(lite.models, json.loads(litellm_config(lite.models))["model_list"], strict=True):
        assert model.open_weights
        assert entry["litellm_params"]["extra_body"]["provider"] == provider_filters(model)
        assert entry["litellm_params"]["extra_body"]["provider"]["data_collection"] == "deny"


def test_the_starter_never_replaces_a_file(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[wsl]\nmemory = "8GB"\n')
    with pytest.raises(SettingsError, match="already there"):
        _starter.write_starter(config)
    assert not (tmp_path / "models.toml").exists()
    (tmp_path / "models.toml").write_text("# mine\n")
    assert _starter.write_starter(config) == []   # setup run again
    assert (tmp_path / "models.toml").read_text() == "# mine\n"


def test_the_openrouter_key_goes_into_litellm_env(tmp_path: Path) -> None:
    stack = Stack(load_settings(), runner=FakeRunner(), http=FakeHttp(), data_dir=tmp_path)
    stack.set_openrouter_key("\ufeffor-first-key\r\n")
    env = tmp_path / "litellm" / "litellm.env"
    assert "OPENROUTER_API_KEY=or-first-key" in env.read_text()
    assert "LITELLM_MASTER_KEY=sk-" in env.read_text()   # made first, as a first start would
    master = env.read_text().splitlines()[0]
    stack.set_openrouter_key("or-second-key")
    lines = env.read_text().splitlines()
    assert lines[0] == master and lines.count("OPENROUTER_API_KEY=or-second-key") == 1
    assert not any("or-first-key" in line for line in lines)
    with pytest.raises(SettingsError, match="not an API key"):
        stack.set_openrouter_key("two words")


def _args(models: str | None, config: Path | None = None) -> argparse.Namespace:
    return argparse.Namespace(models=models, config=config, defaults=None)


def test_setup_asks_in_a_terminal_and_writes_the_starter(home: Path, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """A first setup: no config.toml in the home folder yet, so the starter goes there."""
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_on_a_mac", lambda: False)   # CI's macOS runner too
    answers = iter(["", "maybe", "cloud"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    out = io.StringIO()
    settings, ask_key = cli._setup_settings(_args(None), out)
    assert ask_key and settings.config == home / "config.toml" and settings.local_model is None
    assert settings.litellm.models_file == home / "models.toml"
    assert "--config" not in out.getvalue()   # the home folder's is found without being named

    keys = iter(["or-typed-key"])
    monkeypatch.setattr("getpass.getpass", lambda prompt: next(keys))
    stack = Stack(settings, runner=FakeRunner(), http=FakeHttp(), data_dir=tmp_path / "data")
    cli._ask_openrouter_key(stack, out)
    assert "OPENROUTER_API_KEY=or-typed-key" in (tmp_path / "data" / "litellm" / "litellm.env").read_text()
    assert "or-typed-key" not in out.getvalue()

    # Run again (after a failure, say): the config is there now, so nothing is asked or written
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked"))
    settings, ask_key = cli._setup_settings(_args(None), io.StringIO())
    assert not ask_key and settings.config == home / "config.toml"


def test_setup_on_a_mac_takes_cloud_without_asking(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Mac can't run the local model, so its first setup writes the starter without that question."""
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_on_a_mac", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked"))
    out = io.StringIO()
    settings, ask_key = cli._setup_settings(_args(None), out)
    assert ask_key and settings.config == home / "config.toml" and settings.local_model is None
    assert "A Mac can't run the local model" in out.getvalue()


def test_setup_asks_nothing_with_a_config_or_without_a_terminal(home: Path, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked"))
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    settings, ask_key = cli._setup_settings(_args(None), io.StringIO())
    assert (settings.config, ask_key) == (None, False)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    mine = tmp_path / "mine.toml"
    mine.write_text("")
    settings, ask_key = cli._setup_settings(_args(None, mine), io.StringIO())
    assert (settings.config, ask_key) == (mine, False)
    settings, ask_key = cli._setup_settings(_args("local"), io.StringIO())
    assert (settings.config, ask_key, settings.local_model is not None) == (None, False, True)
    assert not (home / "config.toml").exists()


def test_setup_models_cloud_writes_a_new_config(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--models cloud answers the question ahead, for a script, and --config may name a file not made yet."""
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    out = io.StringIO()
    new = tmp_path / "new" / "config.toml"
    settings, ask_key = cli._setup_settings(_args("cloud", new), out)
    assert not ask_key and settings.config == new and settings.local_model is None
    assert f"give --config {new} to every modelhearth command, or set MODELHEARTH_CONFIG" in out.getvalue()
    settings, _ = cli._setup_settings(_args("cloud", new), out)
    assert "and its model list are already there; kept them" in out.getvalue()
    monkeypatch.setenv("MODELHEARTH_CONFIG", str(tmp_path / "from-env" / "config.toml"))
    out = io.StringIO()
    settings, _ = cli._setup_settings(_args("cloud"), out)
    assert settings.config == tmp_path / "from-env" / "config.toml" and not (home / "config.toml").exists()
    assert "--config" not in out.getvalue()   # MODELHEARTH_CONFIG names it already


def test_openrouter_key_command_reads_a_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Pipe:
        buffer = io.BytesIO(b"or-piped-key\n")

        def isatty(self) -> bool:
            return False
    monkeypatch.setattr("sys.stdin", Pipe())
    out = io.StringIO()
    code = cli.main(["openrouter-key"], out=out,
                    stack_factory=lambda s: Stack(s, runner=FakeRunner(), http=FakeHttp(), data_dir=tmp_path))
    assert code == 0 and "restart litellm" in out.getvalue() and "or-piped-key" not in out.getvalue()
    assert "OPENROUTER_API_KEY=or-piped-key" in (tmp_path / "litellm" / "litellm.env").read_text()
