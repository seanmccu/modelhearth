"""A first setup with cloud models only: the starter config.toml and models.toml, the setup question
and OpenRouter's key without Notepad."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import FakeHttp, FakeRunner
from stackworld import CARD, World, make

from modelhearth import _starter, cli
from modelhearth._errors import SettingsError
from modelhearth._models import litellm_config, provider_filters
from modelhearth._settings import DEFAULTS, Settings, load_settings
from modelhearth._stack import Stack


def test_the_starter_is_a_cloud_only_stack(tmp_path: Path) -> None:
    config = tmp_path / "mine" / "modelhearth" / "config.toml"
    assert _starter.switch_to_cloud(config, DEFAULTS) == [f"wrote {config.parent / 'models.toml'}", f"wrote {config}"]
    settings = load_settings(config)
    lite = settings.litellm
    assert settings.local_model is None
    assert [m.name for m in lite.models] == ["cloud/deepseek-v4.1-flash", "cloud/glm-5.3"]
    assert settings.keys == ()   # modelhearth key add makes the first one
    # The privacy and provider filters go on in code, so the starter list doesn't need to carry them
    for model, entry in zip(lite.models, json.loads(litellm_config(lite.models))["model_list"], strict=True):
        assert model.open_weights
        assert entry["litellm_params"]["extra_body"]["provider"] == provider_filters(model)
        assert entry["litellm_params"]["extra_body"]["provider"]["data_collection"] == "deny"


def test_switching_to_cloud_adds_to_the_settings(tmp_path: Path) -> None:
    """After a stack with a local model: its config.toml stays, and only the choice of a local model goes."""
    config = tmp_path / "config.toml"
    config.write_text('[wsl]\nmemory = "8GB"   # mine\n\n[model]\nuse = "local/qwen4-35b-a3b"\n', encoding="utf-8")
    done = _starter.switch_to_cloud(config, DEFAULTS)
    assert len(done) == 2 and "local/qwen4-35b-a3b isn't in use any more" in done[1]
    assert config.read_text(encoding="utf-8") == '[wsl]\nmemory = "8GB"   # mine\n\n[model]\nuse = ""\n'
    assert load_settings(config).local_model is None
    assert _starter.switch_to_cloud(config, DEFAULTS) == []   # setup run again


@pytest.mark.parametrize(("config", "models", "why"), [
    ('[keys.app]\nbudget = 1\nmodels = ["local/default"]\n', None, "the new list with cloud models has no local"),
    ("[model\n", None, "config.toml: "),
    ('model.use = "local/qwen4-35b-a3b"\n', None, "can't change .* safely"),
    (None, (DEFAULTS.parent / "models.toml").read_text(encoding="utf-8"),
     "models.toml has local/qwen4-35b-a3b, local/qwen4-35b-a3b-vllm: take the local models out of it, or rename it"),
])
def test_switching_to_cloud_replaces_nothing(tmp_path: Path, config: str | None, models: str | None, why: str) -> None:
    files = {tmp_path / name: text for name, text in (("config.toml", config), ("models.toml", models)) if text}
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
    with pytest.raises(SettingsError, match=why) as e:
        _starter.switch_to_cloud(tmp_path / "config.toml", DEFAULTS)
    assert tempfile.gettempdir() not in str(e.value).replace(str(tmp_path), "")
    assert {p: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()} == files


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


def choose(models: str | None = None, config: Path | None = None, *,
           card: dict[str, str] | None = CARD) -> tuple[Settings, bool, str]:
    """setup's choice of models on a computer with this card: the settings, whether it switched to cloud, and what it
    said."""
    world = World()
    world.card = card
    out = io.StringIO()
    args = argparse.Namespace(models=models, config=config, defaults=None)

    def stack(settings: Settings) -> Stack:
        return make(Path(tempfile.mkdtemp()), world, settings)
    settings, switched = cli._setup_settings(args, stack, out)
    return settings, switched, out.getvalue()


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """A terminal that answers with these replies, in order, on a computer that isn't a Mac (CI's macOS runner too)."""
    replies: list[str] = []
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli, "_on_a_mac", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt: replies.pop(0))
    yield replies
    assert replies == []


def test_a_first_setup_asks_local_or_cloud(home: Path, tmp_path: Path, terminal: list[str],
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """No config.toml in the home folder yet, so the starter goes there."""
    terminal += ["", "maybe", "cloud"]
    settings, switched, said = choose()
    assert "ok NVIDIA GeForce RTX 5070 Ti, 16 GB, driver 590.1" in said
    assert switched and settings.config == home / "config.toml" and settings.local_model is None
    assert settings.litellm.models_file == home / "models.toml"
    assert "--config" not in said   # the home folder's is found without being named

    monkeypatch.setattr("getpass.getpass", lambda prompt: "or-typed-key")
    stack, out = Stack(settings, runner=FakeRunner(), http=FakeHttp(), data_dir=tmp_path / "data"), io.StringIO()
    assert not stack.has_openrouter_key()
    cli._ask_openrouter_key(stack, out)
    assert "OPENROUTER_API_KEY=or-typed-key" in (tmp_path / "data" / "litellm" / "litellm.env").read_text()
    assert "or-typed-key" not in out.getvalue() and stack.has_openrouter_key()

    # Run again (after a failure, say): the config is there now, so nothing is asked or written
    settings, switched, _ = choose()
    assert not switched and settings.config == home / "config.toml"


def test_local_needs_no_file(home: Path, terminal: list[str]) -> None:
    terminal += ["local"]
    settings, switched, _ = choose()
    assert (settings.config, switched) == (None, False) and settings.local_model is not None
    assert choose("local")[0].config is None
    assert not (home / "config.toml").exists()


@pytest.mark.parametrize("card", [None, {**CARD, "name": "RTX 3080", "compute_cap": "8.6"}])
def test_a_card_that_can_not_run_it_is_offered_cloud(home: Path, terminal: list[str],
                                                     card: dict[str, str] | None) -> None:
    terminal += ["no"]
    with pytest.raises(SettingsError, match="nothing was set up"):
        choose(card=card)
    assert not (home / "config.toml").exists()
    terminal += ["yes"]
    settings, switched, said = choose(card=card)
    assert switched and settings.local_model is None
    assert ("!! RTX 3080: Basalt" if card else "!! no NVIDIA card found") in said


def test_without_a_terminal_the_card_decides(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked"))
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    monkeypatch.setattr(cli, "_on_a_mac", lambda: False)
    settings, switched, _ = choose()
    assert (settings.config, switched) == (None, False)
    settings, switched, said = choose(card=None)
    assert switched and settings.config == home / "config.toml" and "Setting up cloud models only" in said


def test_a_mac_takes_cloud_without_asking(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked"))
    monkeypatch.setattr(cli, "_on_a_mac", lambda: True)
    for interactive in (True, False):
        monkeypatch.setattr(cli, "_interactive", lambda interactive=interactive: interactive)
        settings, switched, said = choose(card=None)
        assert switched and settings.config == home / "config.toml" and settings.local_model is None
        assert "A Mac can't run the local model" in said
        for path in home.iterdir():
            path.unlink()


def test_your_settings_decide_without_a_question(tmp_path: Path, terminal: list[str]) -> None:
    mine = tmp_path / "mine.toml"
    mine.write_text("")
    settings, switched, _ = choose(config=mine)
    assert (settings.config, switched) == (mine, False)
    # --models local, with a model list that has none
    settings, _, _ = choose("cloud", mine)
    with pytest.raises(SettingsError, match="models.toml has no local model: add one"):
        choose("local", mine)


def test_models_cloud_writes_a_new_config(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--models cloud answers the question ahead, for a script, and --config may name a file not made yet."""
    monkeypatch.setattr(cli, "_interactive", lambda: False)
    new = tmp_path / "new" / "config.toml"
    settings, switched, said = choose("cloud", new)
    assert switched and settings.config == new and settings.local_model is None
    assert f"give --config {new} to every modelhearth command, or set MODELHEARTH_CONFIG" in said
    assert "are for cloud models already" in choose("cloud", new)[2]
    monkeypatch.setenv("MODELHEARTH_CONFIG", str(tmp_path / "from-env" / "config.toml"))
    settings, _, said = choose("cloud")
    assert settings.config == tmp_path / "from-env" / "config.toml" and not (home / "config.toml").exists()
    assert "--config" not in said   # MODELHEARTH_CONFIG names it already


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
