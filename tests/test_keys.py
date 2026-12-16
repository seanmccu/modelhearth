"""The key commands (add, show, list, rotate and remove), against a fake LiteLLM and a real config.toml."""

from __future__ import annotations

import io
import tomllib
from pathlib import Path

import pytest
from stackworld import World, make

from modelhearth import _userconfig
from modelhearth._errors import ModelhearthError, NotRunning, SettingsError
from modelhearth._settings import Settings, load_settings
from modelhearth._stack import Stack
from modelhearth.cli import build_parser, main

CLOUD = """\
[[model]]
name = "cloud/a"
openrouter = "org/a"
open_weights = true
context = 1000
output = 100

[[model]]
name = "cloud/b"
openrouter = "org/b"
open_weights = true
context = 1000
output = 100
"""
CHAT = '# Mine\n[wsl]\nmemory = "8GB"\n\n# The chat app\n[keys.chat]\nbudget = 5\nmodels = ["local/*"]\n'


def running(tmp_path: Path, text: str = CHAT, models: str = "") -> tuple[World, Stack]:
    """A stack with this config.toml (and model list) in its home folder, LiteLLM running."""
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    if models:
        (tmp_path / "models.toml").write_text(models, encoding="utf-8")
    world = World()
    stack = again(tmp_path, world)
    assert stack.start("litellm").ok
    return world, stack


def again(tmp_path: Path, world: World) -> Stack:
    """The next command's stack: it reads the config.toml as it is now."""
    return make(tmp_path, world, load_settings(tmp_path / "config.toml"))


def keys_of(tmp_path: Path) -> dict[str, object]:
    return dict(tomllib.loads((tmp_path / "config.toml").read_text(encoding="utf-8")).get("keys", {}))


def test_add_makes_the_key_and_saves_its_table(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    new = stack.add_key("phone")
    assert (new.key, new.url, new.models) == ("sk-made-phone", "http://localhost:4000/v1", ("local/default",))
    assert world.keys["sk-made-phone"] == ["local/default"] and world.budgets["sk-made-phone"] == 10
    assert (tmp_path / "config.toml").read_text() == CHAT + '\n[keys.phone]\nbudget = 10\nmodels = ["local/default"]\n'
    later = again(tmp_path, world)
    assert later.client_key("phone") == "sk-made-phone"
    with pytest.raises(SettingsError, match="there is a key named phone already: modelhearth key show phone"):
        later.add_key("phone")


def test_add_with_models_and_a_budget(tmp_path: Path) -> None:
    world, stack = running(tmp_path, "", CLOUD)
    assert stack.add_key("one", models=["cloud/b", "cloud/b"], budget=2.5).models == ("cloud/b",)
    assert world.budgets["sk-made-one"] == 2.5
    assert keys_of(tmp_path) == {"one": {"budget": 2.5, "models": ["cloud/b"]}}
    # Without a local model, a key gets every cloud model unless it names some
    assert again(tmp_path, world).add_key("two").models == ("cloud/a", "cloud/b")


def test_add_makes_the_config_when_there_is_none(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world, load_settings())
    assert stack.start("litellm").ok
    stack.add_key("app")
    text = (tmp_path / "config.toml").read_text()
    assert text.startswith("# Your settings") and keys_of(tmp_path) == {"app": {"budget": 10,
                                                                                 "models": ["local/default"]}}


@pytest.mark.parametrize(("name", "models", "problem"), [
    ("Bad!", [], "'Bad!' can't be a key name"), ("app", ["cloud/nope"], "there is no model named cloud/nope"),
    ("chat", [], "there is a key named chat already")])
def test_add_refuses(tmp_path: Path, name: str, models: list[str], problem: str) -> None:
    world, stack = running(tmp_path)
    world.made = 0
    with pytest.raises(SettingsError, match=problem):
        stack.add_key(name, models=models)
    assert world.made == 0 and (tmp_path / "config.toml").read_text() == CHAT


def test_nothing_changes_without_litellm(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    world.running.discard("litellm")
    for command in (stack.add_key, stack.rotate_key, stack.remove_key):
        with pytest.raises(NotRunning, match="modelhearth start litellm"):
            command("app" if command == stack.add_key else "chat")
    assert (tmp_path / "config.toml").read_text() == CHAT and stack.client_key("chat") == "sk-made-chat"


def test_add_changes_nothing_when_the_config_can_not_be_changed(tmp_path: Path) -> None:
    """An inline table takes no [keys.<name>] after it."""
    text = 'keys = { chat = { budget = 5, models = ["local/*"] } }\n'
    world, stack = running(tmp_path, text)
    world.made = 0
    with pytest.raises(SettingsError, match=r"can't add \[keys.app\] to .* safely"):
        stack.add_key("app")
    with pytest.raises(SettingsError, match=r"can't take \[keys.chat\] out of .* safely"):
        stack.remove_key("chat")
    assert world.made == 0 and (tmp_path / "config.toml").read_text() == text and "sk-made-chat" in world.keys


def test_rotate_revokes_the_old_key(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    world.suffix = "-2"
    assert stack.rotate_key("chat").key == "sk-made-chat-2"
    assert list(world.keys) == ["sk-made-chat-2"] and stack.client_key("chat") == "sk-made-chat-2"
    assert (tmp_path / "config.toml").read_text() == CHAT
    with pytest.raises(SettingsError, match="there is no key named 'nobody' .your keys: chat."):
        stack.rotate_key("nobody")


def test_rotate_that_fails_half_way_says_so(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    world.generate_fails = True
    with pytest.raises(ModelhearthError, match="the old key is revoked, but there is no new one yet"):
        stack.rotate_key("chat")
    with pytest.raises(NotRunning, match="no key for chat yet"):   # not the one that no longer works
        stack.client_key("chat")
    world.generate_fails = False
    assert stack.rotate_key("chat").key == "sk-made-chat"


def test_remove_revokes_the_key_and_takes_its_table_out(tmp_path: Path) -> None:
    world, stack = running(tmp_path, CHAT + '\n# The phone\n[keys.phone]\nbudget = 1\nmodels = ["local/default"]\n')
    stack.remove_key("chat")
    assert list(world.keys) == ["sk-made-phone"]
    assert list(keys_of(tmp_path)) == ["phone"]
    text = (tmp_path / "config.toml").read_text()
    assert "# The phone\n[keys.phone]" in text and text.startswith('# Mine\n[wsl]\nmemory = "8GB"\n')
    with pytest.raises(SettingsError, match="there is no key named 'chat'"):
        again(tmp_path, world).remove_key("chat")


def test_a_key_whose_table_was_deleted_by_hand(tmp_path: Path) -> None:
    """It still works until it's revoked, so start and key list say so."""
    world, _ = running(tmp_path)
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    stack = again(tmp_path, world)
    report = stack.start("litellm")
    assert report.ok and any("modelhearth key remove chat" in line.text for line in report.warnings)
    assert [(k.name, k.budget) for k in stack.keys()] == [("chat", None)]
    with pytest.raises(SettingsError, match="an earlier key named chat still works"):
        stack.add_key("chat")
    stack.remove_key("chat")
    assert world.keys == {} and stack.keys() == []


def test_start_applies_a_changed_budget_and_models(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    (tmp_path / "config.toml").write_text(CHAT.replace("budget = 5", "budget = 7").replace("local/*", "local/default"))
    changed = again(tmp_path, world)
    problems = [line.text for line in changed.test("litellm").failures]
    assert len([text for text in problems if "Apply it with modelhearth start litellm" in text]) == 2
    assert changed.start("litellm").ok
    assert (world.budgets["sk-made-chat"], world.keys["sk-made-chat"]) == (7, ["local/default"])
    assert changed.test("litellm").ok
    assert stack.client_key("chat") == "sk-made-chat"   # the same key


def test_a_key_litellm_lost(tmp_path: Path) -> None:
    """A new database, or a key revoked in the admin UI."""
    world, stack = running(tmp_path)
    world.keys.clear()
    report = stack.start("litellm")
    assert not report.ok and any("modelhearth key rotate chat" in line.text for line in report.failures)
    assert stack.rotate_key("chat").key == "sk-made-chat"
    assert stack.start("litellm").ok


def test_the_key_is_never_in_a_url(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    stack.keys()
    stack.test("litellm")
    assert any("/key/info" in url for url in world.urls) and not any("sk-" in url for url in world.urls)


def test_list_says_what_was_spent(tmp_path: Path) -> None:
    world, stack = running(tmp_path)
    world.spent["sk-made-chat"] = 1.25
    assert [(k.name, k.budget, k.spent, k.made) for k in stack.keys()] == [("chat", 5.0, 1.25, True)]
    world.running.discard("litellm")
    assert [k.spent for k in stack.keys()] == [None]


# The command line


def cli(tmp_path: Path, world: World, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()

    def factory(settings: Settings) -> Stack:
        return make(tmp_path, world, settings)
    code = main(["--config", str(tmp_path / "config.toml"), *argv], stack_factory=factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_the_key_commands(tmp_path: Path) -> None:
    world, _ = running(tmp_path)
    code, out, _ = cli(tmp_path, world, "key", "add", "app", "--models", "local/default", "local/*", "--budget", "3")
    assert code == 0 and "Address: http://localhost:4000/v1 " in out and "Key:     sk-made-app\n" in out
    assert "Models:  local/default, local/" in out
    code, out, _ = cli(tmp_path, world, "key", "list")
    assert code == 0 and "sk-" not in out
    assert [line.split("  ")[0] for line in out.splitlines()] == ["chat", "app"]
    assert "$3 a month ($0.00 spent)  local/default" in out
    assert cli(tmp_path, world, "key", "show", "app")[:2] == (0, "sk-made-app\n")
    assert cli(tmp_path, world, "key", "rotate", "app", "--quiet")[:2] == (0, "sk-made-app\n")   # for a script
    code, out, _ = cli(tmp_path, world, "key", "remove", "app")
    assert code == 0 and "revoked the key" in out
    code, out, err = cli(tmp_path, world, "key", "show", "app")
    assert (code, out) == (1, "") and "there is no key named 'app' (your keys: chat)" in err
    cli(tmp_path, world, "key", "remove", "chat")
    assert "no keys yet: modelhearth key add NAME" in cli(tmp_path, world, "key", "list")[1]


@pytest.mark.parametrize("budget", ["0", "-1", "ten", "inf", "nan"])
def test_a_budget_is_an_amount_above_zero(budget: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["key", "add", "app", f"--budget={budget}"])


# config.toml


def test_tables_are_added_and_removed_without_touching_the_rest(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_bytes(b'[keys.a]  # one\r\nbudget = 1\r\nmodels = [\r\n  "x",  # why\r\n]\r\n\r\n# About b\r\n'
                       b'[keys.b]\r\nbudget = 2\r\nmodels = ["y"]')
    before = config.read_bytes()
    _userconfig.with_table(config, "keys.c", {"budget": 3, "models": ["z"]}).save()
    assert config.read_bytes() == before + b'\r\n\r\n[keys.c]\r\nbudget = 3\r\nmodels = ["z"]\r\n'
    _userconfig.without_table(config, "keys.c").save()
    assert config.read_bytes() == before + b"\r\n"
    _userconfig.without_table(config, "keys.a").save()
    assert config.read_bytes() == b'# About b\r\n[keys.b]\r\nbudget = 2\r\nmodels = ["y"]\r\n'
