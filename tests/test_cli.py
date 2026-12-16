"""The modelhearth command line."""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
from pathlib import Path

import pytest
from conftest import DEFAULTS, MINE, FakeHttp, FakeRunner

from modelhearth import cli
from modelhearth._errors import NoTailscale
from modelhearth._report import OnLine, Report
from modelhearth._settings import Part, Settings
from modelhearth._stack import Stack
from modelhearth._types import PartStatus, Share
from modelhearth.cli import build_parser, main, safe_stream

COMMANDS = ["setup", "start", "stop", "status", "test", "logs", "restart", "key", "openrouter-key",
            "share", "model", "config"]


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()

    def factory(settings: Settings) -> Stack:
        return Stack(settings, runner=FakeRunner(), http=FakeHttp())
    code = main(list(argv), stack_factory=factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    text = capsys.readouterr().out
    for command in COMMANDS:
        assert f"\n    {command} " in text


@pytest.mark.parametrize("command", ["start", "stop", "test"])
def test_parts_are_named(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """None named: every part."""
    named: list[tuple[str, ...]] = []

    def record(self: Stack, *names: str, on_line: object = None) -> Report:
        named.append(names)
        return Report()
    monkeypatch.setattr(Stack, command, record)
    for argv in ([], ["litellm"], ["model", "litellm"]):
        assert run(command, *argv)[0] == 0
    assert named == [(), ("litellm",), ("model", "litellm")]
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args([command, "postgres"])
    assert e.value.code == 2


def test_config_and_quiet_work_after_a_command_too() -> None:
    p = build_parser()
    for argv in (["--config", "c.toml", "--quiet", "status"], ["status", "--quiet", "--config", "c.toml"],
                 ["--quiet", "status", "--config", "c.toml"], ["share", "list", "--quiet", "--config", "c.toml"],
                 ["share", "--quiet", "list", "--config", "c.toml"]):
        args = p.parse_args(argv)
        assert (args.config, args.quiet) == (Path("c.toml"), True), argv
    args = p.parse_args(["status"])
    assert (args.config, args.quiet, args.defaults) == (None, False, None)


def test_config_prints_the_settings() -> None:
    code, out, _ = run("config", "--json")
    assert code == 0
    assert json.loads(out)["litellm"]["port"] == 4000
    code, out, _ = run("config")
    assert "  port: 4000" in out and "\nkeys:" not in out
    code, out, _ = run("--config", str(MINE), "config")
    assert "\nkeys:\n" in out and "\n  opencode:\n    budget: 10\n" in out
    assert f"config: {MINE}" in out and f"defaults: {DEFAULTS}" in out
    data = json.loads(run("--config", str(MINE), "config", "--json")[1])
    assert (data["defaults"], data["config"]) == (str(DEFAULTS), str(MINE))


def test_the_settings_line_says_which_settings(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Stack, "status", lambda self: [])
    monkeypatch.setattr(Stack, "shares", lambda self: [])
    code, out, _ = run("--quiet", "status")
    assert code == 0 and "settings:" not in out
    code, out, _ = run("status")
    assert out.startswith(f"settings: the defaults in {DEFAULTS} (no {home / 'config.toml'}, --config or "
                          "MODELHEARTH_CONFIG)")
    code, out, _ = run("--config", str(MINE), "status")
    assert out.startswith(f"settings: {MINE} on top of the defaults in {DEFAULTS}\n")


def test_a_missing_config_fails(tmp_path: Path) -> None:
    code, _, err = run("--config", str(tmp_path / "config.toml"), "config")
    assert code == 1 and err == f"FAIL {tmp_path / 'config.toml'} does not exist\n"


def test_another_defaults_file(tmp_path: Path) -> None:
    """For tests and maintainers: every command reads it instead of the package's."""
    other = tmp_path / "defaults.toml"
    other.write_bytes(DEFAULTS.read_bytes().replace(b"port = 8000", b"port = 8100"))
    shutil.copyfile(DEFAULTS.parent / "models.toml", tmp_path / "models.toml")   # the model list beside it
    code, out, _ = run("--defaults", str(other), "config", "--json")
    assert code == 0 and json.loads(out)["model"]["port"] == 8100
    assert "--defaults" not in build_parser().format_help()


def test_unknown_key_fails() -> None:
    code, _, err = run("key", "show", "nobody")
    assert code == 1
    assert "there is no key named 'nobody' (you have none): modelhearth key add nobody makes one" in err


def test_several_keys_print_as_name_key_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """One pipe hands the agent sandboxes their keys; one name still prints the key alone."""
    monkeypatch.setattr(Stack, "client_key", lambda self, name: f"sk-made-{name}")
    code, out, _ = run("--config", str(MINE), "key", "show", "sandbox", "review", "plan")
    assert (code, out) == (0, "sandbox=sk-made-sandbox\nreview=sk-made-review\nplan=sk-made-plan\n")
    code, out, _ = run("--config", str(MINE), "key", "show", "sandbox")
    assert (code, out) == (0, "sk-made-sandbox\n")


def test_an_unknown_name_among_several_prints_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Stack, "client_key", lambda self, name: f"sk-made-{name}")
    code, out, err = run("--config", str(MINE), "key", "show", "opencode", "nobody")
    assert code == 1 and out == ""
    assert "there is no key named 'nobody'" in err


def test_status_json(monkeypatch: pytest.MonkeyPatch) -> None:
    status = PartStatus(Part.LITELLM, "running", "http://localhost:4000", "pinned digest")
    monkeypatch.setattr(Stack, "status", lambda self: [status])

    def no_tailscale(self: Stack) -> list[Share]:
        raise NoTailscale("Tailscale isn't running", "Start it")
    monkeypatch.setattr(Stack, "shares", no_tailscale)
    code, out, _ = run("status", "--json")
    assert code == 0
    data = json.loads(out)   # nothing but JSON: no settings line first
    assert data["parts"] == [{"part": "litellm", "state": "running", "url": "http://localhost:4000",
                              "detail": "pinned digest"}]
    assert data["shares"] == [] and data["shares_error"] == "Tailscale isn't running"


def test_ctrl_c_says_what_keeps_running(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(self: Stack, *args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(Stack, "start", interrupted)
    code, _, err = run("start")
    assert code == 130 and "keeps running (modelhearth status)" in err


# ---- the commands that change something, on the paths the others don't take


def test_openrouter_key_from_a_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[str] = []
    monkeypatch.setattr(Stack, "set_openrouter_key", lambda self, key: stored.append(key))

    class Pipe:
        buffer = io.BytesIO("\ufeffsk-or-v1-abcdef\r\n".encode())

        def isatty(self) -> bool:
            return False
    monkeypatch.setattr("sys.stdin", Pipe())
    for up in (True, False):
        Pipe.buffer.seek(0)
        monkeypatch.setattr(Stack, "litellm_running", lambda self, up=up: up)
        code, out, _ = run("openrouter-key")
        assert (code, stored.pop()) == (0, "sk-or-v1-abcdef")
        assert "stored OpenRouter's key" in out and "sk-or" not in out
        assert ("modelhearth restart litellm" in out) == up   # nobody to ask, so it only says


@pytest.mark.parametrize(("reply", "restarts"), [("yes", 1), ("n", 0)])
def test_openrouter_key_offers_to_restart_litellm(reply: str, restarts: int, monkeypatch: pytest.MonkeyPatch) -> None:
    restarted: list[str] = []

    def restart(self: Stack, part: str, *, on_line: OnLine) -> Report:
        restarted.append(part)
        return Report(on_line)
    monkeypatch.setattr("modelhearth.cli._interactive", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt: "sk-or-v1-abcdef")
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    monkeypatch.setattr(Stack, "set_openrouter_key", lambda self, key: None)
    monkeypatch.setattr(Stack, "restart", restart)
    code, out, _ = run("openrouter-key")
    assert code == 0 and restarted == ["litellm"] * restarts
    assert ("modelhearth restart litellm" in out) == (not restarts)


def test_share_start_stop_and_list(monkeypatch: pytest.MonkeyPatch) -> None:
    ours = Share("http://pc.ts.net:4000/v1/", "http://127.0.0.1:4000/v1/", True)
    theirs = Share("https://pc.ts.net:8444/", "http://127.0.0.1:8100", False)
    shares = [ours, theirs]

    def share(self: Stack, *, on_line: OnLine) -> Report:
        r = Report(on_line)
        r.good("shared")
        return r

    def unshare(self: Stack, *, on_line: OnLine) -> Report:
        r = Report(on_line)
        r.bad("still shared")
        return r
    monkeypatch.setattr(Stack, "share", share)
    monkeypatch.setattr(Stack, "unshare", unshare)
    monkeypatch.setattr(Stack, "shares", lambda self: shares)
    monkeypatch.setattr(Stack, "status", lambda self: [])
    assert run("share", "start")[:2] == (0, "    ok shared\n")
    assert run("share", "stop")[:2] == (1, "    FAIL still shared\n")
    assert run("share", "list")[:2] == (0, "http://pc.ts.net:4000/v1/ -> http://127.0.0.1:4000/v1/\n"
                                           "https://pc.ts.net:8444/ -> http://127.0.0.1:8100 (not ours)\n")
    assert "not shared" not in run("status")[1]
    shares.remove(ours)
    assert "tailnet    not shared\ntailnet    https://pc.ts.net:8444/" in run("status")[1]
    shares.clear()
    assert run("share", "list")[:2] == (0, "nothing is shared\n")
    with pytest.raises(SystemExit):   # no action
        run("share")


def test_status_says_when_tailscale_doesnt_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Stack, "status", lambda self: [PartStatus(Part.LITELLM, "running", "http://localhost:4000",
                                                                  "compose project modelhearth")])

    def no_tailscale(self: Stack) -> list[Share]:
        raise NoTailscale("Tailscale isn't installed", "It is optional")
    monkeypatch.setattr(Stack, "shares", no_tailscale)
    code, out, _ = run("status")
    assert code == 0 and "litellm    running" in out and "tailnet    not shared (Tailscale isn't installed)\n" in out
    code, out, _ = run("status", "--json")
    data = json.loads(out)
    assert data["shares"] == [] and data["shares_error"] == "Tailscale isn't installed"


def test_output_to_a_file_on_windows_survives_characters_cp1252_lacks() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")
    assert safe_stream(stream) is stream
    print("loading \u2588\u2588 50%", file=stream, flush=True)
    assert raw.getvalue() == b"loading ?? 50%\n"
    utf8 = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="backslashreplace")
    assert safe_stream(utf8).errors == "backslashreplace"     # a choice already made stays


def test_no_input_is_not_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows calls NUL a terminal, and a script that has it as its input must not be asked anything."""
    with open(os.devnull, encoding="utf-8") as nothing:
        monkeypatch.setattr("sys.stdin", nothing)
        assert not cli._interactive()
    monkeypatch.setattr("sys.stdin", None)
    assert not cli._interactive()


def test_input_that_ends_at_a_question_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    def ended(prompt: str) -> str:
        raise EOFError
    monkeypatch.setattr("modelhearth.cli._interactive", lambda: True)
    monkeypatch.setattr("modelhearth.cli._on_a_mac", lambda: False)
    monkeypatch.setattr("builtins.input", ended)
    code, _, err = run("setup")
    assert code == 1 and "FAIL no answer" in err


def test_the_docs_commands_exist() -> None:
    """Every modelhearth command in a code block of the README and docs/ is one the command line takes."""
    root = Path(__file__).resolve().parent.parent
    found = 0
    for path in [root / "README.md", *sorted((root / "docs").glob("*.md"))]:
        for block in re.findall(r"(?ms)^```\w+\n(.*?)^```", path.read_text(encoding="utf-8")):
            for args in re.findall(r"(?m)(?:^|[(|] ?)(?:uv run )?modelhearth ([a-z][^#|)\n]*)", block):
                try:
                    build_parser().parse_args(shlex.split(args))
                except SystemExit:
                    pytest.fail(f"{path.name}: modelhearth {args}")
                found += 1
    # The notes Renovate puts in its pull requests
    for args in re.findall(r"`uv run modelhearth ([^`]*)`", (root / "renovate.json").read_text(encoding="utf-8")):
        build_parser().parse_args(shlex.split(args))
        found += 1
    assert found > 50
