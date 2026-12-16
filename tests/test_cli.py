"""The modelhearth command line."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest
from conftest import DEFAULTS, MINE, FakeHttp, FakeRunner

from modelhearth import NotRunning, Part, PartStatus, PinResult, Settings, Share, Stack, _pin
from modelhearth._config import read
from modelhearth.cli import build_parser, main, safe_stream

COMMANDS = ["setup", "start", "stop", "status", "test", "logs", "restart", "key", "sync-keys", "openrouter-key",
            "share", "backup", "restore", "pin", "bench", "config", "opencode"]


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


def test_skip_parts() -> None:
    p = build_parser()
    assert p.parse_args(["start", "--skip", "model,openwebui"]).skip == ["model", "openwebui"]
    with pytest.raises(SystemExit):
        p.parse_args(["start", "--skip", "postgres"])


def test_config_prints_the_settings() -> None:
    code, out, _ = run("config", "--json")
    assert code == 0
    assert json.loads(out)["litellm"]["port"] == 4000
    code, out, _ = run("config")
    assert "    - name: openwebui" in out
    assert "    - name: opencode" not in out
    code, out, _ = run("--config", str(MINE), "config")
    assert "    - name: opencode" in out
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


def test_pin_works_before_the_images_are_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_bytes(DEFAULTS.read_bytes().replace(b'image = "docker.io', b'image = "#docker.io'))
    seen = {}

    def fake_pin(http: object, runner: object, path: Path, data: Path, images: list[str], *,
                 write: bool) -> list[PinResult]:
        seen.update(path=path, images=images, write=write)
        return [PinResult("docker.io/library/postgres", "16", "sha256:" + "a" * 64, False, True)]
    monkeypatch.setattr(_pin, "pin", fake_pin)
    out, err = io.StringIO(), io.StringIO()
    code = main(["--defaults", str(config), "pin", "postgres", "--dry-run"], out=out, err=err)
    assert code == 0, err.getvalue()
    assert seen == {"path": config, "images": ["postgres"], "write": False}
    assert "docker.io/library/postgres:16 is sha256:aaa" in out.getvalue()
    assert "run without --dry-run to write this one" in out.getvalue()


def test_pin_writes_only_the_defaults_of_a_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An installed tool's defaults would be lost on update."""
    digest = "sha256:" + "b" * 64

    def fake_pin(http: object, runner: object, path: Path, data: Path, images: list[str], *,
                 write: bool) -> list[PinResult]:
        _pin.set_value(path, "postgres.image", f"docker.io/library/postgres@{digest}")
        return [PinResult("docker.io/library/postgres", "16", digest, False, True)]
    monkeypatch.setattr(_pin, "pin", fake_pin)
    installed = tmp_path / "site-packages" / "x" / "modelhearth" / "defaults" / "config.toml"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(DEFAULTS.read_bytes())
    code, _, err = run("--defaults", str(installed), "pin", "postgres")
    assert code == 1 and "pin writes the defaults in a checkout of the project" in err
    checkout = tmp_path / "stack" / "src" / "modelhearth" / "defaults" / "config.toml"
    checkout.parent.mkdir(parents=True)
    checkout.write_bytes(DEFAULTS.read_bytes())
    (tmp_path / "stack" / "pyproject.toml").write_text("")
    code, out, err = run("--defaults", str(checkout), "pin", "postgres")
    assert code == 0, err
    assert "ok written to the defaults: commit it" in out
    assert read(checkout)[("postgres", "image")] == f"docker.io/library/postgres@{digest}"
    assert "# renovate: datasource=docker" in checkout.read_text()   # the comments stay
    code, _, err = run("--defaults", str(tmp_path / "none.toml"), "pin", "postgres")
    assert code == 1 and "none.toml does not exist" in err


def test_unknown_key_fails() -> None:
    code, _, err = run("key", "nobody")
    assert code == 1
    assert "'nobody' is not a client key (litellm.keys has openwebui)" in err


def test_several_keys_print_as_name_key_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """One pipe hands the agent sandboxes their keys; one name still prints the key alone."""
    monkeypatch.setattr(Stack, "client_key", lambda self, name: f"sk-made-{name}")
    code, out, _ = run("--config", str(MINE), "key", "sandbox", "review", "plan")
    assert (code, out) == (0, "sandbox=sk-made-sandbox\nreview=sk-made-review\nplan=sk-made-plan\n")
    code, out, _ = run("--config", str(MINE), "key", "sandbox")
    assert (code, out) == (0, "sk-made-sandbox\n")


def test_an_unknown_name_among_several_prints_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Stack, "client_key", lambda self, name: f"sk-made-{name}")
    code, out, err = run("key", "openwebui", "nobody")
    assert code == 1 and out == ""
    assert "'nobody' is not a client key" in err


def test_status_json(monkeypatch: pytest.MonkeyPatch) -> None:
    status = PartStatus(Part.LITELLM, "running", "http://localhost:4000", "pinned digest")
    monkeypatch.setattr(Stack, "status", lambda self: [status])

    def no_tailscale(self: Stack) -> list[Share]:
        raise NotRunning("tailscale isn't running")
    monkeypatch.setattr(Stack, "shares", no_tailscale)
    code, out, _ = run("status", "--json")
    assert code == 0
    data = json.loads(out)   # nothing but JSON: no settings line first
    assert data["parts"] == [{"part": "litellm", "state": "running", "url": "http://localhost:4000",
                              "detail": "pinned digest"}]
    assert data["shares"] == [] and data["shares_error"] == "tailscale isn't running"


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
    code, out, _ = run("openrouter-key")
    assert (code, stored) == (0, ["sk-or-v1-abcdef"])
    assert "stored OpenRouter's key" in out and "sk-or" not in out


def test_share_lists_what_it_published(monkeypatch: pytest.MonkeyPatch) -> None:
    ours = Share("http://pc.ts.net:4000/v1/", "http://127.0.0.1:4000/v1/", True)
    theirs = Share("https://pc.ts.net:8444/", "http://127.0.0.1:8100", False)
    calls: list[tuple[str, bool]] = []

    def share(self: Stack, *, openwebui: bool = True) -> list[Share]:
        calls.append(("share", openwebui))
        return [ours, theirs]

    def unshare(self: Stack, *, openwebui: bool = True) -> None:
        calls.append(("unshare", openwebui))
    monkeypatch.setattr(Stack, "share", share)
    monkeypatch.setattr(Stack, "unshare", unshare)
    monkeypatch.setattr(Stack, "shares", lambda self: [theirs])
    code, out, _ = run("share", "--no-openwebui")
    assert code == 0 and calls == [("share", False)]
    assert out.splitlines()[-2:] == ["http://pc.ts.net:4000/v1/ -> http://127.0.0.1:4000/v1/",
                                     "https://pc.ts.net:8444/ -> http://127.0.0.1:8100 (not ours)"]
    code, out, _ = run("share", "--status")
    assert code == 0 and calls == [("share", False)] and "(not ours)" in out
    code, _, _ = run("share", "--stop")
    assert code == 0 and calls[-1] == ("unshare", True)


def test_status_says_when_tailscale_doesnt_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Stack, "status", lambda self: [PartStatus(Part.LITELLM, "running", "http://localhost:4000",
                                                                  "compose project modelhearth")])

    def no_tailscale(self: Stack) -> list[Share]:
        raise NotRunning("Tailscale CLI not found. Install Tailscale first.")
    monkeypatch.setattr(Stack, "shares", no_tailscale)
    code, out, _ = run("status")
    assert code == 0 and "litellm    running" in out and "tailnet    Tailscale CLI not found" in out
    code, out, _ = run("status", "--json")
    data = json.loads(out)
    assert data["shares"] == [] and data["shares_error"].startswith("Tailscale CLI not found")


def test_backup_and_restore_say_where(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Stack, "backup", lambda self, dest_dir=None: tmp_path / "openwebui-1.zip")
    restored: list[Path | None] = [tmp_path / "before", None]
    monkeypatch.setattr(Stack, "restore", lambda self, zip_path: restored.pop(0))
    code, out, _ = run("backup")
    assert code == 0 and "openwebui-1.zip" in out and "keep it private" in out
    code, out, _ = run("restore", str(tmp_path / "openwebui-1.zip"))
    assert code == 0 and f"the data it replaced is in {tmp_path / 'before'}" in out
    code, out, _ = run("restore", str(tmp_path / "openwebui-1.zip"))
    assert code == 0 and out.strip().endswith("restored")


def test_output_to_a_file_on_windows_survives_characters_cp1252_lacks() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")
    assert safe_stream(stream) is stream
    print("loading \u2588\u2588 50%", file=stream, flush=True)
    assert raw.getvalue() == b"loading ?? 50%\n"
    utf8 = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="backslashreplace")
    assert safe_stream(utf8).errors == "backslashreplace"     # a choice already made stays
