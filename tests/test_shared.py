"""The modules both packages have a copy of: reading the settings, reports, running programs, HTTP, home and data
folders."""

from __future__ import annotations

import http.server
import socket
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from modelhearth import _config, _paths
from modelhearth._errors import CommandFailed, NotRunning, SettingsError
from modelhearth._http import UrllibHttp
from modelhearth._report import Level, Line, Report
from modelhearth._runner import SubprocessRunner


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_flattens_tables(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.toml", '[a]\nx = 1\n[a.b]\ny = ["p", "q"]\n[a.lim]\n"m/1.5" = { c = 2 }\n')
    assert _config.read(path) == {("a", "x"): 1, ("a", "b", "y"): ["p", "q"], ("a", "lim", "m/1.5", "c"): 2}
    with pytest.raises(SettingsError, match="is not TOML"):
        _config.read(_write(tmp_path / "bad.toml", "x = \n"))
    with pytest.raises(SettingsError, match="can't read"):
        _config.read(tmp_path / "missing.toml")


def test_names() -> None:
    assert _config.env_name("MY_TOOL", ("vllm", "port")) == "MY_TOOL_VLLM_PORT"
    assert _config.env_name("T", ("lim", "cloud/glm-5.3", "c")) == "T_LIM_CLOUD_GLM_5_3_C"
    assert _config.dotted(("gateway", "limits", "cloud/glm-5.3")) == 'gateway.limits."cloud/glm-5.3"'
    assert _config.key_of("a.b") == ("a", "b")
    assert [_config.is_pin(("x", k)) for k in ("image", "tag", "version", "checksums_sha256", "port", "image_repo")] \
        == [True, True, True, True, False, False]


def test_find_config_order(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    other = _write(tmp_path / "other.toml", "")
    assert _config.find_config(None, "V", home, environ={}) is None               # the defaults alone
    mine = _write(home / "config.toml", "")
    assert _config.find_config(None, "V", home, environ={}) == mine.resolve()
    assert _config.find_config(None, "V", home, environ={"V": str(other)}) == other.resolve()
    assert _config.find_config(other, "V", home, environ={"V": str(mine)}) == other.resolve()
    with pytest.raises(SettingsError, match="V names"):                          # a named file must be there
        _config.find_config(None, "V", home, environ={"V": str(tmp_path / "missing")})
    with pytest.raises(SettingsError, match="does not exist"):
        _config.find_config(tmp_path / "missing", "V", home, environ={})


def test_home_dir() -> None:
    assert _paths.home_dir("t", "T_HOME", {}) == Path.home() / ".t"
    assert _paths.home_dir("t", "T_HOME", {"T_HOME": "/x"}) == Path("/x")


def test_the_owners_file_wins_a_key_at_a_time_except_for_pins(tmp_path: Path) -> None:
    defaults = _write(tmp_path / "config.toml", '[a]\nx = 1\ny = ["d"]\nimage = "r@sha256:1"\n[k.one]\nb = 1\n')
    mine = _write(tmp_path / "mine.toml", '[a]\ny = ["m", "n"]\n[k.two]\nb = 2\n')
    loaded = _config.load(defaults, mine)
    assert loaded.values == {("a", "x"): 1, ("a", "y"): ["m", "n"], ("a", "image"): "r@sha256:1", ("k", "one", "b"): 1,
                             ("k", "two", "b"): 2}
    assert loaded.personal == {("a", "y"), ("k", "two", "b")}
    assert _config.load(defaults, None).values[("a", "y")] == ["d"]
    _write(mine, '[a]\nimage = "r:latest"\n[b]\nversion = "2"\n')
    with pytest.raises(SettingsError) as e:
        _config.load(defaults, mine)
    assert [p.split(" sets ")[1].split(":")[0] for p in e.value.problems] == ["a.image", "b.version"]


def test_environment_variables_win_except_for_pins() -> None:
    values = {("a", "port"): 1, ("a", "list"): ["x"], ("a", "image"): "r@sha256:1"}
    env = {"T_A_PORT": "2", "T_A_LIST": "p q", "T_A_IMAGE": "r:latest", "T_A_TYPO": "1", "T_HOME": "/h", "OTHER": "1"}
    v = _config.Values(values, "config.toml", "T", env)
    assert (v.port("a.port"), v.words("a.list"), v.text("a.image")) == (2, ("p", "q"), "r@sha256:1")
    v.unused_env(frozenset({"T_HOME"}))
    assert v.problems == ["T_A_IMAGE would change a.image, a pin: pins stay in config.toml",
                          "the environment variable T_A_TYPO isn't one of these settings"]
    bad = _config.Values(values, "config.toml", "T", {"T_A_PORT": "x"})
    bad.port("a.port")
    assert bad.problems == ["T_A_PORT must be a whole number of at least 1 and at most 65535, not 'x'"]


def test_set_value_keeps_the_rest(tmp_path: Path) -> None:
    text = '# c\n[a]\nimage = "old" # note\n[b]\nimage = "other"\n'
    assert _config.set_value(text, ("a", "image"), "new") == '# c\n[a]\nimage = "new" # note\n[b]\nimage = "other"\n'
    with pytest.raises(SettingsError, match="no c.image"):
        _config.set_value(text, ("c", "image"), "x")


def test_unused_names_are_problems() -> None:
    v = _config.Values({("a",): 1, ("b",): 2, ("c",): ""})
    v.text("a")
    v.has("c")
    v.unused(frozenset({("a",), ("b",), ("c",)}), "mine/config.toml")
    assert v.problems == ["mine/config.toml sets b, which isn't one of these settings (or isn't used with them)"]


def test_values_take_toml_types_and_text() -> None:
    v = _config.Values({("i",): 4, ("s",): "4", ("e",): "", ("w",): ["a", "b"], ("t",): "a b", ("f",): 0.5,
                        ("n",): 2, ("k", "x", "v"): 1, ("k", "y", "v"): 2, ("v",): "16"})
    assert (v.integer("i"), v.integer("s"), v.optional_integer("e"), v.optional_port("missing")) == (4, 4, None, None)
    assert (v.words("w"), v.words("missing")) == (("a", "b"), ())
    assert (v.number("f"), v.number("n"), v.text("v"), v.text("i")) == (0.5, 2.0, "16", "4")
    assert (v.has("e"), v.has("i"), v.has("missing")) == (False, True, False)
    assert v.children("k") == ("x", "y")
    assert v.problems == []


def test_flags_are_true_or_false() -> None:
    v = _config.Values({("a",): True, ("b",): False, ("c",): "true", ("d",): 1, ("e",): True}, "config.toml", "X",
                       {"X_B": "True", "X_E": "off"})
    assert (v.flag("a"), v.flag("b")) == (True, True)   # text only in a variable
    assert [v.flag(name) for name in ("c", "d", "e", "missing")] == [False] * 4
    assert v.problems == ["c must be true or false, not 'true'", "d must be true or false, not '1'",
                          "X_E must be true or false, not 'off'", "config.toml has no missing"]


def test_values_collect_every_problem() -> None:
    v = _config.Values({("p",): 70000, ("n",): "x", ("c",): "blue", ("e",): "", ("l",): [1], ("b",): True,
                        ("s",): "a b"})
    assert v.port("p") == 0
    assert v.integer("n") == 0
    assert v.choice("c", ("red", "green")) == "blue"
    v.text("e")
    v.text("missing")
    assert v.optional_port("also_missing") is None
    assert v.words("l") == ()
    assert v.integer("b") == 0
    assert v.text("l") == ""
    assert v.words("s") == ()                  # a list in a file is an array; text splits only in a variable
    with pytest.raises(SettingsError) as e:
        v.check()
    assert len(e.value.problems) == 9
    assert "config.toml has no missing" in e.value.problems


def test_report_streams_and_counts() -> None:
    seen: list[Line] = []
    r = Report(seen.append)
    r.section("Network")
    r.good("reached GitHub")
    r.warn("slow")
    assert r.ok
    r.bad("no model")
    assert not r.ok
    assert [line.render() for line in seen] == ["==> Network", "    ok reached GitHub", "    !! slow",
                                                "    FAIL no model"]
    assert r.failures[0].section == "Network"
    assert [w.level for w in r.warnings] == [Level.WARN]


def test_runner_runs_and_fails() -> None:
    runner = SubprocessRunner()
    done = runner.run([sys.executable, "-c", "print('hi')"])
    assert done.ok and done.stdout.strip() == "hi"
    soft = runner.run([sys.executable, "-c", "import sys; sys.exit(3)"], check=False)
    assert soft.returncode == 3
    with pytest.raises(CommandFailed, match="exit 4"):
        runner.run([sys.executable, "-c", "import sys; print('bad', file=sys.stderr); sys.exit(4)"])
    with pytest.raises(NotRunning, match="not installed"):
        runner.run(["no-such-program-anywhere"])
    env = runner.run([sys.executable, "-c", "import os; print(os.environ['X_TEST'])"], env={"X_TEST": "y"})
    assert env.stdout.strip() == "y"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        status = 200 if self.path == "/ok" else 404
        body = b'{"a": 1}' if status == 200 else b"missing"
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_http(server: str) -> None:
    http = UrllibHttp()
    ok = http.request("GET", server + "/ok")
    assert ok.ok and ok.json() == {"a": 1}
    missing = http.request("GET", server + "/nope")
    assert missing.status == 404 and missing.text == "missing"


def test_http_no_answer() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(NotRunning, match="did not answer"):
        UrllibHttp().request("GET", f"http://127.0.0.1:{port}/", timeout=5)


def test_runner_passes_input_unchanged(tmp_path: Path) -> None:
    """A script piped into a Linux sandbox keeps its LF line endings, also on Windows."""
    echo = "import sys; d = sys.stdin.buffer.read(); sys.stdout.write(repr(d))"
    done = SubprocessRunner().run([sys.executable, "-c", echo], input="a\nb\n\u00e9")
    assert done.stdout == repr("a\nb\n\u00e9".encode())
    (tmp_path / "x").write_text("", encoding="utf-8")
    here = SubprocessRunner().run([sys.executable, "-c", "import os; print(sorted(os.listdir()))"], cwd=tmp_path)
    assert here.stdout == "['x']\n"


def test_pin_writes_the_defaults_only_in_a_checkout(tmp_path: Path) -> None:
    """An installed tool's defaults are in site-packages, where an update would lose a pin."""
    checkout = tmp_path / "project" / "src" / "pkg" / "defaults" / "config.toml"
    checkout.parent.mkdir(parents=True)
    (tmp_path / "project" / "pyproject.toml").write_text("")
    assert _config.pin_target(checkout, "tool") == checkout
    installed = tmp_path / "venv" / "site-packages" / "pkg" / "defaults" / "config.toml"
    installed.parent.mkdir(parents=True)
    with pytest.raises(SettingsError, match=r"tool pin writes the defaults in a checkout"):
        _config.pin_target(installed, "tool")
