"""Basalt as the local model's engine: its settings, command, log, setup and start, and its model files' download."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
from collections.abc import Iterator, Sequence
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import MINE
from stackworld import CARD, World, lines, make

from modelhearth._basalt import ARCHITECTURES, PACK_VERSION, BasaltEngine, BasaltMilestones, activity
from modelhearth._basalt_image import image_name
from modelhearth._engine import Place
from modelhearth._engines import engine_for
from modelhearth._errors import ModelhearthError
from modelhearth._models import BasaltModel, read_models
from modelhearth._report import Report
from modelhearth._runner import Completed
from modelhearth._settings import Settings, load_settings

NAME = "local/basalt"
SHA = "b" * 64
ENTRY = f"""
[[model]]
name = "{NAME}"
engine = "basalt"
repo = "org/X-Basalt"
revision = "{'0' * 40}"
file = "X.basalt"
sha256 = "{SHA}"
served_names = ["qwen4"]
context = 131072
output = 32768
"""
MORE = 'kv = "int8"\nmax_running = 4\nvision = true\nargs = ["--spec", "8"]\n'


def settings(folder: Path, more: str = MORE) -> Settings:
    """The test settings with a Basalt model in use, beside the one on vLLM."""
    folder.mkdir()
    shutil.copyfile(MINE, folder / "config.toml")
    with (folder / "config.toml").open("a", encoding="utf-8") as f:
        f.write(f'\n[model]\nuse = "{NAME}"\n')
    (folder / "models.toml").write_text((MINE.parent / "models.toml").read_text(encoding="utf-8") + ENTRY + more,
                                        encoding="utf-8")
    return load_settings(folder / "config.toml", environ={})


def engine(s: Settings) -> BasaltEngine:
    found = engine_for(s)
    assert isinstance(found, BasaltEngine)
    return found


class BasaltWorld(World):
    """World with Basalt's image and its model file in the volume, or not."""

    def __init__(self) -> None:
        super().__init__()
        self.written = SHA                 # the .sha256 beside the file; "": no file
        self.image_here = True
        self.buildx = True
        self.code = 0                      # the download's exit code
        self.downloads: list[tuple[tuple[str, ...], str]] = []
        self.hub = [{"type": "file", "path": "X.basalt", "size": 34 * 10**9, "lfs": {"oid": SHA}}]
        self.checked: list[tuple[str, ...]] = []      # the file's header, read before the questions
        self.refused = ""                             # what that says against it
        self.boot_log = ["2026-12-15T18:17:17Z [server] planning weight allocation",
                         "2026-12-15T18:17:40Z [server] weights  loaded, ctx=131072 images=off"]

    def run(self, args: Sequence[str], **more: Any) -> Completed:
        if args[0] == sys.executable:
            self.checked.append(tuple(args))
            assert "def check(" in more["input"]
            return self._done(tuple(args), f"    {self.refused}\n", 1 if self.refused else 0)
        return super().run(args, **more)

    def _docker(self, d: tuple[str, ...], args: tuple[str, ...]) -> Completed:
        if d[:2] == ("image", "inspect") and d[2].startswith("modelhearth-basalt") and not self.image_here:
            return self._done(args, code=1)
        if d[:2] == ("buildx", "version"):
            return self._done(args, code=0 if self.buildx else 1)
        if d[0] == "run" and ".sha256" in d[-1]:
            return self._done(args, f"{self.written}\n", 0 if self.written else 1)
        return super()._docker(d, args)

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        if input is not None and "run" in args:
            self.downloads.append((tuple(args), input))
            if self.code == 0:
                self.written = SHA
            return self.code
        return super().interactive(args)


# The model list


def problems(tmp_path: Path, text: str) -> list[str]:
    found: list[str] = []
    (tmp_path / "models.toml").write_text(text, encoding="utf-8")
    read_models(tmp_path / "models.toml", found.append)
    return found


def test_a_basalt_model(tmp_path: Path) -> None:
    (tmp_path / "models.toml").write_text(ENTRY, encoding="utf-8")
    found = read_models(tmp_path / "models.toml", pytest.fail)[0]
    assert found.basalt == BasaltModel("org/X-Basalt", "0" * 40, "X.basalt", SHA, "qwen4")
    assert (found.engine, found.served_name, found.vllm) == ("basalt", "qwen4", None)
    assert problems(tmp_path, ENTRY + MORE) == []


@pytest.mark.parametrize(("old", "new", "problem"), [
    ('file = "X.basalt"', 'file = "X.gguf"', "file must be the .basalt model file"),
    (f'sha256 = "{SHA}"', 'sha256 = "abc"', "sha256 must be the file's sha256, 64 hex digits"),
    ('["qwen4"]', '["qwen4", "x"]', "served_names must be one name"),
    ("output = 32768", "output = 32768\nmax_running = 65", "max_running is at most 64"),
    ("output = 32768", "output = 32768\nmax_running = 0", "max_running must be a whole number above 0"),
    ("output = 32768", 'output = 32768\nkv = "a b"', "kv must be a KV cache format"),
    ("output = 32768", 'output = 32768\nfolder = "x"', "a model on basalt has no folder"),
])
def test_a_bad_basalt_model_is_a_problem(tmp_path: Path, old: str, new: str, problem: str) -> None:
    assert ENTRY.count(old) == 1
    assert any(problem in p for p in problems(tmp_path, ENTRY.replace(old, new)))


# What runs


def test_its_service(tmp_path: Path) -> None:
    s = settings(tmp_path / "mine")
    service = engine(s).service("secret")
    assert service["image"] == image_name(s)
    assert service["volumes"] == ["models:/models:ro", "basalt:/data"]
    command = service["command"]
    assert command[:6] == ["serve", f"/models/basalt/{SHA[:12]}/X.basalt", "--alias", "qwen4", "--host", "0.0.0.0"]
    given = dict(zip(command, command[1:], strict=False))
    assert (given["--port"], given["--max-context"], given["--max-running"]) == ("8000", "131072", "4")
    assert (given["--kv"], given["--vision"], given["--health-loading"]) == ("int8", "dynamic", "503")
    assert [command[i + 1] for i, a in enumerate(command) if a == "--allowed-host"] == ["model"]
    assert command[-4:] == ["--spec", "8", "--api-key", "secret"]
    plain = engine(settings(tmp_path / "plain", "")).service(None)["command"]
    assert not {"--kv", "--vision", "--api-key"} & set(plain)


def test_a_model_may_name_its_own_image(tmp_path: Path) -> None:
    image = f"registry.example/basalt@sha256:{'a' * 64}"
    e = engine(settings(tmp_path / "mine", f'image = "{image}"\n'))
    assert (e.image, e.image_setting) == (image, f"{NAME}'s image in the model list")


# Its log

START = """\
[server] legend   pp=prompt read  tg=generation  c=cached  acc=drafts accepted
[server] warning  no api key, open to the network (--api-key KEY)
[server] warning: this CPU has no AVX-512: the expert kernels run on AVX-2
[server] planning weight allocation
[server] warning: the n-gram table (/models/x.basalt) is on a rotational disk (sdd): it can stall a prompt
[server] placed   cuda0 11.9GiB 2.2s
[server] loading model weights [=====                   ]  4.1/19.6 GiB  3141 MB/s
[server] loaded   19.6GiB 17.0s  cuda0=11.9GiB ram=7.7GiB
[server] warning: something new
[server] slots    slots 4 × up to 131072 ctx, others queue
[server] weights  loaded, ctx=131072 images=off
"""


def test_the_startup_milestones() -> None:
    watch = BasaltMilestones()
    said, phases = [], []
    for line in START.splitlines():
        said += watch.feed(line)
        phases.append(watch.phase)
    assert said == ["placed: cuda0 11.9GiB 2.2s", "loaded: 19.6GiB 17.0s  cuda0=11.9GiB ram=7.7GiB",
                    "!! warning: something new", "slots: slots 4 × up to 131072 ctx, others queue",
                    "weights: loaded, ctx=131072 images=off"]
    assert "loading weights 4.1/19.6 GiB" in phases and phases[0] == "starting container"
    assert watch.last == "weights  loaded, ctx=131072 images=off"
    assert watch.feed("basalt crash: error: out of memory") == ["!! basalt crash: error: out of memory"]


@pytest.mark.parametrize(("line", "said"), [
    ("[server] s4 done  pp=7473/0c 1.8s 4092t/s  tg=400 212.5t/s acc=67% dl=2.8  ttft=2.0s  end=length  hit=94.8%",
     "done: prompt 7,473 tok, prefill 4,092 tok/s, first token 2.0s | output 400 tok, decode 212 tok/s | "
     "drafts accepted 67%"),
    ("[server] s1 done  pp=51/50c 0.0s  tg=800 268.8t/s acc=77% dl=3.6  ttft=0.0s  end=cancelled",
     "done: prompt 51 tok (50 from prefix cache), first token 0.0s | output 800 tok, decode 269 tok/s | "
     "drafts accepted 77% | ended: cancelled"),
    ("[server] s? done  pp=9/0c  tg=0  end=stop", "done: prompt 9 tok | output 0 tok"),
    ("[server] live | s3 tg=773/800 204.2t/s | s4 tg=471/800 123.3t/s | total 328t/s",
     "  generating at 328 tok/s | running 2"),
    ("[server] live | s4 tg=1/400 | total 0t/s", None),
    ("[server] request prompt 51 cached 0 output 0 prompt_read 258 ms", None),
    ("[server] error: refused Host 'x' from 172.21.0.1", "!! error: refused Host 'x' from 172.21.0.1"),
    ("[server] warning  no api key, open to the network (--api-key KEY)", None),
    ("[server] warning: max tokens reached while thinking, no answer (set reasoning_budget_tokens)", None),
])
def test_the_activity_view(line: str, said: str | None) -> None:
    assert activity(line) == said


# The stack


def test_start_status_and_test(tmp_path: Path) -> None:
    world = BasaltWorld()
    world.vllm_up, world.boot_after = False, 2
    world.volumes.add("modelhearth_models")
    s = settings(tmp_path / "mine")
    stack = make(tmp_path / "data", world, s)
    started = stack.start()
    text = "\n".join(lines(started))
    assert started.ok, text
    assert "launched (context 131072, up to 4 requests at once, KV int8, vision on, name: qwen4, api key: off)" in text
    assert {p.part.value: p for p in stack.status()}["model"].detail == f"{NAME} on Basalt"
    world.image_tags = [image_name(s)]
    tested = "\n".join(lines(stack.test()))
    assert f"running the pinned image {image_name(s)}" in tested and "Basalt health" in tested
    world.image_tags = ["modelhearth-basalt:older"]
    assert "the running model image doesn't match [basalt] in the defaults" in "\n".join(lines(stack.test()))


@pytest.mark.parametrize(("vram", "said"), [
    ([4500], "other programs use 4500 MiB of the card's memory"),       # they keep it: start with the rest
    ([15000, 9000, 900], "VRAM in use before start: 900 MiB"),          # the model before this one letting go of it
    ([15000, 4500, 4490], "other programs use 4500 MiB"),
])
def test_start_never_waits_for_other_programs(tmp_path: Path, vram: list[int], said: str) -> None:
    """Basalt puts what fits on the card and the rest in RAM, so a desktop's browser must not stop it."""
    world = BasaltWorld()
    world.vllm_up, world.boot_after, world.vram = False, 2, vram
    world.volumes.add("modelhearth_models")
    started = make(tmp_path / "data", world, settings(tmp_path / "mine")).start("model")
    text = "\n".join(lines(started))
    assert started.ok and said in text and "waiting for VRAM" not in text, text


def test_a_model_that_can_not_load_is_not_ready(tmp_path: Path) -> None:
    """Without room on the card Basalt says what is missing and stops, after a moment in which its /health is "ok" with
    nothing loaded. Docker then starts it again and again."""
    world = BasaltWorld()
    world.vllm_up, world.boot_after = False, 1
    world.health, world.restarts = {"status": "ok", "loaded": False}, [0, 0, 0, 0, 1]
    world.boot_log.append("2026-12-15T18:17:41Z [server] error: no VRAM is left for the expert cache")
    world.volumes.add("modelhearth_models")
    started = make(tmp_path / "data", world, settings(tmp_path / "mine")).start("model")
    text = "\n".join(lines(started))
    assert not started.ok and "error: no VRAM is left" in text and "the container stopped" in text, text
    assert "ready on http://localhost:8000" not in text
    assert any("stop" in call and "model" in call for call in world.calls)


def test_a_name_moved_to_another_engine_is_noticed(tmp_path: Path) -> None:
    """The running container has the same model name, from before the model list moved it to Basalt."""
    world = BasaltWorld()
    world.volumes.add("modelhearth_models")
    stack = make(tmp_path / "data", world, settings(tmp_path / "mine"))
    world.running.add("model")
    world.created.add("model")
    world.labels = {"modelhearth.model": f"{NAME} on vLLM"}
    detail = {p.part.value: p for p in stack.status()}["model"].detail
    assert detail == f"{NAME} on vLLM, not {NAME} on Basalt, the model in use (modelhearth restart model)"


def test_start_says_what_setup_has_to_fetch(tmp_path: Path) -> None:
    s = settings(tmp_path / "mine")
    world = BasaltWorld()
    docker = make(tmp_path / "data", world, s)._docker
    with pytest.raises(ModelhearthError, match="X.basalt isn't in the volume modelhearth_models"):
        world.volumes.discard("modelhearth_models")
        engine(s).check_files(docker)
    world.volumes.add("modelhearth_models")
    engine(s).check_files(docker)
    world.written = "c" * 64          # another file's
    with pytest.raises(ModelhearthError, match="modelhearth model download local/basalt"):
        engine(s).check_files(docker)
    world.image_here = False
    with pytest.raises(ModelhearthError, match="no image modelhearth-basalt:.* model download local/basalt makes it"):
        engine(s).check_files(docker)


# Setup


def place(tmp_path: Path, world: BasaltWorld, s: Settings) -> Place:
    return Place(make(tmp_path / "data", world, s)._docker, world, world, tmp_path, False)


def test_setup_builds_the_image_and_downloads_the_model_once(tmp_path: Path) -> None:
    s = settings(tmp_path / "mine")
    world = BasaltWorld()
    world.written, world.image_here = "", False
    r, where = Report(), place(tmp_path, world, s)
    assert engine(s).setup_image(where, r), lines(r)
    assert any("build" in c and image_name(s) in c for c in world.calls)
    engine(s).setup_files(where, r)
    (command, script), = world.downloads
    assert command[-6:] == ("-", f"https://huggingface.co/org/X-Basalt/resolve/{'0' * 40}/X.basalt",
                            f"/models/basalt/{SHA[:12]}/X.basalt", SHA, str(PACK_VERSION), ",".join(ARCHITECTURES))
    assert script == files("modelhearth").joinpath("payload/basalt_pack.py").read_text(encoding="utf-8")
    engine(s).setup_files(where, r)
    assert r.ok and len(world.downloads) == 1


def test_setup_says_when_the_download_fails(tmp_path: Path) -> None:
    s = settings(tmp_path / "mine")
    world = BasaltWorld()
    world.written, world.code = "", 1
    r, where = Report(), place(tmp_path, world, s)
    engine(s).setup_files(where, r)
    assert not r.ok and "Run the command again to go on where it stopped" in "\n".join(lines(r))


@pytest.mark.parametrize(("card", "said"), [
    ({**CARD, "name": "RTX 4090", "compute_cap": "8.9"}, "RTX 4090: Basalt, which runs local/basalt, needs a"),
    ({**CARD, "driver_version": "572.16"}, "driver is 572.16, and Basalt needs 580 or newer"),
    # A driver too old to know compute_cap
    ({k: v for k, v in CARD.items() if k != "compute_cap"} | {"driver_version": "470.1"}, "driver is 470.1"),
    (None, "no NVIDIA card found"),
])
def test_a_card_basalt_can_not_use(tmp_path: Path, card: dict[str, str] | None, said: str) -> None:
    s = settings(tmp_path / "mine")
    world = BasaltWorld()
    world.card = card
    r = Report()
    assert not engine(s).check_card(place(tmp_path, world, s).card(), r)
    assert said in "\n".join(lines(r))


def test_a_card_basalt_can_use(tmp_path: Path) -> None:
    s, r = settings(tmp_path / "mine"), Report()
    assert engine(s).check_card(place(tmp_path, BasaltWorld(), s).card(), r)
    assert lines(r) == ["    ok NVIDIA GeForce RTX 5070 Ti, 16 GB, driver 590.1"]


# The download (payload/basalt_pack.py), against a web server of its own


def pack(*, magic: bytes = b"BASALTMF", version: int = PACK_VERSION, architecture: str = "qwen4exp") -> bytes:
    meta = json.dumps({"name": "X", "gguf_kv": {"general.architecture": architecture}}).encode()
    body = bytes(range(256)) * 1200
    at = 65536
    size = at + len(body) + len(meta)
    table = b"".join(struct.pack("<64sQQ48x", name, offset, length) for name, offset, length in
                     ((b"experts", at, len(body)), (b"meta", at + len(body), len(meta))))
    return (struct.pack("<8sIIQ40x", magic, version, 2, size) + table).ljust(at, b"\0") + body + meta


class Files:
    """Serves one file with ranges, as Hugging Face does, and can cut an answer short."""

    def __init__(self) -> None:
        self.data = b""
        self.cuts = 0                  # answers to stop halfway
        self.empty = False             # answer the download with nothing
        self.sent = 0
        self.starts: list[int] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                first, _, last = self.headers["Range"].removeprefix("bytes=").partition("-")
                part = outer.data[int(first):int(last) + 1 if last else None]
                outer.starts.append(int(first))
                if not last and outer.empty:
                    part = b""
                self.send_response(206)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                if not last and outer.cuts:
                    outer.cuts -= 1
                    part = part[:len(part) // 2]
                outer.sent += len(part)
                self.wfile.write(part)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/X.basalt"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def web() -> Iterator[Files]:
    served = Files()
    yield served
    served.server.shutdown()
    served.server.server_close()


def fetch(web: Files, path: Path, sha256: str = "") -> subprocess.CompletedProcess[str]:
    script = files("modelhearth").joinpath("payload/basalt_pack.py").read_text(encoding="utf-8")
    return subprocess.run([sys.executable, "-", web.url, str(path), sha256 or hashlib.sha256(web.data).hexdigest(),
                           str(PACK_VERSION), ",".join(ARCHITECTURES)], input=script, capture_output=True, text=True,
                          timeout=120)


def test_a_download_is_checked_and_marked(tmp_path: Path, web: Files) -> None:
    web.data = pack()
    path = tmp_path / "basalt" / "X.basalt"
    done = fetch(web, path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert path.read_bytes() == web.data and "X (qwen4exp)" in done.stdout
    assert (tmp_path / "basalt" / "X.basalt.sha256").read_text() == hashlib.sha256(web.data).hexdigest() + "\n"
    assert not (tmp_path / "basalt" / "X.basalt.part").exists()


def test_a_download_goes_on_where_it_stopped(tmp_path: Path, web: Files) -> None:
    web.data, web.cuts = pack(), 1
    path = tmp_path / "X.basalt"
    (tmp_path / "X.basalt.part").write_bytes(web.data[:100000])   # from an earlier run
    done = fetch(web, path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert path.read_bytes() == web.data and 100000 in web.starts and 0 in web.starts
    assert max(web.starts) > 100000


def test_a_file_without_its_mark_is_checked_not_downloaded(tmp_path: Path, web: Files) -> None:
    """One copied into the volume by hand, or whose run stopped during the check."""
    web.data = pack()
    path = tmp_path / "X.basalt"
    path.write_bytes(web.data)
    assert fetch(web, path).returncode == 0
    assert web.sent < len(web.data) and (tmp_path / "X.basalt.sha256").exists()


def test_a_wrong_hash_leaves_nothing(tmp_path: Path, web: Files) -> None:
    web.data = pack()
    done = fetch(web, tmp_path / "X.basalt", "e" * 64)
    assert done.returncode == 1 and "deleted it" in done.stdout
    assert list(tmp_path.iterdir()) == []


def test_empty_answers_stop_the_download(tmp_path: Path, web: Files) -> None:
    web.data, web.empty = pack(), True
    script = files("modelhearth").joinpath("payload/basalt_pack.py").read_text(encoding="utf-8")
    space: dict[str, Any] = {"__name__": "basalt_pack"}
    exec(compile(script, "basalt_pack.py", "exec"), space)
    space["time"] = SimpleNamespace(sleep=lambda seconds: None, monotonic=lambda: 0.0)
    with pytest.raises(space["Stop"], match="the download keeps stopping"):
        space["download"](web.url, str(tmp_path / "X.basalt.part"), len(web.data))
    assert len(web.starts) == space["TRIES"]


@pytest.mark.skipif(sys.platform == "win32", reason="the lock is the container's, which runs Linux")
def test_a_second_download_stops(tmp_path: Path, web: Files) -> None:
    import fcntl
    web.data = pack()
    held = os.open(tmp_path, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = fetch(web, tmp_path / "X.basalt")
    finally:
        os.close(held)
    assert done.returncode == 1 and "another download of it is still running" in done.stdout
    assert list(tmp_path.iterdir()) == []


def test_setup_says_when_docker_can_not_build(tmp_path: Path) -> None:
    s = settings(tmp_path / "mine")
    world = BasaltWorld()
    world.image_here, world.buildx = False, False
    r = Report()
    assert not engine(s).setup_image(place(tmp_path, world, s), r)
    assert "Docker has no buildx here" in "\n".join(lines(r)) and not any("build" in c for c in world.calls)


@pytest.mark.parametrize(("data", "said"), [
    (pack(architecture="llama"), "its model's architecture is llama, which this Basalt doesn't run"),
    (pack(version=3), "it is a version 3 .basalt file, and this Basalt reads version 2"),
    (pack(magic=b"GGUF\0\0\0\0"), "it isn't a .basalt model file"),
])
def test_a_model_basalt_can_not_run_is_refused_before_the_download(tmp_path: Path, web: Files, data: bytes,
                                                                   said: str) -> None:
    web.data = data
    done = fetch(web, tmp_path / "X.basalt")
    assert done.returncode == 1 and said in done.stdout
    assert list(tmp_path.iterdir()) == [] and web.sent < len(data)


def test_switching_between_the_engines(tmp_path: Path) -> None:
    s = settings(tmp_path / "mine")
    other = replace(s, model=replace(s.model, use="local/qwen4-35b-a3b"))
    a, b = engine_for(s), engine_for(other)
    assert a is not None and b is not None
    assert (a.title, a.image_setting, b.title, b.image_setting) == ("Basalt", "[basalt]", "vLLM", "vllm.image")
