"""A fake computer for the Stack's tests: a Docker engine with the modelhearth compose project, nvidia-smi, WSL, and
vLLM, LiteLLM and Open WebUI answering on localhost."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from conftest import MINE

from modelhearth import Completed, NotRunning, Response, Settings, Stack, _vllm, load_settings
from modelhearth._docker import Docker
from modelhearth._settings import DockerSettings

SETTINGS = load_settings(MINE, environ={})   # at import, before conftest clears the environment
SERVED = _vllm.served(SETTINGS)[1]   # how vLLM serves the local model
PINNED = SETTINGS.litellm.image.pinned
VLLM_PINNED = SETTINGS.vllm.image.pinned
OWUI_PINNED = SETTINGS.openwebui.image.pinned
SERVICES = ("db", "litellm", "model", "openwebui", "vllm")   # vllm: the model service's old name
BOOT_LOG = [
    "2026-12-11T10:00:00.1Z (EngineCore pid=1) INFO 12-11 10:00:00 [core.py:1] expert cache layout enabled",
    "2026-12-11T10:00:01.12Z INFO 12-11 10:00:01 [model.py:2] Starting to load model /models/x",
    "2026-12-11T10:00:02Z Loading safetensors checkpoint shards:  50% 1/2\rLoading safetensors checkpoint shards: "
    "100% 2/2",
    "2026-12-11T10:00:30.5Z INFO 12-11 10:00:30 [gpu.py:3] Model loading took 18.2 GiB and 25.1 seconds",
    "2026-12-11T10:01:00.000000001Z INFO 12-11 10:01:00 [api.py:4] Application startup complete.",
]


class World:
    def __init__(self, *, wsl: bool = False) -> None:
        self.wsl = wsl
        self.calls: list[tuple[str, ...]] = []
        self.inputs: list[str] = []
        self.running: set[str] = set()       # compose services running
        self.created: set[str] = set()       # compose services with a container
        self.volumes: set[str] = set()
        self.image_digests = [PINNED, VLLM_PINNED, OWUI_PINNED]
        self.image_tags: list[str] = []     # of an image built here
        self.ready = True
        self.keys: dict[str, list[str]] = {}  # key -> models LiteLLM has for it
        self.made = 0
        self.vllm_up = True                  # something answers on :8000 (before PR 6: the script's vLLM)
        self.boot_after: int | None = None   # vLLM in the project answers after this many log reads
        self.log_reads = 0
        self.boot_log = list(BOOT_LOG)
        self.vllm_dies = False
        self.inspect_failures = 0            # docker container inspect calls to fail first (WSL busy)
        self.cloud_ok = True
        self.chats: list[dict[str, Any]] = []
        self.vram = [400]                    # MiB in use, one reading per call (the last repeats)
        self.ext_head = SETTINGS.vllm.extension.commit
        self.model_in_volume = True
        self.keep_alive = False
        self.spawned: list[tuple[str, ...]] = []
        self.metrics: list[str] = []
        self.owui_other = False              # something else answers on :3000
        self.owui_dies = False               # Open WebUI's container stops while starting
        self.owui_urls = ["http://litellm:4000/v1"]   # the connections its database keeps
        self.owui_reaches_litellm = True
        self.python: list[tuple[tuple[str, ...], str]] = []   # docker run ... python3 - and the script it got
        self.started_at = "0001-01-01T00:00:00Z"   # what docker inspect says (Docker's zero time: never started)
        self.labels: dict[str, str] = {}    # the model container's, from the compose file it was made from
        self.log_since: list[str] = []      # docker logs --since, as asked
        self.on_8000: list[str] = []        # containers outside the project that publish port 8000

    # vLLM's state

    def vllm_answers(self) -> bool:
        if self.boot_after is None:
            return self.vllm_up
        return "model" in self.running and self.log_reads >= self.boot_after

    # The runner

    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = None, env: Mapping[str, str] | None = None,
            cwd: Path | None = None) -> Completed:
        args = tuple(args)
        self.calls.append(args)
        if input is not None:
            self.inputs.append(input)
        if args[:4] == ("wsl.exe", "-d", "Ubuntu", "--exec"):
            inner = args[4:]
            if inner[0] != "docker":
                return self._wsl(inner, args)
            args = inner
        if args[0] == "nvidia-smi":
            return self._gpu(args)
        assert args[0] == "docker", args
        return self._docker(args[1:], args)

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        self.calls.append(tuple(args))
        return 0

    def spawn(self, args: Sequence[str]) -> None:
        self.spawned.append(tuple(args))
        self.keep_alive = True

    def _done(self, args: tuple[str, ...], out: str = "", code: int = 0, err: str = "") -> Completed:
        return Completed(args, code, out, err)

    def _gpu(self, args: tuple[str, ...]) -> Completed:
        used = self.vram.pop(0) if len(self.vram) > 1 else self.vram[0]
        if "name" in args[1]:
            return self._done(args, f"NVIDIA GeForce RTX 5070 Ti, 590.1, {used}, 16303\n")
        if "memory.total" in args[1]:
            return self._done(args, f"{used}, 16303\n")
        return self._done(args, f"{used}\n")

    def _wsl(self, inner: tuple[str, ...], args: tuple[str, ...]) -> Completed:
        if inner[0] == "/usr/lib/wsl/lib/nvidia-smi":
            return self._gpu(inner)
        if inner[0] == "cat" and inner[1] == "/proc/meminfo":
            return self._done(args, "MemTotal:       50331648 kB\nMemAvailable:   25165824 kB\n")
        if inner[0] == "pgrep":
            return self._done(args, code=0 if self.keep_alive else 1)
        if inner[0] == "pkill":
            self.keep_alive = False
            return self._done(args)
        if inner[0] == "wslpath":
            return self._done(args, wsl_path(inner[2]) + "\n")
        assert inner[:2] == ("sh", "-c"), inner
        script = inner[2]
        if "api_key" in script:
            return self._done(args, "")
        if "echo $HOME" in script:
            return self._done(args, "/home/me\n")
        raise AssertionError(f"unexpected WSL script {script}")

    def _docker(self, d: tuple[str, ...], args: tuple[str, ...]) -> Completed:
        if d[0] in ("info", "version") or d[:2] == ("compose", "version"):
            return self._done(args, "29.0")
        if d[:2] == ("compose", "-p"):
            assert d[2:5] == ("modelhearth", "-f", "-"), d
            return self._compose(d[5:], args)
        if d[:2] == ("container", "inspect"):
            service = d[2].removeprefix("id-")
            if self.inspect_failures:
                self.inspect_failures -= 1
                return self._done(args, code=1)
            return self._done(args, json.dumps([{"Image": f"sha256:{service}", "State": {
                "Running": service in self.running, "StartedAt": self.started_at},
                "Config": {"Labels": self.labels if service == "model" else {}}}]))
        if d[:2] == ("image", "inspect"):
            return self._done(args, json.dumps([{"RepoDigests": self.image_digests,
                                                "RepoTags": self.image_tags}]))
        if d[:2] == ("volume", "inspect"):
            return self._done(args, json.dumps([{"Name": d[2]}])) if d[2] in self.volumes else self._done(args, code=1)
        if d[:2] == ("volume", "create"):
            self.volumes.add(d[-1])
            return self._done(args, d[-1])
        if d[:3] == ("ps", "--filter", "publish=8000"):
            return self._done(args, "".join(f"{n}\n" for n in self.on_8000)
                              + ("modelhearth-model-1\n" if "model" in self.running else ""))
        if d[0] == "ps":
            return self._done(args, "litellm\nlitellm-db\n")
        if d[0] == "logs":
            return self._logs(d, args)
        if d[0] == "exec" and "pg_dump" in d:
            return self._done(args, "CREATE TABLE x;\n-- PostgreSQL database dump complete\n")
        if d[0] == "run" and "--gpus" in d:
            return self._done(args, "GPU 0: NVIDIA GeForce RTX 5070 Ti (UUID: GPU-x)\n")
        if d[0] == "run" and "du -sh" in d[-1]:
            return self._done(args, "43G\n")
        if d[0] == "run" and "model-ok" in d[-1]:   # the volumes' check (without the extension's HEAD when it's off)
            head = self.ext_head if "cat /ext/.git/HEAD" in d[-1] else ""
            return self._done(args, f"{head}\n" + ("model-ok\n" if self.model_in_volume else ""))
        if d[0] == "run" and d[-1] == "-" and "python3" in d:   # run ... --entrypoint python3 IMAGE -
            script = self.inputs[-1]
            self.python.append((d, script))
            if "moves = " in script:
                return self._done(args, "1\n")   # the connection fix moved one URL
            if "shutil.rmtree" in script:
                return self._done(args, "3\n")   # a restore unpacked three files
            return self._done(args)
        if d[0] == "exec" and d[-2:] == ("python3", "-"):
            if "openwebui" not in self.running:
                return self._done(args, code=1, err="container is not running")
            reached = "200" if self.owui_reaches_litellm else "URLError: Name or service not known"
            return self._done(args, json.dumps({"litellm": reached, "urls": self.owui_urls}) + "\n")
        if d[:2] == ("rm", "--force"):
            self.running.discard(d[2].removeprefix("id-"))
            self.created.discard(d[2].removeprefix("id-"))
            return self._done(args, d[2])
        if d[0] in ("exec", "start", "run"):
            return self._done(args)
        raise AssertionError(f"unexpected docker call {d}")

    def _compose(self, sub: tuple[str, ...], args: tuple[str, ...]) -> Completed:
        if sub[0] in ("up", "create"):
            services = [s for s in sub[1:] if not s.startswith("-")]
            assert services, "compose up and create always name their services"
            self.created |= set(services)
            self.volumes.add("modelhearth_litellm-db")
            if "openwebui" in services:
                self.volumes.add("modelhearth_openwebui")
            if sub[0] == "up":
                self.running |= set(services)
                if "model" in services:
                    self.log_reads = 0
                    self.labels = json.loads(self.inputs[-1])["services"]["model"]["labels"]
        elif sub[0] == "stop":
            self.running -= set(sub[1:])
        elif sub[0] == "ps":
            rows = [{"ID": f"id-{s}", "Service": s, "State": "running" if s in self.running else "exited",
                     "Health": ""} for s in SERVICES if s in self.created]
            return self._done(args, "\n".join(json.dumps(r) for r in rows))
        elif sub[0] == "logs":
            return self._done(args, f"{sub[-1]} log line\n")
        return self._done(args)

    def _logs(self, d: tuple[str, ...], args: tuple[str, ...]) -> Completed:
        """docker logs --timestamps --since T CONTAINER: the boot log, a line more on each read."""
        assert d[-1] == "id-model", d
        self.log_since.append(d[d.index("--since") + 1])
        self.log_reads += 1
        if self.vllm_dies and self.log_reads >= 2:
            self.running.discard("model")
        return self._done(args, "\n".join(self.boot_log[:self.log_reads + 1]) + "\n")

    # HTTP

    def request(self, method: str, url: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30) -> Response:
        auth = (headers or {}).get("Authorization", "")
        if url.startswith("http://localhost:8000"):
            return self._vllm(method, url[len("http://localhost:8000"):], json)
        if url.startswith("http://localhost:3000"):
            if self.owui_other or ("openwebui" in self.running and not self.owui_dies):
                return self._answer(200, {"status": True})
            if self.owui_dies:
                self.running.discard("openwebui")
            raise NotRunning("Open WebUI isn't running")
        assert url.startswith("http://localhost:4000"), url
        path = url[len("http://localhost:4000"):]
        if "litellm" not in self.running:
            raise NotRunning("nothing on 4000")
        if path.startswith("/health/"):
            return self._answer(200 if self.ready else 503, {})
        if path == "/key/generate":
            assert auth.startswith("Bearer sk-")
            self.made += 1
            key = f"sk-made-{json['key_alias']}"
            self.keys[key] = list(json["models"])
            return self._answer(200, {"key": key})
        if path == "/key/update":
            self.keys[json["key"]] = list(json["models"])
            return self._answer(200, {})
        if path.startswith("/key/info?key="):
            key = path.split("=", 1)[1]
            return self._answer(200, {"info": {"models": self.keys.get(key, [])}})
        if path == "/v1/models":
            return self._answer(401, {"error": "no key"})
        if path == "/v1/chat/completions":
            self.chats.append(json)
            key = auth.removeprefix("Bearer ")
            if json["model"] not in self.keys.get(key, []):
                return self._answer(401, {"error": "not allowed"})
            if json["model"].startswith("cloud/") and not self.cloud_ok:
                return self._answer(404, {"error": "No endpoints found"})
            if json.get("tools"):
                return self._answer(200, {"choices": [{"message": {"tool_calls": [
                    {"function": {"name": "search_web", "arguments": '{"query": "vLLM"}'}}]}}]})
            return self._answer(200, {"choices": [{"message": {"content": "ready"}}]})
        raise AssertionError(f"unexpected request {method} {url}")

    def _vllm(self, method: str, path: str, body: Any) -> Response:
        if not self.vllm_answers():
            if path == "/health":
                return self._answer(503, {})
            raise NotRunning("nothing on 8000")
        if path == "/health":
            return self._answer(200, {})
        if path == "/v1/models":
            return self._answer(200, {"data": [{"id": name} for name in SERVED.served_names]})
        if path == "/v1/chat/completions":
            self.chats.append(body)
            words = len(body["messages"][0]["content"].split())
            usage = {"prompt_tokens": words, "completion_tokens": min(body["max_tokens"], 8)}
            return self._answer(200, {"choices": [{"message": {"content": "ok then"}}], "usage": usage})
        if path == "/metrics":
            text = self.metrics.pop(0) if len(self.metrics) > 1 else (self.metrics[0] if self.metrics else "")
            return Response(200, text.encode())
        if path == "/collective_rpc":
            return self._answer(200, {"results": [{"bank_slots": 56, "profile": "x",
                                                   "engine": {"hit_rate": 0.84, "promotions": 3}}]})
        raise AssertionError(f"unexpected vLLM request {method} {path}")

    def _answer(self, status: int, body: Any) -> Response:
        return Response(status, json.dumps(body).encode())


def wsl_path(path: str) -> str:
    """What the fake wslpath -a answers: C:/x is /mnt/c/x, a POSIX path stays as it is."""
    path = path.replace("\\", "/")
    return f"/mnt/{path[0].lower()}{path[2:]}" if path[1:2] == ":" else path


def cloud_only(settings: Settings = SETTINGS) -> Settings:
    """The same settings with no local model in the model list."""
    litellm = settings.litellm
    return replace(settings, litellm=replace(litellm, models=tuple(m for m in litellm.models if not m.vllm)))


def no_expert_cache(settings: Settings = SETTINGS) -> Settings:
    """The same settings without [model.expert_cache] on the local model."""
    litellm = settings.litellm
    models = tuple(replace(m, vllm=replace(m.vllm, expert_cache=None)) if m.vllm else m for m in litellm.models)
    return replace(settings, litellm=replace(litellm, models=models))


def make(tmp_path: Path, world: World, settings: Settings = SETTINGS) -> Stack:
    # Never the real backups folder
    stack = Stack(settings, runner=world, http=world, data_dir=tmp_path)
    stack._backups = tmp_path / "backups"
    stack._sleep = lambda s: None
    ticks = iter(range(0, 10**6, 5))
    stack._clock = lambda: float(next(ticks))
    stack._docker = Docker(world, DockerSettings("wsl" if world.wsl else "native", "Ubuntu", None, None),
                           platform="win32" if world.wsl else "linux", spawn=world.spawn)
    stack._secrets.dir.mkdir(parents=True, exist_ok=True)
    if world.model_in_volume:
        world.volumes |= {"modelhearth_models", "modelhearth_vllm-ext"}
    return stack


def lines(report: Any) -> list[str]:
    return [line.render() for line in report.lines]
