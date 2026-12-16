"""Basalt as an engine (github.com/jesdga95/basalt): one program with its own model files (.basalt packs), for NVIDIA
Blackwell cards. Its command line, startup milestones, live activity view and counters, and what setup fetches for it.
Its image is built by _basalt_image.py; payload/basalt_pack.py downloads a pack inside it.
"""

from __future__ import annotations

import re
import sys
from typing import Any

from . import _basalt_image, _hub, _project
from ._docker import Docker
from ._engine import Client, Engine, Milestones, Place, Watch, gpu_in_container
from ._errors import ModelhearthError, NotRunning, SettingsError
from ._http import Http
from ._models import BasaltModel, GatewayModel
from ._report import Report
from ._settings import Settings

# The architectures of the models Basalt 0.7.3 runs (docs/models/index.md in its release) and the version of the
# .basalt files it reads (tools/model_file.py there). A new [basalt] version may need new ones.
ARCHITECTURES = ("qwen4exp", "deepseek41", "qwen35", "qwen35moe", "hy4flash", "inkling2", "ernie55", "gemma4",
                 "glm5next")
PACK_VERSION = 2
# What its release needs: a Blackwell card (compute capability 12) and a driver with CUDA 13
COMPUTE_CAPABILITY, DRIVER = 12.0, 580
MOUNT = "/models"                                    # where its container has the models volume
PACKS = "basalt"                                     # the model files' folder in it
PYTHON = "/opt/basalt/.venv/bin/python"              # in its image

_SERVER = re.compile(r"^\[server\] ")
_NUMBER = r"([\d.]+)"
# s2 done  pp=7134/0c 1.6s 4414t/s  tg=400 209.9t/s acc=65% dl=2.5  ttft=1.7s  end=length  hit=95.1%  pcie=0.0%
# The times, the rates, acc and ttft are there only when Basalt knows them
_DONE = re.compile(rf"s[\d?]+ done\s+pp=(\d+)/(\d+)c(?: {_NUMBER}s)?(?: {_NUMBER}t/s)?\s+tg=(\d+)(?: {_NUMBER}t/s)?"
                   rf"(?: acc={_NUMBER}%)?")
_FIRST = re.compile(rf"ttft={_NUMBER}s")
_END = re.compile(r"end=(\S+)")
_LIVE = re.compile(rf"live \|(.*)\| total {_NUMBER}t/s")
_LOADING = re.compile(rf"loading model weights\s+\[.*?\]\s+{_NUMBER}/{_NUMBER} GiB")
# Warnings that need nothing done: what this stack settles (who reaches the server, WSL's disk, which says it is
# rotational), the CPU's kind, and a reply a client's own limit cut
_SETTLED = ("no api key", "AVX-512", "rotational disk", "max tokens reached while thinking")


def pack_path(pack: BasaltModel) -> str:
    """A model file's place in its container."""
    return f"{MOUNT}/{pack_folder(pack)}/{pack.file}"


def pack_folder(pack: BasaltModel) -> str:
    """Its folder in the models volume, named by its sha256, so a newer version, or another repo's file of the same
    name, never takes the place of one that's in use."""
    return f"{PACKS}/{pack.sha256[:12]}"


def args(settings: Settings, model: GatewayModel, pack: BasaltModel, api_key: str | None) -> list[str]:
    """Its command in the container: `basalt serve` with the flags the model's entry gives, then the entry's own."""
    words = ["serve", pack_path(pack), "--alias", pack.served_name, "--host", "0.0.0.0",
             "--port", str(_project.MODEL_PORT),
             # The name other containers reach it by: it refuses requests for any other name but localhost, so a web
             # page can't reach it by pointing a name of its own here
             "--allowed-host", _project.MODEL_SERVICE,
             # /health says 503 until the model is loaded, and each request gets a line in the log (the activity view)
             "--health-loading", "503", "--request-lines",
             # A request can't name a file or an address for it to read an image from
             "--image-remote-only",
             "--max-context", str(model.context), "--max-running", str(pack.max_running)]
    if pack.kv:
        words += ["--kv", pack.kv]
    if pack.vision:
        words += ["--vision", "dynamic"]
    return words + list(pack.args) + (["--api-key", api_key] if api_key else [])


def clean(line: str) -> str:
    return _SERVER.sub("", line).strip()[:150]


class BasaltMilestones:
    """Basalt's startup log, which is short: most lines are worth showing."""

    def __init__(self) -> None:
        self.phase = "starting container"
        self.last = ""

    def feed(self, line: str) -> list[str]:
        text = clean(line)
        self.last = text
        if found := _LOADING.search(text):
            self.phase = f"loading weights {found[1]}/{found[2]} GiB"
            return []
        if "crash" in text or re.match(r"(error|warning)\b", text):
            return [] if any(s in text for s in _SETTLED) else [f"!! {text}"]
        if text.startswith("planning"):
            self.phase = "planning what goes on the card"
            return []
        label, _, rest = text.partition(" ")
        if label in ("placed", "loaded", "kv", "slots", "weights"):
            self.phase = "warming up" if label == "weights" else self.phase
            return [f"{label}: {rest.strip()}"]
        return []


def activity(line: str) -> str | None:
    """A line of its log as the activity view shows it, or None."""
    text = clean(line)
    if found := _DONE.search(text):
        prompt, cached, _, prefill, output, decode, accepted = found.groups()
        first, ended = _FIRST.search(text), _END.search(text)
        end = ended[1] if ended else "stop"
        said = f"done: prompt {int(prompt):,} tok"
        said += f" ({int(cached):,} from prefix cache)" if int(cached) else ""
        said += f", prefill {float(prefill):,.0f} tok/s" if prefill else ""
        said += f", first token {first[1]}s" if first else ""
        said += f" | output {int(output):,} tok"
        said += f", decode {float(decode):.0f} tok/s" if decode else ""
        said += f" | drafts accepted {float(accepted):.0f}%" if accepted else ""
        return said + (f" | ended: {end}" if end not in ("stop", "length", "tool", "tool_calls") else "")
    if found := _LIVE.search(text):
        running = found[1].count("tg=")
        return f"  generating at {float(found[2]):.0f} tok/s | running {running}" if float(found[2]) else None
    if text.startswith(("error", "warning")) or "crash" in text:
        return None if any(s in text for s in _SETTLED) else f"!! {text}"
    return None


class BasaltWatch(Watch):
    """The activity view, from the lines Basalt logs for each request."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def begin(self, now: float) -> list[str] | None:
        return [] if self._client.healthy() else None

    def poll(self, log: list[str], now: float) -> list[str]:
        self.answering = self._client.healthy()
        return [said for line in log if (said := activity(line))]


class BasaltEngine(Engine):
    name = "basalt"
    title = "Basalt"
    start_time = "~1 min"
    pin = "[basalt]"
    download_gb = 2
    disk_gb = 6

    def __init__(self, settings: Settings, model: GatewayModel) -> None:
        super().__init__(settings, model)
        if model.basalt is None:
            raise SettingsError([f"{model.name} isn't a Basalt model"])
        self._pack = model.basalt

    @property
    def pinned_image(self) -> str:
        return _basalt_image.image_name(self.settings)

    def service(self, api_key: str | None) -> dict[str, Any]:
        return {"image": self.image,
                "volumes": [f"{_project.MODEL_VOLUME}:/models:ro", f"{_project.BASALT_VOLUME}:/data"],
                "command": args(self.settings, self.model, self._pack, api_key)}

    def launched(self, api_key: str | None) -> str:
        p = self._pack
        return (f"launched (context {self.model.context}, up to {p.max_running} requests at once, KV "
                f"{p.kv or 'default'}, vision {'on' if p.vision else 'off'}, name: {p.served_name}, "
                f"api key: {'on' if api_key else 'off'})")

    def milestones(self) -> Milestones:
        return BasaltMilestones()

    def watch(self, http: Http, api_key: str | None) -> Watch:
        return BasaltWatch(self.client(http, api_key))

    def clean(self, line: str) -> str:
        return clean(line)

    # Setup

    @property
    def folder(self) -> str:
        return pack_folder(self._pack)

    @property
    def _url(self) -> str:
        return f"{_hub.URL}/{self._pack.repo}/resolve/{self._pack.revision}/{self._pack.file}"

    def downloaded(self, place: Place, viewer: str) -> bool:
        return self._in_volume(place.docker, viewer)

    def model_size(self, place: Place) -> int:
        """Also reads the start of the file, a few MB, to see whether this Basalt can run it."""
        p = self._pack
        found = _hub.files(place.http, p.repo, p.revision).get(p.file)
        if found is None:
            raise ModelhearthError(f"{p.repo} has no {p.file} at {p.revision[:12]}: check file and revision in the "
                                   "model list")
        if found.sha256 and found.sha256 != p.sha256:
            raise ModelhearthError(f"{p.file}'s sha256 is {found.sha256} at {p.revision[:12]}, and the model list says "
                                   f"{p.sha256}")
        done = place.runner.run([sys.executable, "-I", "-", "--check", self._url, str(PACK_VERSION),
                                 ",".join(ARCHITECTURES)], input=_project.payload("basalt_pack.py"), check=False,
                                timeout=600)
        if not done.ok:
            raise ModelhearthError(f"{p.file}: {(done.stdout or done.stderr).strip()[-300:]}")
        return found.size

    def _in_volume(self, docker: Docker, viewer: str = "") -> bool:
        """Whether the pack is in the volume, whole: the sha256 that its download checked is written beside it."""
        volume = _project.volume(_project.MODEL_VOLUME)
        if docker.inspect("volume", volume) is None:
            return False
        path = pack_path(self._pack)
        done = docker.run(["run", "--rm", "-v", f"{volume}:/models:ro", "--entrypoint", "sh", viewer or self.image,
                           "-c", f"test -s '{path}' && cat '{path}.sha256'"], check=False, timeout=600)
        return done.ok and done.stdout.strip() == self._pack.sha256

    def check_files(self, docker: Docker) -> None:
        if docker.inspect("image", self.image) is None:
            raise ModelhearthError(f"no image {self.image} yet: modelhearth model download {self.model.name} "
                                   "makes it")
        if not self._in_volume(docker):
            raise ModelhearthError(f"the model {self._pack.file} isn't in the volume "
                                   f"{_project.volume(_project.MODEL_VOLUME)}: modelhearth model download "
                                   f"{self.model.name}")

    def check_card(self, docker: Docker, r: Report) -> bool:
        found = docker.gpu_query("compute_cap,driver_version")
        if not found:
            r.bad("no NVIDIA GPU (nvidia-smi doesn't answer): Basalt needs a Blackwell card, like an RTX 50 series one")
            return False
        if len(found) > 1:
            if _float(found[0]) < COMPUTE_CAPABILITY:
                r.bad(f"this card's compute capability is {found[0]}: Basalt needs a Blackwell card "
                      f"({COMPUTE_CAPABILITY}), like an RTX 50 series one. Use a model on vLLM instead "
                      "(modelhearth model list)")
                return False
            if _float(found[1].partition(".")[0]) < DRIVER:
                r.bad(f"the NVIDIA driver is {found[1]}: Basalt needs {DRIVER} or newer")
                return False
            r.good(f"compute capability {found[0]}, driver {found[1]}")
        return True

    def setup_image(self, place: Place, r: Report) -> bool:
        docker = place.docker
        if self.model.image:
            if docker.inspect("image", self.image) is None and docker.interactive(["pull", self.image]) != 0:
                r.bad(f"couldn't pull {self.image}")
                return False
        elif not _basalt_image.ensure_image(self.settings, docker, r):
            return False
        return gpu_in_container(docker, self.image, r)

    def setup_files(self, place: Place, r: Report, *, skip_model: bool) -> None:
        p, docker = self._pack, place.docker
        r.section(f"Model {p.repo} @ {p.revision[:12]}, {p.file} (downloads it the first time)")
        if skip_model:
            r.good("skipped (--skip-model)")
            return
        if self._in_volume(docker):
            r.good(f"in the volume {_project.volume(_project.MODEL_VOLUME)}")
            return
        volume = docker.create_volume(_project.PROJECT, _project.MODEL_VOLUME)
        code = docker.interactive(["run", "--rm", "-i", "-v", f"{volume}:/models", "--entrypoint", PYTHON, self.image,
                                   "-", self._url, pack_path(p), p.sha256, str(PACK_VERSION),
                                   ",".join(ARCHITECTURES)], input=_project.payload("basalt_pack.py"))
        if code != 0:
            r.bad(f"{p.file} isn't in the volume (what stopped it is above). Run the command again to go on where "
                  "it stopped")
            return
        r.good(f"in the volume {volume}")

    # Benchmarks

    def bench_settings(self) -> str:
        p = self._pack
        return f"max_running={p.max_running} kv={p.kv or 'default'} vision={'on' if p.vision else 'off'}"

    def bench_status(self, http: Http, api_key: str | None) -> tuple[dict[str, Any], list[str]]:
        client = self.client(http, api_key)
        try:
            answer = http.request("GET", f"{client.base}/v1/status", headers=client.headers, timeout=10)
            data = answer.json() if answer.ok else {}
        except (NotRunning, ValueError):
            data = {}
        return (data, []) if isinstance(data, dict) else ({}, [])


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0

