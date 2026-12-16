"""vLLM as an engine: its command line, startup milestones, live activity view and expert cache, and what setup puts
in its volumes.

Everything here reads text (log lines, /metrics), calls vLLM's HTTP API through the Http it is given, or runs Docker
through setup's Place.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import _hub, _project
from ._docker import Docker
from ._engine import Client, Engine, Milestones, Place, Watch, gpu_in_container
from ._errors import CommandFailed, ModelhearthError, NotRunning, SettingsError
from ._http import Http
from ._models import ExpertCache, GatewayModel, VllmModel
from ._paths import write_private
from ._report import Report
from ._settings import Settings

_PREFIX = re.compile(r"^\([^)]*\) |^(INFO|WARNING|ERROR|DEBUG) [\d-]+ [\d:]+ \[[^\]]*\] ")
_ACCESS = re.compile(r'"(GET|POST) (\S+) HTTP/[\d.]+" (\d{3})')


def clean(line: str) -> str:
    """A vLLM log line without its process and logger prefixes, cut to 150 characters."""
    return _PREFIX.sub("", _PREFIX.sub("", line))[:150]


# The class vllm-expert-cache adds to vLLM's workers, from the extension's volume (mounted at /ext)
EXTENSION_CLASS = "pape_vllm_ext.extension.PapeExtension"


def served(settings: Settings) -> tuple[GatewayModel, VllmModel]:
    """The local model and how vLLM serves it (its entry in the model list). SettingsError for a cloud-only stack,
    which leaves vLLM out before it gets here."""
    local = settings.local_model
    if local is None or local.vllm is None:
        raise SettingsError([f"{settings.litellm.models_file or 'the model list'} has no model vLLM serves "
                             "(engine = \"vllm\")"])
    return local, local.vllm


def cache(settings: Settings) -> ExpertCache | None:
    """The expert cache's tuning when the vllm-expert-cache extension runs with the local model ([model.expert_cache]
    in the model list); None without it or for a cloud-only stack."""
    local = settings.local_model
    return local.vllm.expert_cache if local and local.vllm else None


def expert_cache(settings: Settings) -> bool:
    """Whether the vllm-expert-cache extension runs with the local model."""
    return cache(settings) is not None


def args(settings: Settings, api_key: str | None) -> list[str]:
    """vLLM's command line in the container: the flags the local model's entry in the model list gives, then its
    own args, then the extension's and the key."""
    model, vm = served(settings)
    out = [f"/models/{vm.folder}", "--served-model-name", *vm.served_names, "--max-model-len", str(model.context)]
    if vm.kv_cache_bytes:
        out.append(f"--kv-cache-memory={vm.kv_cache_bytes}")
    if vm.max_batched_tokens:
        out += ["--max-num-batched-tokens", str(vm.max_batched_tokens)]
    out.append("--enable-prompt-tokens-details")
    if not vm.vision:
        out.append("--language-model-only")
    out += vm.args
    if vm.expert_cache:
        out += ["--worker-extension-cls", EXTENSION_CLASS]
    if api_key:
        out += ["--api-key", api_key]
    return out


def host_rows(ec: ExpertCache) -> int:
    """host_rows, with auto worked out: 256 - active + 6."""
    return 256 - ec.active + 6 if ec.host_rows == "auto" else ec.host_rows


def environment(settings: Settings) -> dict[str, str]:
    ec = cache(settings)
    if ec is None:
        return {"VLLM_WSL2_ENABLE_PIN_MEMORY": "1"}
    return {"VLLM_WSL2_ENABLE_PIN_MEMORY": "1", "VLLM_SERVER_DEV_MODE": "1", "PYTHONPATH": "/ext",
            "PAPE_EXPERT_CACHE_SLOTS": str(ec.slots), "PAPE_EXPERT_CACHE_ACTIVE": str(ec.active),
            "PAPE_EXPERT_CACHE_POLICY": "classlru", "PAPE_EXPERT_CACHE_BUDGET": "2",
            "PAPE_EXPERT_CACHE_HOST_ROWS": str(host_rows(ec))}


def ext_head_script(root: str) -> str:
    """sh that prints the commit the git clone at root has checked out, without git (the vLLM image has none):
    HEAD is a commit, or a branch ref to look up loose or in packed-refs. No double quotes, which wsl.exe
    would strip."""
    git = f"{root}/.git"
    return (f"h=$(cat {git}/HEAD 2>/dev/null); case $h in ref:*) r=${{h#ref: }}; "
            f"cat {git}/$r 2>/dev/null || awk -v r=$r '$2==r {{print $1}}' {git}/packed-refs 2>/dev/null;; "
            "*) echo $h;; esac")


def launched(settings: Settings, api_key: str | None) -> str:
    model, vm = served(settings)
    ec = vm.expert_cache
    cache_text = f"bank {ec.active} slots, host rows {host_rows(ec)}" if ec else "no expert cache"
    return (f"launched (context {model.context}, {cache_text}, prefill chunks {vm.max_batched_tokens or 'default'}, "
            f"vision {'on' if vm.vision else 'off'}, "
            f"names: {' '.join(vm.served_names)}, api key: {'on' if api_key else 'off'})")


class VllmMilestones:
    """Turns vLLM's startup log into milestone lines and a current phase (start-vllm.sh's watcher)."""

    def __init__(self) -> None:
        self.phase = "starting container"
        self.last = ""
        self._said = ""

    def feed(self, line: str) -> list[str]:
        """One log line (progress bars' \\r pieces already split); returns the lines worth showing."""
        line = line.rstrip("\r\n")
        if not line:
            return []
        c = clean(line)
        self.last = c
        said: list[str] = []

        def say(text: str) -> None:
            if text != self._said:
                self._said = text
                said.append(text)

        if "Traceback" in line or " ERROR " in line or "OutOfMemory" in line or "out of memory" in line:
            say(f"!! {c}")
        elif "expert cache layout enabled" in line:
            say("extension loaded")
            self.phase = "initializing engine"
        elif "Initializing a V1 LLM engine" in line:
            self.phase = "initializing engine"
        elif "Starting to load model" in line:
            say("loading model (experts go to pinned host RAM)")
            self.phase = "loading model"
        elif "checkpoint shards" in line:
            n = re.findall(r"\d+/\d+", line)
            if n:
                self.phase = f"loading weights {n[-1]}"
        elif "Loading weights took" in line or "Model loading took" in line:
            say(c)
            self.phase = "building expert cache"
        elif "pape" in line:
            say(c)
        elif "torch.compile" in line or "Compiling a graph" in line or "Dynamo bytecode" in line:
            self.phase = "compiling (cached after the first boot)"
            if "torch.compile takes" in line:
                say(c)
        elif "apturing CUDA graph" in line:
            p = re.findall(r"\d+%", line)
            self.phase = "capturing CUDA graphs" + (f" {p[-1]}" if p else "")
        elif "KV cache size" in line:
            say(c)
            self.phase = "warming up"   # the drafter's weights load before this and would stay the phase
        elif "kernel warmup" in line:
            self.phase = "warming up"
        elif "Graph capturing finished" in line or "init engine" in line:
            say(c)
        elif "Starting vLLM API server" in line or "Route:" in line:
            self.phase = "starting API server"
        elif "Application startup complete" in line:
            say("API server up")
        return said


def log_problems(lines: list[str]) -> list[str]:
    """Failed requests and errors in new log lines (the activity view's second source)."""
    out = []
    for line in lines:
        a = _ACCESS.search(line)
        if a:
            method, path, code = a.groups()
            if int(code) >= 400 and path != "/metrics":
                out.append(f"!! {method} {path} -> HTTP {code}"
                           + ("  (unknown model name or wrong URL path?)" if code == "404" else ""))
            continue
        if " ERROR " in line or "Traceback" in line or "out of memory" in line.lower():
            out.append("!! " + clean(line))
    return out


def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text: each metric name summed across its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)", line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
            except ValueError:
                pass
    return out


def _rate(tokens: float, seconds: float) -> str:
    return f"{tokens / seconds:,.0f} tok/s" if seconds > 0 and tokens > 0 else "-"


@dataclass
class Activity:
    """monitor.py's view: request starts, per-request prefill and decode speed when they finish, live
    throughput while busy, and the expert cache's hit rate once a minute after activity."""

    prev: dict[str, float]
    t_prev: float
    last_live: float = 0.0
    last_hit: float = field(default=0.0)
    busy_since_hit: bool = False
    idle_reported: bool = True

    def update(self, cur: dict[str, float], now: float,
               cache: Callable[[], tuple[str | None, int | None]]) -> list[str]:
        prev = self.prev

        def g(m: dict[str, float], name: str) -> float:
            return m.get("vllm:" + name, 0.0)

        def d(name: str) -> float:
            return g(cur, name) - g(prev, name)

        out: list[str] = []
        running, waiting = g(cur, "num_requests_running"), g(cur, "num_requests_waiting")
        if running > g(prev, "num_requests_running"):
            out.append(f"request started  (running {running:.0f}, waiting {waiting:.0f})")
            self.idle_reported = False
            self.last_live = now - 2
        done = d("request_success_total")
        if done > 0:
            ptok = d("request_prompt_tokens_sum")
            computed = d("request_prefill_kv_computed_tokens_sum") or (ptok - d("prompt_tokens_cached_total"))
            cached = max(ptok - computed, 0)
            gtok = d("request_generation_tokens_sum")
            ttft_n = d("time_to_first_token_seconds_count")
            ttft = d("time_to_first_token_seconds_sum") / ttft_n if ttft_n else 0
            drafts, acc = d("spec_decode_num_draft_tokens_total"), d("spec_decode_num_accepted_tokens_total")
            mtp = f" | MTP accept {acc / drafts * 100:.0f}%" if drafts > 0 else ""
            cached_s = f" ({cached:,.0f} from prefix cache)" if cached >= 1 else ""
            out.append(f"done ({done:.0f} req): prompt {ptok:,.0f} tok{cached_s}, prefill "
                       f"{_rate(computed, d('request_prefill_time_seconds_sum'))}, first token {ttft:.1f}s | output "
                       f"{gtok:,.0f} tok, decode {_rate(gtok, d('request_decode_time_seconds_sum'))}{mtp}")
        if running > 0 or waiting > 0:
            self.busy_since_hit = True
            if now - self.last_live >= 6:
                span = now - self.t_prev
                ptok_live = d("prompt_tokens_total") - d("prompt_tokens_cached_total")
                gtok_live = d("generation_tokens_total")
                if ptok_live > 0 and gtok_live > 0:
                    what = f"prefill {_rate(ptok_live, span)} + decode {_rate(gtok_live, span)}"
                elif ptok_live > 0:
                    what = f"prefilling at {_rate(ptok_live, span)}"
                elif gtok_live > 0:
                    what = f"generating at {_rate(gtok_live, span)}"
                else:
                    what = "working"
                out.append(f"  {what} | running {running:.0f}, waiting {waiting:.0f} | "
                           f"KV cache {g(cur, 'kv_cache_usage_perc') * 100:.0f}%")
                self.last_live = now
        elif not self.idle_reported and done > 0:
            out.append("idle")
            self.idle_reported = True
        if self.busy_since_hit and now - self.last_hit >= 60:
            hit, slots = cache()
            if slots == 0:
                out.append("!! expert bank is EMPTY (bank_slots=0): it didn't fit in VRAM, so every expert comes over "
                           "PCIe. Lower the expert cache's active by 8 in the model list (or max_batched_tokens) "
                           "and restart vLLM.")
            elif hit:
                out.append(f"expert cache hit rate {hit}" + (f", bank {slots} slots" if slots else ""))
            self.last_hit, self.busy_since_hit = now, False
        self.prev, self.t_prev = cur, now
        return out


class VllmClient(Client):
    """vLLM's HTTP API: the shared part, its metrics and the expert cache's calls."""

    def metrics(self) -> dict[str, float] | None:
        try:
            r = self.http.request("GET", f"{self.base}/metrics", headers=self.headers, timeout=5)
        except NotRunning:
            return None
        return parse_metrics(r.text) if r.ok else None

    def rpc(self, method: str) -> Any:
        """A call to the expert-cache extension (needs VLLM_SERVER_DEV_MODE=1, which the container sets)."""
        r = self.http.request("POST", f"{self.base}/collective_rpc", json={"method": method}, headers=self.headers,
                              timeout=10)
        data = r.json() if r.ok else None
        while isinstance(data, dict) and "results" in data:
            data = data["results"]
        if isinstance(data, list) and data:
            data = data[0]
        return data

    def cache_status(self) -> tuple[str | None, int | None]:
        """(the hit rate as text, the bank's slots), or Nones when the extension doesn't say."""
        try:
            d = self.rpc("expert_offload_status")
        except (NotRunning, ValueError):
            return None, None
        if not isinstance(d, dict):
            return None, None
        hit = d.get("engine", {}).get("hit_rate")
        slots = d.get("bank_slots")
        return (f"{hit * 100:.0f}%" if isinstance(hit, (int, float)) else None,
                slots if isinstance(slots, int) else None)


class VllmWatch(Watch):
    """The activity view from vLLM's /metrics, and its log for failed requests."""

    def __init__(self, client: VllmClient, expert_cache: bool) -> None:
        self._client = client
        self._status: Callable[[], tuple[str | None, int | None]] = (
            client.cache_status if expert_cache else lambda: (None, None))
        self._view: Activity | None = None

    def begin(self, now: float) -> list[str] | None:
        first = self._client.metrics()
        if first is None:
            return None
        self._view = Activity(first, now, last_hit=now)
        return [] if "vllm:generation_tokens_total" in first else [
            "note: this vLLM build doesn't expose the expected metrics; only errors will be shown."]

    def poll(self, log: list[str], now: float) -> list[str]:
        out = log_problems(log)
        cur = self._client.metrics()
        self.answering = cur is not None
        if cur is not None and self._view is not None:
            out += self._view.update(cur, now, self._status)
        return out


def cache_report(data: Any) -> tuple[dict[str, Any], list[str]]:
    """The expert cache's status for the benchmark report: (the counters, lines)."""
    if not isinstance(data, dict):
        return {}, ["  (status unavailable: needs VLLM_SERVER_DEV_MODE=1)"]
    engine = data.get("engine", {}) if isinstance(data.get("engine"), Mapping) else {}
    lines = ["  " + "  ".join(f"{k}={data[k]}" for k in ("profile", "bank_slots") if k in data)]
    lines += [f"  engine.{k}={engine[k]}" for k in ("hit_rate", "host_ms_per_step", "promotions") if k in engine]
    lines.append("  raw: " + json.dumps(data)[:600])
    return dict(data), lines


def volume_state(docker: Docker, settings: Settings, image: str) -> tuple[str, bool]:
    """The commit the extension's volume has checked out ("" for none, or without the expert cache), and whether
    the model is in its volume."""
    ext = expert_cache(settings)
    model_volume, ext_volume = _project.volume(_project.MODEL_VOLUME), _project.volume(_project.EXT_VOLUME)
    if docker.inspect("volume", model_volume) is None or (ext and docker.inspect("volume", ext_volume) is None):
        return "", False
    head = f"{ext_head_script('/ext')}; " if ext else ""
    script = f"{head}echo; test -s '/models/{served(settings)[1].folder}/config.json' && echo model-ok; true"
    mounts = ["-v", f"{model_volume}:/models:ro"] + (["-v", f"{ext_volume}:/ext:ro"] if ext else [])
    done = docker.run(["run", "--rm", *mounts, "--entrypoint", "sh", image, "-c", script],
                      timeout=1800)
    head, _, rest = done.stdout.partition("\n")
    return head.strip(), "model-ok" in rest


class VllmEngine(Engine):
    name = "vllm"
    title = "vLLM"
    start_time = "~3 min; 10+ on the very first boot"
    pin = "vllm.image"
    download_gb = 20
    disk_gb = 35

    def __init__(self, settings: Settings, model: GatewayModel) -> None:
        super().__init__(settings, model)
        self._vm = served(settings)[1]

    @property
    def pinned_image(self) -> str:
        return self.settings.vllm.image.pinned

    def service(self, api_key: str | None) -> dict[str, Any]:
        return {"image": self.image,
                "environment": environment(self.settings),
                "volumes": ([f"{_project.EXT_VOLUME}:/ext:ro"] if self._vm.expert_cache else [])
                + [f"{_project.MODEL_VOLUME}:/models:ro", f"{_project.CACHE_VOLUME}:/root/.cache"],
                "command": args(self.settings, api_key)}

    def launched(self, api_key: str | None) -> str:
        return launched(self.settings, api_key)

    def client(self, http: Http, api_key: str | None) -> VllmClient:
        return VllmClient(http, self.settings.model.port, api_key, self.title)

    def milestones(self) -> Milestones:
        return VllmMilestones()

    def watch(self, http: Http, api_key: str | None) -> Watch:
        return VllmWatch(self.client(http, api_key), self._vm.expert_cache is not None)

    def clean(self, line: str) -> str:
        return clean(line)

    # Setup

    @property
    def folder(self) -> str:
        return self._vm.folder

    def check_card(self, docker: Docker, r: Report) -> bool:
        found = docker.gpu_query("name,driver_version")
        if not found:
            r.bad("no NVIDIA GPU (nvidia-smi doesn't answer), which vLLM needs")
            return False
        r.good(", driver ".join(found[:2]))
        return True

    def _record(self, place: Place) -> Path:
        """Says which revision of the model was downloaded whole: its files alone don't."""
        return place.data_dir / "vllm" / "revisions" / self._vm.folder

    def downloaded(self, place: Place, viewer: str) -> bool:
        record = self._record(place)
        if not record.is_file() or record.read_text(encoding="utf-8").strip() != self._vm.revision:
            return False
        done = place.docker.run(["run", "--rm", "-v", f"{_project.volume(_project.MODEL_VOLUME)}:/models:ro",
                                 "--entrypoint", "sh", viewer, "-c",
                                 f"test -s '/models/{self._vm.folder}/config.json' && echo model-ok"], check=False,
                                timeout=600)
        return "model-ok" in done.stdout

    def model_size(self, place: Place) -> int:
        return sum(f.size for f in _hub.files(place.http, self._vm.repo, self._vm.revision).values())

    def forget(self, place: Place) -> None:
        self._record(place).unlink(missing_ok=True)

    def check_files(self, docker: Docker) -> None:
        """The model and the extension must be in their volumes, the extension at vllm.extension.commit."""
        commit = self.settings.vllm.extension.commit
        model_volume, ext_volume = _project.volume(_project.MODEL_VOLUME), _project.volume(_project.EXT_VOLUME)
        fill = f"modelhearth model download {self.model.name}"
        ext = self._vm.expert_cache is not None
        missing = [name for name in (model_volume, ext_volume) if (ext or name == model_volume)
                   and docker.inspect("volume", name) is None]
        if missing:
            raise ModelhearthError(f"no volume {', '.join(missing)} yet: {fill}")
        head, model_ok = volume_state(docker, self.settings, self.image)
        if not model_ok:
            raise ModelhearthError(f"the model {self._vm.folder} isn't in the volume {model_volume}: {fill}")
        if ext and head != commit:
            raise ModelhearthError(f"the extension in the volume {ext_volume} is at {head[:12] or 'nothing'}, "
                                   f"vllm.extension.commit is {commit[:12]}: {fill}")

    def setup_image(self, place: Place, r: Report) -> bool:
        docker, image = place.docker, self.image
        r.section("The GPU in containers (pulls the vLLM image, ~20 GB the first time)")
        if docker.inspect("image", image) is None and docker.interactive(["pull", image]) != 0:
            r.bad(f"couldn't pull {image}")
            return False
        if not gpu_in_container(docker, image, r):
            return False
        if place.in_wsl:
            check = ("import vllm.envs as e; print('VLLM_WSL2_ENABLE_PIN_MEMORY' in e.environment_variables)")
            optin = docker.run(["run", "--rm", "--entrypoint", "python3", image, "-c", check], check=False,
                               timeout=600)
            if optin.stdout.strip() != "True":
                r.bad("this vLLM image lacks VLLM_WSL2_ENABLE_PIN_MEMORY, which the extension needs on WSL2")
                return False
            r.good("the image has vLLM's WSL2 pinned-memory opt-in")
        # The probe checks the pinned memory the expert cache needs; without it there's nothing to probe
        return self._vm.expert_cache is None or self._probe(place, r)

    def _probe(self, place: Place, r: Report) -> bool:
        """WSL2's go/no-go for the extension's pinned memory (payload/ec_probe.py), once per driver version."""
        if not place.in_wsl:
            return True
        docker = place.docker
        r.section("Pinned-memory probe (WSL2 go/no-go for the expert cache)")
        found = docker.gpu_query("driver_version")
        driver = found[0] if found else "unknown"
        done_file = place.data_dir / "vllm" / "probe-go"
        if done_file.is_file() and done_file.read_text(encoding="utf-8").strip() == driver:
            r.good(f"GO with driver {driver} (an earlier run)")
            return True
        names = docker.run(["ps", "--format", "{{.Names}}"], check=False, timeout=60).stdout.split()
        if any(n.startswith(f"{_project.PROJECT}-{_project.MODEL_SERVICE}") for n in names):
            r.good("skipped: the local model is running (the probe's 20 GiB would go on top of its pinned experts)")
            return True
        done = docker.on_host(["python3", "-"], input=_project.payload("ec_probe.py"), check=False, timeout=900)
        last = [line for line in done.stdout.strip().splitlines() if line.strip()][-1:] or ["no output"]
        if not done.ok:
            r.bad(f"{last[0]} (the probe's whole output: python3 - < src/modelhearth/payload/ec_probe.py in "
                  f"{docker.distro})")
            return False
        write_private(done_file, driver + "\n")
        r.good(last[0])
        return True

    def setup_files(self, place: Place, r: Report, *, skip_model: bool) -> None:
        if self._vm.expert_cache is not None:
            self._extension(place, r)
        if r.ok:
            self._model(place, r, skip_model)

    def _extension(self, place: Place, r: Report) -> None:
        ext = self.settings.vllm.extension
        r.section(f"vllm-expert-cache @ {ext.commit[:12]}")
        head, _ = volume_state(place.docker, self.settings, self.image)
        if head == ext.commit:
            r.good(f"in the volume {_project.volume(_project.EXT_VOLUME)}")
            return
        clone = self._clone(place, r)
        if clone is None:
            return
        mount, cleanup = clone
        try:
            volume = place.docker.create_volume(_project.PROJECT, _project.EXT_VOLUME)
            copy = "find /to -mindepth 1 -delete && cp -a /from/. /to/"
            place.docker.run(["run", "--rm", "-v", f"{mount}:/from:ro", "-v", f"{volume}:/to", "--entrypoint", "sh",
                              self.image, "-c", copy], timeout=600)
        finally:
            cleanup()
        r.good(f"checked out and copied into the volume {volume} (a running vLLM keeps its code until modelhearth "
               "restart model)")

    def _clone(self, place: Place, r: Report) -> tuple[str, Callable[[], None]] | None:
        """A temporary clone of the extension at vllm.extension.commit where Docker runs: its path as Docker's bind
        mounts see it, and what deletes it."""
        ext = self.settings.vllm.extension
        if place.docker.mode == "wsl":
            script = (f"set -e\nd=$(mktemp -d)\ngit clone -q {ext.repo} $d\n"
                      f"git -C $d -c advice.detachedHead=false checkout -q {ext.commit}\necho $d\n")
            done = place.docker.on_host(["sh", "-s"], input=script, check=False, timeout=900)
            where = done.stdout.strip().splitlines()[-1:] if done.ok else []
            if not where or not where[0].startswith("/"):
                r.bad(f"couldn't clone {ext.repo}: {(done.stderr or done.stdout).strip()[-300:]}")
                return None
            folder = where[0]

            def remove() -> None:
                place.docker.on_host(["rm", "-rf", folder], check=False)
            return folder, remove
        local = Path(tempfile.mkdtemp(prefix="modelhearth-ext-"))
        try:
            place.runner.run(["git", "clone", "-q", ext.repo, str(local)], timeout=900)
            place.runner.run(["git", "-C", str(local), "-c", "advice.detachedHead=false", "checkout", "-q",
                              ext.commit], timeout=300)
        except (CommandFailed, OSError) as e:
            shutil.rmtree(local, ignore_errors=True)
            r.bad(f"couldn't clone {ext.repo}: {str(e)[-300:]}")
            return None
        return place.docker.host_path(local), lambda: shutil.rmtree(local, ignore_errors=True)

    def _model(self, place: Place, r: Report, skip_model: bool) -> None:
        m = self._vm
        r.section(f"Model {m.repo} @ {m.revision[:12]} (downloads it the first time)")
        if skip_model:
            r.good("skipped (--skip-model)")
            return
        volume = place.docker.create_volume(_project.PROJECT, _project.MODEL_VOLUME)
        if self.downloaded(place, self.image):
            r.good(f"in the volume {volume}")
            return
        image = self.image
        download = (f"from huggingface_hub import snapshot_download; snapshot_download('{m.repo}', "
                    f"revision='{m.revision}', local_dir='/models/{m.folder}')")
        # With the terminal attached, so its progress bars show
        code = place.docker.interactive(["run", "--rm", "-e", "HF_HOME=/models/.hf", "-v", f"{volume}:/models",
                                         "--entrypoint", "python3", image, "-c", download])
        if code != 0:
            r.bad(f"the download stopped (exit code {code}). Run the command again to go on where it stopped")
            return
        size = place.docker.run(["run", "--rm", "-v", f"{volume}:/models:ro", "--entrypoint", "sh", image, "-c",
                                 f"find '/models/{m.folder}' -name '*.incomplete' | grep -q . && echo incomplete || "
                                 f"du -sh '/models/{m.folder}' | cut -f1"], timeout=600).stdout.strip()
        if size == "incomplete" or not size:
            r.bad("the download is incomplete: run the command again")
            return
        write_private(self._record(place), m.revision + "\n")
        r.good(f"{size} in the volume {volume}")

    # Benchmarks

    def bench_settings(self) -> str:
        ec, vm = self._vm.expert_cache, self._vm
        setup = (f"ext={self.settings.vllm.extension.commit[:12]} bank_active={ec.active} host_rows={host_rows(ec)}"
                 if ec else "expert_cache=off")
        return f"{setup} chunks={vm.max_batched_tokens or 'default'} vision={'on' if vm.vision else 'off'}"

    def bench_status(self, http: Http, api_key: str | None) -> tuple[dict[str, Any], list[str]]:
        if self._vm.expert_cache is None:
            return {}, []
        try:
            data = self.client(http, api_key).rpc("expert_offload_status")
        except (NotRunning, ValueError):
            data = None
        return cache_report(data)
