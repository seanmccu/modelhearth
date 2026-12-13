"""vLLM: its startup milestones, the live activity view, its test and the benchmarks (they replaced
the PowerShell version's start-vllm.sh, monitor.py, bench.sh, ec_bench.py, ec_prefill.py and vllm.ps1).

Everything here reads text (log lines, /metrics) or calls vLLM's HTTP API through the Http it is given; the Stack
runs Docker and passes the results in.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ._errors import ModelhearthError, NotRunning, SettingsError
from ._http import Http
from ._models import ExpertCache, GatewayModel, VllmModel
from ._report import Report
from ._settings import Settings

# Inside the container vLLM listens on 8000; vllm.port is where this computer reaches it
CONTAINER_PORT = 8000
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
    local = settings.litellm.local_model
    if local is None or local.vllm is None:
        raise SettingsError([f"{settings.litellm.models_file or 'the model list'} has no model vLLM serves "
                             "(vllm = true)"])
    return local, local.vllm


def cache(settings: Settings) -> ExpertCache | None:
    """The expert cache's tuning when the vllm-expert-cache extension runs with the local model ([model.expert_cache]
    in the model list); None without it or for a cloud-only stack."""
    local = settings.litellm.local_model
    return local.vllm.expert_cache if local and local.vllm else None


def expert_cache(settings: Settings) -> bool:
    """Whether the vllm-expert-cache extension runs with the local model."""
    return cache(settings) is not None


def args(settings: Settings, api_key: str | None) -> list[str]:
    """vLLM's command line in the container: the flags the local model's entry in the model list gives, then its
    own (vllm_args), then the extension's and the key."""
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


class Milestones:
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


def split_log(text: str) -> list[str]:
    """docker logs output as lines, with progress bars' \\r updates as lines of their own."""
    return [piece for line in text.splitlines() for piece in line.split("\r") if piece.strip()]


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


class Client:
    """vLLM's HTTP API on this computer."""

    def __init__(self, http: Http, port: int, api_key: str | None) -> None:
        self.http = http
        self.base = f"http://localhost:{port}"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def healthy(self) -> bool:
        try:
            return self.http.request("GET", f"{self.base}/health", timeout=5).ok
        except NotRunning:
            return False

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

    def chat(self, model: str, text: str, max_tokens: int, *, timeout: float = 600) -> tuple[int, int, str, float]:
        """(prompt tokens, completion tokens, the reply, seconds)."""
        t = time.perf_counter()
        r = self.http.request("POST", f"{self.base}/v1/chat/completions", headers=self.headers, timeout=timeout,
                              json={"model": model, "max_tokens": max_tokens, "temperature": 0.7,
                                    "messages": [{"role": "user", "content": text}]})
        seconds = time.perf_counter() - t
        if not r.ok:
            raise ModelhearthError(f"vLLM answered HTTP {r.status}: {r.text[:200]}")
        body = r.json()
        msg = body["choices"][0]["message"]
        reply = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
        return body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"], reply, seconds


def test(settings: Settings, client: Client, r: Report) -> None:
    """vllm.ps1 -Test: health, the model list and one short chat."""
    if not client.healthy():
        r.bad(f"vLLM is not answering on {client.base} (modelhearth start)")
        return
    r.good("vLLM health")
    model = served(settings)[1].served_names[0]
    try:
        resp = client.http.request("GET", f"{client.base}/v1/models", headers=client.headers, timeout=10)
        ids = [m.get("id") for m in resp.json().get("data", [])] if resp.ok else []
    except (NotRunning, ValueError) as e:
        ids, resp = [], None
        r.bad(f"/v1/models: {e}")
    if model in ids:
        r.good(f"model list includes {model}")
    elif resp is not None:
        r.bad(f"model list is '{', '.join(map(str, ids))}', expected {model} (served_names in the model list)")
    try:
        _, n, _, _ = client.chat(model, "Reply with the single word ok", 16, timeout=180)
        r.good(f"chat completion ({n} tokens)")
    except (ModelhearthError, KeyError, IndexError, ValueError) as e:
        r.bad(f"chat completion: {e}")


# Benchmarks (ported from ec_bench.py and ec_prefill.py)

PROMPTS = (
    "Explain how a hash map handles collisions.",
    "Write a Python function that merges overlapping intervals, with a short explanation.",
    "Summarize the main causes of the 1929 stock market crash.",
    "Describe how PCIe lanes and generations affect GPU bandwidth.",
)
WORDS = (
    "the of and to in is that it for as with was on be by this are from or at which an not have has but were they "
    "their one all can been more when there will would about other into some time only its also these two first may "
    "then do any like such than most made over see after many where through back much before good new well very "
    "just long great old year same work part down life world day each own under last never place while state system "
    "number way water people hand high group order point small large early public case company program problem fact "
    "government during between often since against area family local power").split()


def decode(client: Client, model: str, say: Callable[[str], None]) -> list[float]:
    """Single-stream speed on four prompts, then two streams at once. Returns the single-stream rates."""
    client.chat(model, "Say hi.", 16)   # warm-up
    _, _, text, _ = client.chat(model, PROMPTS[0], 400)
    say("sample output: " + " ".join(text.split())[:200] + " ...")
    say("single stream (guide expects ~80-96 t/s on a 5070 Ti once warm):")
    rates = []
    for p in PROMPTS:
        _, n, _, s = client.chat(model, p, 400)
        rates.append(n / s)
        say(f"  {n:4d} tok in {s:5.1f}s = {n / s:5.1f} t/s")
    say("2 streams (guide: ~150 t/s total):")
    t = time.perf_counter()
    with ThreadPoolExecutor(2) as ex:
        results = list(ex.map(lambda p: client.chat(model, p, 400), PROMPTS))
    el = time.perf_counter() - t
    total = sum(x[1] for x in results)
    say(f"  {total} tok in {el:.1f}s = {total / el:.1f} t/s total")
    say(f"SUMMARY decode_single_avg={sum(rates) / len(rates):.1f} decode_single_max={max(rates):.1f} "
        f"decode_2stream={total / el:.1f}")
    return rates


def prefill(client: Client, model: str, say: Callable[[str], None], rng: random.Random | None = None) -> float:
    """Prompt-processing speed for 2k to 16k words of random text. Returns the 16k average."""
    rng = rng or random.Random()
    say("prefill (guide: ~800 t/s; an 18k-token prompt takes ~22 s)")
    rates = []
    for n in (2000, 8000, 16000, 16000):
        # a random nonce first, so vLLM's prefix cache can't reuse an earlier prompt
        text = f"[{rng.getrandbits(64):x}] " + " ".join(rng.choice(WORDS) for _ in range(n))
        p, _, _, s = client.chat(model, text + "\n\nReply with one word.", 1, timeout=900)
        rates.append(p / s)
        say(f"  {p:6d} prompt tokens in {s:6.1f}s = {p / s:5.0f} t/s")
    avg = (rates[2] + rates[3]) / 2
    say(f"SUMMARY prefill_16k_avg={avg:.0f}")
    return avg


def cache_report(data: Any) -> tuple[dict[str, Any], list[str]]:
    """The expert cache's status for the benchmark report: (the counters, lines)."""
    if not isinstance(data, dict):
        return {}, ["  (status unavailable: needs VLLM_SERVER_DEV_MODE=1)"]
    engine = data.get("engine", {}) if isinstance(data.get("engine"), Mapping) else {}
    lines = ["  " + "  ".join(f"{k}={data[k]}" for k in ("profile", "bank_slots") if k in data)]
    lines += [f"  engine.{k}={engine[k]}" for k in ("hit_rate", "host_ms_per_step", "promotions") if k in engine]
    lines.append("  raw: " + json.dumps(data)[:600])
    return dict(data), lines
