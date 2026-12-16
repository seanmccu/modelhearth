"""Runs the local model's engine in Docker: start (with the VRAM guard and its startup milestones), stop, status, test
and the live activity view. What differs between engines is in the Engine it's given."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime

from ._docker import Compose, Docker, check_image
from ._engine import Engine
from ._errors import CommandFailed, ModelhearthError, NotRunning
from ._http import Http
from ._project import MODEL_LABEL, MODEL_SERVICE, PROJECT
from ._report import Report
from ._settings import Part, Settings
from ._types import PartStatus

FREEING_MIB = 100             # memory that comes free in 3 seconds, when a program is still letting go of it
STARTUP_LIMIT = 20 * 60       # seconds the engine may take to answer


def split_log(text: str) -> list[str]:
    """docker logs output as lines, with progress bars' \\r updates as lines of their own."""
    return [piece for line in text.splitlines() for piece in line.split("\r") if piece.strip()]


class ModelServer:
    """The engine's container in the compose project. The Stack makes one per command."""

    def __init__(self, settings: Settings, engine: Engine, docker: Docker, http: Http,
                 compose: Callable[[], Compose], api_key: str | None, sleep: Callable[[float], None],
                 clock: Callable[[], float]) -> None:
        self._settings = settings
        self._engine = engine
        self._docker = docker
        self._http = http
        self._compose = compose
        self._key = api_key
        self._sleep = sleep
        self._clock = clock
        self._inspect_misses: dict[str, int] = {}
        self.client = engine.client(http, api_key)

    # Start and stop

    def launch(self, r: Report, *, recreate: bool = False) -> bool:
        """Starts the container unless it runs already. Returns whether it is booting (to wait for)."""
        title = self._engine.title
        r.section(title)
        compose = self._compose()
        c = compose.container(MODEL_SERVICE)
        if c is not None and c.state == "running" and not recreate:
            running = self._other_model(c.id)
            if running:
                r.warn(f"{running} runs, not {self._engine.runs}, the model in use: modelhearth restart "
                       "model switches")
                return False
            if self.client.healthy():
                r.good(f"already running on {self.client.base}/v1")
                return False
            r.good("already starting")
            return True
        self.check_files()      # before anything is stopped or removed
        port = self._settings.model.port
        other = self._other_on_port(port)
        if other is not None:
            cmd = " ".join(self._docker.argv(["update", "--restart=no", other]))
            stop = " ".join(self._docker.argv(["stop", other]))
            r.bad(f"the container {other}, not this stack's, holds port {port} (another model server?): not starting a "
                  f"second one. Stop it and keep it from starting with Docker: {cmd}, then {stop}")
            return False
        if self.client.healthy():
            r.bad(f"something else answers on {self.client.base} (another model server?): not starting a second one")
            return False
        if not self._wait_for_vram(r):
            return False
        compose.up([MODEL_SERVICE], recreate=recreate)
        r.good(self._engine.launched(self._key))
        return True

    def check_files(self) -> None:
        """ModelhearthError unless setup has put here everything the engine needs to start."""
        self._engine.check_files(self._docker)

    def _other_model(self, container: str) -> str:
        """What this stack's container runs when that isn't the model in use on its engine; "" when it is (or the
        container doesn't say)."""
        info = self._docker.inspect("container", container) or {}
        name = str((info.get("Config", {}).get("Labels") or {}).get(MODEL_LABEL) or "")
        return "" if name == self._engine.runs else name

    def _other_on_port(self, port: int) -> str | None:
        """A container outside this stack that publishes the port, running or restarting, e.g. another vLLM
        that Docker started again after a reboot."""
        done = self._docker.run(["ps", "--filter", f"publish={port}", "--format", "{{.Names}}"], check=False,
                                timeout=60)
        names = [n for n in done.stdout.split() if not n.startswith(f"{PROJECT}-")] if done.ok else []
        return names[0] if names else None

    def _wait_for_vram(self, r: Report) -> bool:
        """The VRAM guard: other programs may hold at most model.start_max_used_mib of the GPU's memory before the
        engine starts. One that fits itself to the free memory starts with what there is."""
        guard = self._settings.model.vram
        if self._engine.fits_itself:
            self._let_memory_come_free(guard.max_used_mib, r)
            return True
        used = None
        for i in range(guard.wait_minutes * 6):
            found = self._docker.gpu_query("memory.used")
            if not found or not found[0].isdigit():
                r.warn("can't read the GPU's memory (nvidia-smi): starting anyway")
                return True
            used = int(found[0])
            if used < guard.max_used_mib:
                r.good(f"VRAM in use before start: {used} MiB")
                return True
            if i % 3 == 0:
                r.say(f"waiting for VRAM: {used} MiB in use, need < {guard.max_used_mib} (close games, browsers, etc.) "
                      f"[{i // 6}/{guard.wait_minutes} min]")
            self._sleep(10)
        r.bad(f"giving up: {used} MiB of VRAM still in use (model.start_max_used_mib is {guard.max_used_mib})")
        return False

    def _let_memory_come_free(self, enough: int, r: Report) -> None:
        """Waits while the GPU's memory is still coming free, as after the model before this one stopped, and says when
        other programs keep more than enough MiB of it: what they hold when the engine starts stays lost to it."""
        before: int | None = None
        for _ in range(20):
            found = self._docker.gpu_query("memory.used")
            if not found or not found[0].isdigit():
                return
            used = int(found[0])
            if used < enough:
                r.good(f"VRAM in use before start: {used} MiB")
                return
            if before is not None and used > before - FREEING_MIB:
                break
            before = used
            self._sleep(3)
        r.say(f"other programs use {before} MiB of the card's memory. The model starts with the rest, and is faster "
              "with more: close some, then modelhearth restart model")

    def _new_log_lines(self, container: str, since: str) -> tuple[list[str], str]:
        """The container's log lines after `since` (an RFC 3339 time, or one like 2s), and the time to pass next."""
        done = self._docker.run(["logs", "--timestamps", "--since", since, container], check=False, timeout=120)
        lines: list[str] = []
        last = _time_key(since)
        for line in (done.stdout + done.stderr).splitlines():
            stamp, _, text = line.partition(" ")
            key = _time_key(stamp)
            if key and last and key <= last:
                continue
            if key:
                last, since = key, stamp
            lines.extend(split_log(text))
        return lines, since

    def _running(self, container: str, restarts: int | None = None) -> bool:
        """Whether it still runs. With restarts: without Docker having started it again since it had that many."""
        info = self._docker.inspect("container", container)
        if info is None:
            # One failed docker call (WSL busy while 20 GiB load) isn't a stopped container; three in a row are
            misses = self._inspect_misses.get(container, 0) + 1
            self._inspect_misses[container] = misses
            return misses < 3
        self._inspect_misses.pop(container, None)
        again = restarts is not None and int(info.get("RestartCount") or 0) > restarts
        return bool(info.get("State", {}).get("Running")) and not again

    def wait(self, r: Report) -> bool:
        """Until the engine answers: its startup milestones as they happen, and a status line every 15 s."""
        r.section(f"Waiting for {self._engine.title} ({self._engine.start_time})")
        c = self._compose().container(MODEL_SERVICE)
        if c is None:
            r.bad(f"no {MODEL_SERVICE} container")
            return False
        watch = self._engine.milestones()
        t0 = self._clock()
        # From this start on: a container compose started again (not recreated) still has its earlier runs' log
        info = self._docker.inspect("container", c.id) or {}
        started, restarts = info.get("State", {}).get("StartedAt", ""), int(info.get("RestartCount") or 0)
        fresh = not isinstance(started, str) or not started[:1].isdigit() or started.startswith("0001-")
        since = "1970-01-01T00:00:00Z" if fresh else started   # 0001-01-01: Docker's zero time, never started
        n = 0

        def stamp() -> str:
            s = int(self._clock() - t0)
            return f"[{s // 60}:{s % 60:02d}]"

        while True:
            lines, since = self._new_log_lines(c.id, since)
            for line in lines:
                for said in watch.feed(line):
                    if said.startswith("!! "):
                        r.warn(f"{stamp()} {said[3:]}")
                    else:
                        r.say(f"{stamp()} {said}")
            if self.client.healthy():
                r.good(f"{stamp()} ready on {self.client.base}/v1 (modelhearth logs {MODEL_SERVICE} --activity shows "
                       "each request)")
                return True
            if not self._running(c.id, restarts):
                r.bad(f"{stamp()} the container stopped. Its last log lines:")
                last = self._compose().logs(MODEL_SERVICE, tail=25, follow=False)
                for line in last if isinstance(last, list) else []:
                    r.say(f"  {self._engine.clean(line)}")
                self._compose().stop([MODEL_SERVICE])      # or Docker starts it again and again
                return False
            if self._clock() - t0 >= STARTUP_LIMIT:
                r.bad(f"still starting after 20 min: modelhearth logs {MODEL_SERVICE} --follow shows why")
                return False
            n += 1
            if n % 3 == 0:
                gpu = self._docker.gpu_query("memory.used,memory.total")
                vram = (f" | VRAM {int(gpu[0]) / 1024:.1f}/{int(gpu[1]) / 1024:.1f} GiB"
                        if gpu and len(gpu) > 1 and gpu[0].isdigit() and gpu[1].isdigit() else "")
                ram = self._docker.memory_used_gib()
                r.say(f"{stamp()} {watch.phase}{vram}" + (f" | RAM used {ram:.0f} GiB" if ram is not None else ""))
                if n % 12 == 0 and watch.last:
                    r.say(f"        last log: {watch.last}")
            self._sleep(5)

    # Looking at it

    def status(self) -> PartStatus:
        url = f"{self.client.base}/v1"
        up = self.client.healthy()
        try:
            c = self._compose().container(MODEL_SERVICE)
        except (CommandFailed, NotRunning) as e:
            return PartStatus(Part.MODEL, "running" if up else "stopped", url,
                              f"Docker isn't answering: {str(e)[:100]}")
        if c is None:
            if up:
                return PartStatus(Part.MODEL, "running", url, "not this stack's container")
            return PartStatus(Part.MODEL, "missing", url, "not started yet (modelhearth start)")
        if c.state != "running":
            if up:
                return PartStatus(Part.MODEL, "running", url,
                                  "not this stack's container (modelhearth start says which)")
            return PartStatus(Part.MODEL, "stopped", url, "stopped (modelhearth start)")
        other = self._other_model(c.id)
        if other:
            return PartStatus(Part.MODEL, "running" if up else "starting", url,
                              f"{other}, not {self._engine.runs}, the model in use (modelhearth restart model)")
        if not up:
            return PartStatus(Part.MODEL, "starting", url, f"loading (modelhearth logs {MODEL_SERVICE} --follow)")
        return PartStatus(Part.MODEL, "running", url, self._engine.runs)

    def test(self, r: Report) -> None:
        """Health, the model list, one short chat and the pinned image."""
        title, model = self._engine.title, self._engine.served_name
        if not self.client.healthy():
            r.bad(f"{title} is not answering on {self.client.base} (modelhearth start)")
            return
        r.good(f"{title} health")
        try:
            ids = self.client.models()
            if model in ids:
                r.good(f"model list includes {model}")
            else:
                r.bad(f"model list is '{', '.join(ids)}', expected {model} (the model list's entry)")
        except (NotRunning, ValueError) as e:
            r.bad(f"/v1/models: {e}")
        try:
            _, n, _, _ = self.client.chat(model, "Reply with the single word ok", 16, timeout=180)
            r.good(f"chat completion ({n} tokens)")
        except (ModelhearthError, KeyError, IndexError, ValueError) as e:
            r.bad(f"chat completion: {e}")
        try:
            check_image(self._compose(), MODEL_SERVICE, self._engine.image, self._engine.image_setting, r)
        except ModelhearthError as e:
            r.bad(str(e))

    def activity(self) -> Iterator[str]:
        """The live view, until the engine stops (or Ctrl+C)."""
        title = self._engine.title

        def at(text: str) -> str:
            return f"[{datetime.now():%H:%M:%S}] {text}"

        yield at(f"monitoring {title} on {self.client.base}: per-request prefill/decode speed, live throughput while "
                 f"busy. Ctrl+C stops watching ({title} keeps running).")
        c = self._compose().container(MODEL_SERVICE)
        if c is None or c.state != "running":
            yield at(f"{title} is not running (modelhearth start).")
            return
        view = self._engine.watch(self._http, self._key)
        first = view.begin(self._clock())
        while first is None:
            if not self._running(c.id):
                yield at(f"{title} is not running.")
                return
            self._sleep(2)
            first = view.begin(self._clock())
        for line in first:
            yield at(line)
        since = "2s"
        n = 0
        while True:
            self._sleep(2)
            n += 1
            lines, since = self._new_log_lines(c.id, since)
            for line in view.poll(lines, self._clock()):
                yield at(line)
            if (not view.answering or n % 15 == 0) and not self._running(c.id):
                yield at(f"{title} stopped.")
                return


def _time_key(stamp: str) -> str:
    """An RFC 3339 time from docker logs --timestamps in a form that sorts (fractions padded to nanoseconds), or ""
    for anything else."""
    if len(stamp) < 20 or stamp[4] != "-" or stamp[10] != "T" or not stamp.endswith("Z"):
        return ""
    whole, _, fraction = stamp[:-1].partition(".")
    return f"{whole}.{fraction:0<9}"
