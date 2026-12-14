"""Stack: the one entry point to the local AI stack, for the command line (cli.py).

Internal, like the rest of the Python API: the commands are the public interface.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Collection, Iterator
from datetime import datetime
from pathlib import Path
from secrets import token_urlsafe
from typing import Any, Literal

from . import _compose, _config, _litellm, _openwebui, _pin, _setup, _tailnet, _vllm
from ._docker import Compose, Docker
from ._errors import CommandFailed, ModelhearthError, NotRunning, SettingsError
from ._http import Http, UrllibHttp
from ._paths import home_dir
from ._report import OnLine, Report
from ._runner import Runner, SubprocessRunner
from ._settings import APP_NAME, HOME_ENV_VAR, ImageRef, Part, Settings
from ._types import BenchResult, PartState, PartStatus, PinResult, Share

STARTUP_LIMIT = 20 * 60                     # seconds vLLM may take to answer
OWUI_LIMIT = 5 * 60                         # seconds Open WebUI may take (it migrates its database on start)


def parts(names: Collection[Part | str]) -> set[Part]:
    """Part names checked: SettingsError for one that isn't vllm, litellm or openwebui."""
    found = set()
    for name in names:
        try:
            found.add(Part(name))
        except ValueError:
            raise SettingsError([f"'{name}' is not a part: use {', '.join(p.value for p in Part)}"]) from None
    return found


class Stack:
    """The local AI stack on this computer: vLLM (with an NVIDIA GPU), LiteLLM with its Postgres, Open WebUI.

    runner and http default to the real ones; tests pass fakes. data_dir is where secrets, keys and reports are
    kept (default: the home folder, ~/.modelhearth or the one MODELHEARTH_HOME names).
    """

    def __init__(self, settings: Settings, *, runner: Runner | None = None, http: Http | None = None,
                 data_dir: Path | None = None) -> None:
        self._settings = settings
        self._runner: Runner = runner or SubprocessRunner()
        self._http: Http = http or UrllibHttp()
        self._data_dir = data_dir or home_dir(APP_NAME, HOME_ENV_VAR)
        self._docker = Docker(self._runner, settings.docker)
        self._secrets = _litellm.SecretStore(self._data_dir)
        self._sleep: Callable[[float], None] = time.sleep
        self._clock: Callable[[], float] = time.monotonic
        self._backups = Path.home() / "openwebui-backups"   # Open WebUI's backups, as the PowerShell scripts kept them
        self._inspect_misses: dict[str, int] = {}
        # What setup looks at on this computer (tests replace them)
        self._home = Path.home()
        self._which: Callable[[str], str | None] = shutil.which
        self._ram: Callable[[], float | None] = _setup.total_ram_gib

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def gateway_url(self) -> str:
        """LiteLLM as clients on this computer reach it (add /v1 for OpenAI-style clients)."""
        return f"http://localhost:{self._settings.litellm.port}"

    # Lifecycle

    def start(self, *, skip: Collection[Part | str] = (), wait: bool = True, on_line: OnLine | None = None) -> Report:
        """Starts the parts not skipped. The first start makes LiteLLM's secrets and the client keys.
        wait: until vLLM answers, reporting its startup milestones."""
        r = Report(on_line)
        chosen = self._without_vllm(self._chosen(skip, r), r)
        if not chosen:
            return r
        self._docker_ready(r)
        # LiteLLM and Open WebUI first: they don't need the GPU, so a vLLM that has to wait for VRAM or can't
        # start (its port taken) doesn't keep the gateway down
        if Part.LITELLM in chosen:
            self._start_litellm(r)
        if Part.OPENWEBUI in chosen:
            self._start_openwebui(r)   # after LiteLLM, which makes its key
        booting = Part.VLLM in chosen and self._launch_vllm(r)
        if booting and wait:
            self._wait_vllm(r)
        return r

    def stop(self, *, skip: Collection[Part | str] = (), on_line: OnLine | None = None) -> Report:
        """Stops the parts not skipped. Their data stays."""
        r = Report(on_line)
        chosen = self._chosen(skip, r)
        if not chosen:
            return r
        self._docker.check(self._sleep)
        compose = self._compose()
        if Part.OPENWEBUI in chosen:
            r.section("Open WebUI")
            compose.stop(["openwebui"])
            r.good("stopped (its accounts and chats stay in their volume)")
        if Part.LITELLM in chosen:
            r.section("LiteLLM")
            compose.stop(["litellm", "db"])
            r.good("stopped (the database volume stays)")
        if Part.VLLM in chosen:
            r.section("vLLM")
            compose.stop(["vllm"])
            r.good("stopped (the model stays in its volume)")
        if set(Part) <= chosen and self._docker.mode == "wsl":
            self._docker.let_wsl_sleep()
            r.good("WSL may shut down once nothing else uses it")
        return r

    def restart(self, part: Part | str, *, on_line: OnLine | None = None) -> Report:
        """Recreates one part with the current settings, e.g. after a change to the model list (LiteLLM's models, or
        the local model's entry for vLLM)."""
        p = parts([part]).pop()
        r = Report(on_line)
        self._docker_ready(r)
        if p is Part.OPENWEBUI:
            self._start_openwebui(r, recreate=True)
            return r
        if p is Part.VLLM:
            if self._no_vllm is not None:
                raise SettingsError([self._no_vllm])
            r.section("Recreating vLLM")
            self._compose().stop(["vllm"])
            if self._launch_vllm(r, recreate=True):
                self._wait_vllm(r)
            return r
        r.section("Recreating LiteLLM")
        compose = self._litellm_compose()
        compose.up(["litellm"], recreate=True)
        self._after_up(compose, r)
        return r

    def status(self) -> list[PartStatus]:
        """One status per part."""
        return [self._vllm_status(), self._litellm_status(), self._openwebui_status()]

    def test(self, *, skip: Collection[Part | str] = (), on_line: OnLine | None = None) -> Report:
        """Each part's checks: answers, pinned images, cloud models through LiteLLM, the client keys' limits."""
        r = Report(on_line)
        chosen = self._without_vllm(self._chosen(skip, r), r)
        if Part.VLLM in chosen:
            self._test_vllm(r)
        if Part.LITELLM in chosen:
            self._test_litellm(r)
        if Part.OPENWEBUI in chosen:
            self._test_openwebui(r)
        return r

    def _test_vllm(self, r: Report) -> None:
        client = self._vllm_client()
        r.section(f"vLLM on {client.base}")
        _vllm.test(self._settings, client, r)
        if client.healthy():
            try:
                self._check_digest(self._compose(), "vllm", self._settings.vllm.image, "vllm.image", r)
            except ModelhearthError as e:
                r.bad(str(e))

    def _test_litellm(self, r: Report) -> None:
        r.section(f"LiteLLM on {self.gateway_url}")
        secrets = self._secrets.load()
        if secrets is None:
            r.bad("not set up yet: run modelhearth start")
            return
        if self._answers(f"{self.gateway_url}/health/liveliness"):
            r.good(f"the gateway answers on {self.gateway_url}")
        else:
            r.bad(f"the gateway isn't answering on {self.gateway_url} (modelhearth start)")
            return
        try:
            self._check_digest(self._litellm_compose(), "litellm", self._settings.litellm.image, "litellm.image", r)
        except ModelhearthError as e:
            r.bad(str(e))
        _litellm.smoke_test(self._settings, self._http, self.gateway_url, self._secrets, secrets,
                            self._settings.litellm.local_model is not None and self._vllm_client().healthy(), r)

    def logs(self, part: Part | str, *, follow: bool = False, tail: int = 200,
             activity: bool = False) -> Iterator[str]:
        """A part's log lines. activity (vLLM only): one line per request with its prefill and decode speed.
        follow: the log goes straight to this terminal until Ctrl+C, and nothing is returned."""
        p = parts([part]).pop()
        if activity and p is not Part.VLLM:
            raise SettingsError(["activity is for vllm's log only"])
        if activity:
            return self._activity()
        lines = self._compose().logs(p.value, tail=tail, follow=follow)
        return iter(lines if isinstance(lines, list) else [])

    # Clients

    def set_openrouter_key(self, key: str) -> None:
        """Stores OpenRouter's API key in LiteLLM's secrets (litellm.env), for the cloud models. LiteLLM reads it
        when it starts, so a running one needs restart("litellm"). The key is never printed or logged."""
        key = key.strip().lstrip("\ufeff").strip()
        if not _litellm.KEY_TEXT.fullmatch(key):
            raise SettingsError(["That is not an API key (one line, 8 to 512 letters, digits and . _ ~ + / = -). "
                                 "Nothing was stored."])
        self._secrets.set_env("OPENROUTER_API_KEY", key, Report())

    def client_key(self, name: str) -> str:
        """The LiteLLM key of one client (a [litellm.keys.<name>] table). NotRunning before the first start."""
        if self._settings.litellm.client(name) is None:
            names = " ".join(c.name for c in self._settings.litellm.clients)
            raise SettingsError([f"'{name}' is not a client key (litellm.keys has {names})"])
        key = self._secrets.key(name)
        if key is None:
            raise NotRunning(f"no key for {name} yet: modelhearth start (or modelhearth sync-keys) makes it")
        return key

    def ensure_keys(self, *, on_line: OnLine | None = None) -> Report:
        """Makes the missing client keys and applies each key's models. Budgets apply only when a key is made."""
        r = Report(on_line)
        r.section("Client keys")
        secrets = self._secrets.load()
        if secrets is None or not self._answers(f"{self.gateway_url}/health/readiness"):
            raise NotRunning("LiteLLM isn't running: modelhearth start makes the keys")
        _litellm.ensure_keys(self._settings, self._secrets,
                             _litellm.LiteLLMAdmin(self._http, self.gateway_url, secrets.master_key), r)
        return r

    # Tailnet

    def share(self, *, openwebui: bool = True) -> list[Share]:
        """Shares LiteLLM's /v1 (and Open WebUI over HTTPS) on the tailnet."""
        return _tailnet.share(self._runner, self._settings, openwebui=openwebui)

    def unshare(self, *, openwebui: bool = True) -> None:
        """Stops this stack's tailnet shares. Other projects' shares stay."""
        _tailnet.unshare(self._runner, self._settings, openwebui=openwebui)

    def shares(self) -> list[Share]:
        """Every tailnet share on this computer, this stack's and other projects'."""
        return _tailnet.shares(self._runner, self._settings)

    # Open WebUI's data

    def backup(self, dest_dir: Path | None = None) -> Path:
        """Open WebUI's data (accounts, chats, settings, uploads, its secret key) as a zip in dest_dir (default
        ~/openwebui-backups). Open WebUI stops for it and starts again. Returns the zip's path."""
        self._docker.check(self._sleep)
        if self._docker.inspect("volume", self._owui_volume) is None:
            raise ModelhearthError(f"no Open WebUI data yet (no volume {self._owui_volume})")
        compose = self._compose()
        was_running = self._owui_running(compose)
        if was_running:
            compose.stop(["openwebui"])   # its database is consistent only when nothing writes to it
        try:
            return self._backup_volume(dest_dir or self._backups)
        finally:
            if was_running:
                compose.up(["openwebui"])

    def restore(self, zip_path: Path) -> Path | None:
        """Replaces Open WebUI's data with a backup (made by `backup` or the PowerShell version's script). The data
        it replaces is backed up first; returns that zip, or None when there was none. Open WebUI starts again if it
        ran."""
        zip_path = zip_path.resolve()
        if "data/webui.db" not in _openwebui.entries(zip_path):
            raise ModelhearthError(f"{zip_path} is not an Open WebUI backup: there is no data/webui.db in it")
        self._docker.check(self._sleep)
        compose = self._compose()
        was_running = self._owui_running(compose)
        if was_running:
            compose.stop(["openwebui"])
        before = None
        if self._docker.inspect("volume", self._owui_volume) is not None:
            before = self._backup_volume(self._backups, "before-restore")
        volume = self._docker.create_volume(_compose.PROJECT, _compose.OWUI_VOLUME)
        self._owui_python(["-v", f"{volume}:/data", "-v", f"{self._docker.host_path(zip_path.parent)}:/backup:ro"],
                          _openwebui.restore_script(zip_path.name))
        self._owui_python(["-v", f"{volume}:{_openwebui.DATA}"], _openwebui.connection_fix_script(self._settings))
        secret = _openwebui.secret_in(zip_path)
        if secret:
            _litellm.write_private(self._owui_secret_file, secret + "\n")
        if was_running:
            self._compose().up(["openwebui"], recreate=True)
        return before

    # Setup and upgrades

    def setup(self, *, skip_model: bool = False, on_line: OnLine | None = None) -> Report:
        """Checks and installs what this computer needs (Docker, GPU support, WSL on Windows), pulls the images,
        and downloads the model and the expert-cache extension. Safe to run again."""
        r = Report(on_line)
        _setup.Setup(self._settings, self._runner, self._docker, self._data_dir, home=self._home, which=self._which,
                     ram=self._ram, sleep=self._sleep).run(r, skip_model=skip_model)
        return r

    def pin(self, *images: str, write: bool = True) -> list[PinResult]:
        """Resolves images' tags to digests (all when none is named) and checks signatures where they are
        signed. write: put them in the defaults (in a checkout of the project)."""
        if write:
            _config.pin_target(self._settings.defaults, APP_NAME)
        return _pin.pin(self._http, self._runner, self._settings.defaults, self._data_dir, images, write=write)

    def bench(self, kind: Literal["all", "decode", "prefill"] = "all", *,
              on_line: OnLine | None = None) -> BenchResult:
        """Benchmarks the running vLLM and writes a report to the home folder's benchmarks folder."""
        r = Report(on_line)
        client = self._vllm_client()
        if not client.healthy():
            raise NotRunning(f"vLLM is not ready on {client.base} (modelhearth start)")
        v = self._settings.vllm
        local, vm = _vllm.served(self._settings)
        model = vm.served_names[0]
        lines: list[str] = []

        def say(text: str) -> None:
            lines.append(text)
            r.say(text)

        say(f"=== modelhearth benchmark {datetime.now():%Y-%m-%d %H:%M:%S}")
        ec = vm.expert_cache
        setup = (f"ext={v.extension.commit[:12]} bank_active={ec.active} host_rows={_vllm.host_rows(ec)}" if ec
                 else "expert_cache=off")
        say(f"model={model} {setup} context={local.context} "
            f"chunks={vm.max_batched_tokens or 'default'} vision={'on' if vm.vision else 'off'} (config) "
            f"image={v.image.digest.removeprefix('sha256:')}")
        gpu = self._docker.gpu_query("name,driver_version,memory.used,memory.total")
        say(", ".join(gpu) if gpu else "GPU: nvidia-smi didn't answer")
        say("note: other clients (Open WebUI, tailnet users, agents) skew results; pause them first")
        rates: list[float] = []
        prefill: float | None = None
        if kind in ("all", "decode"):
            say("")
            say("--- decode, run 1 (may be cold)")
            rates = _vllm.decode(client, model, say)
            say("")
            say("--- decode, run 2 (warm)")
            rates = _vllm.decode(client, model, say)
        if kind in ("all", "prefill"):
            say("")
            say("--- prefill")
            prefill = _vllm.prefill(client, model, say)
        cache_data: Any = None
        if ec:
            say("")
            say("--- cache status")
            try:
                cache_data = client.rpc("expert_offload_status")
            except (NotRunning, ValueError):
                pass
        status, cache_lines = _vllm.cache_report(cache_data)
        for line in cache_lines if ec else ():
            say(line)
        say("")
        say("--- VRAM after")
        vram = self._docker.gpu_query("memory.used,memory.total")
        say(" / ".join(f"{x} MiB" for x in vram) if vram else "nvidia-smi didn't answer")
        path = self._data_dir / "benchmarks" / f"{datetime.now():%Y%m%d-%H%M%S}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return BenchResult(rates, prefill, status, int(vram[0]) if vram and vram[0].isdigit() else None, path)

    # Docker, and the parts' compose services

    def _chosen(self, skip: Collection[Part | str], r: Report) -> set[Part]:
        return set(Part) - parts(skip)

    @property
    def _no_vllm(self) -> str | None:
        """Why this stack runs without vLLM, or None when it runs one: a cloud-only model list, or a Mac (vLLM needs
        an NVIDIA GPU, which a Mac doesn't have)."""
        if self._settings.litellm.local_model is None:
            return (f"there is no local model in the model list ({self._settings.litellm.models_file}), so this "
                    f"stack runs without vLLM")
        if self._docker.platform == "darwin":
            return "a Mac can't run the local model (vLLM needs an NVIDIA GPU), so this stack runs without vLLM"
        return None

    def _without_vllm(self, chosen: set[Part], r: Report) -> set[Part]:
        """A cloud-only stack, or one on a Mac, leaves vLLM out without --skip vllm."""
        if Part.VLLM in chosen and self._no_vllm is not None:
            r.say(self._no_vllm)
            return chosen - {Part.VLLM}
        return chosen

    def _docker_ready(self, r: Report) -> None:
        r.section("Docker")
        self._docker.check(self._sleep)
        if self._docker.mode == "wsl":
            r.good(f"Docker Engine in WSL ({self._docker.distro})")
            if self._docker.keep_wsl_up():
                r.good("WSL stays up without a window: a hidden session holds it until modelhearth stop")
        else:
            r.good("Docker on this computer")

    @property
    def _vllm_key_file(self) -> Path:
        return self._data_dir / "vllm" / "api_key"

    def _vllm_key(self) -> str | None:
        """vLLM's API key, when you made one (<data>/vllm/api_key): vLLM then wants it, and LiteLLM sends it."""
        try:
            return "".join(self._vllm_key_file.read_text(encoding="utf-8").split()) or None
        except FileNotFoundError:
            return None

    def _vllm_client(self) -> _vllm.Client:
        return _vllm.Client(self._http, self._settings.vllm.port, self._vllm_key())

    def _compose_for(self, secrets: _litellm.Secrets | None) -> Compose:
        env, password = (secrets.litellm_env, secrets.db_password) if secrets else ({}, "")
        owui_key = self._secrets.key("openwebui") if self._settings.litellm.client("openwebui") else None
        text = _compose.render(self._settings, env, password, self._vllm_key(),
                               owui_secret=self._owui_secret() or "", owui_key=owui_key)
        return self._docker.compose(_compose.PROJECT, text)

    def _compose(self) -> Compose:
        """The project, with LiteLLM's secrets when it is set up (vLLM doesn't need them)."""
        return self._compose_for(self._secrets.load())

    def _litellm_compose(self) -> Compose:
        secrets = self._secrets.load()
        if secrets is None:
            raise NotRunning("LiteLLM is not set up yet: run modelhearth start")
        return self._compose_for(secrets)

    # vLLM

    def _launch_vllm(self, r: Report, *, recreate: bool = False) -> bool:
        """Starts vLLM's container unless it runs already. Returns whether it is booting (to wait for)."""
        r.section("vLLM")
        client = self._vllm_client()
        compose = self._compose()
        c = compose.container("vllm")
        if c is not None and c.state == "running" and not recreate:
            if client.healthy():
                r.good(f"already running on {client.base}/v1")
                return False
            r.good("already starting")
            return True
        other = self._other_on_port(self._settings.vllm.port)
        if other is not None:
            cmd = " ".join(self._docker.argv(["update", "--restart=no", other]))
            stop = " ".join(self._docker.argv(["stop", other]))
            r.bad(f"the container {other}, not this stack's, holds port {self._settings.vllm.port} (an older "
                  f"vLLM?): not starting a second one. Stop it and keep it from starting with Docker: {cmd}, "
                  f"then {stop}")
            return False
        if client.healthy():
            r.bad(f"something else answers on {client.base} (another vLLM?): not starting a "
                  "second one")
            return False
        self._check_vllm_volumes()
        if not self._wait_for_vram(r):
            return False
        compose.up(["vllm"], recreate=recreate)
        r.good(_vllm.launched(self._settings, self._vllm_key()))
        return True

    def _other_on_port(self, port: int) -> str | None:
        """A container outside this stack that publishes the port, running or restarting, e.g. a vLLM from before
        modelhearth that Docker started again after a reboot."""
        done = self._docker.run(["ps", "--filter", f"publish={port}", "--format", "{{.Names}}"], check=False,
                                timeout=60)
        names = [n for n in done.stdout.split() if not n.startswith(f"{_compose.PROJECT}-")] if done.ok else []
        return names[0] if names else None

    def _check_vllm_volumes(self) -> None:
        """The model and the extension must be in their volumes, the extension at vllm.extension.commit."""
        v = self._settings.vllm
        model_volume, ext_volume = _compose.volume(_compose.MODEL_VOLUME), _compose.volume(_compose.EXT_VOLUME)
        fill = "modelhearth setup downloads them"
        ext = _vllm.expert_cache(self._settings)
        missing = [name for name in (model_volume, ext_volume) if (ext or name == model_volume)
                   and self._docker.inspect("volume", name) is None]
        if missing:
            raise ModelhearthError(f"no volume {', '.join(missing)} yet: {fill}")
        head, model_ok = _setup.volume_state(self._docker, self._settings)
        if not model_ok:
            folder = _vllm.served(self._settings)[1].folder
            raise ModelhearthError(f"the model {folder} isn't in the volume {model_volume}: {fill}")
        if ext and head != v.extension.commit:
            raise ModelhearthError(f"the extension in the volume {ext_volume} is at {head[:12] or 'nothing'}, "
                                   f"vllm.extension.commit is {v.extension.commit[:12]}: run modelhearth setup (it "
                                   "updates the volume)")

    def _wait_for_vram(self, r: Report) -> bool:
        """The VRAM guard: other programs may hold at most vllm.start_max_used_mib of the GPU's memory before vLLM
        starts."""
        guard = self._settings.vllm.vram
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
                r.say(f"waiting for VRAM: {used} MiB in use, need < {guard.max_used_mib} (close llama-server etc.) "
                      f"[{i // 6}/{guard.wait_minutes} min]")
            self._sleep(10)
        r.bad(f"giving up: {used} MiB of VRAM still in use (vllm.start_max_used_mib is {guard.max_used_mib})")
        return False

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
            lines.extend(_vllm.split_log(text))
        return lines, since

    def _running(self, container: str) -> bool:
        info = self._docker.inspect("container", container)
        if info is None:
            # One failed docker call (WSL busy while vLLM loads 20 GiB) isn't a stopped container; three in a row are
            misses = self._inspect_misses.get(container, 0) + 1
            self._inspect_misses[container] = misses
            return misses < 3
        self._inspect_misses.pop(container, None)
        return bool(info.get("State", {}).get("Running"))

    def _wait_vllm(self, r: Report) -> bool:
        """Until vLLM answers: its startup milestones as they happen, and a status line every 15 s."""
        r.section("Waiting for vLLM (~3 min; 10+ on the very first boot)")
        client = self._vllm_client()
        c = self._compose().container("vllm")
        if c is None:
            r.bad("no vllm container")
            return False
        watch = _vllm.Milestones()
        t0 = self._clock()
        # From this start on: a container compose started again (not recreated) still has its earlier runs' log
        info = self._docker.inspect("container", c.id) or {}
        started = info.get("State", {}).get("StartedAt", "")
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
            if client.healthy():
                r.good(f"{stamp()} ready on {client.base}/v1 (modelhearth logs vllm --activity shows each request)")
                return True
            if not self._running(c.id):
                r.bad(f"{stamp()} the container stopped. Its last log lines:")
                last = self._compose().logs("vllm", tail=25, follow=False)
                for line in last if isinstance(last, list) else []:
                    r.say(f"  {_vllm.clean(line)}")
                return False
            if self._clock() - t0 >= STARTUP_LIMIT:
                r.bad("still starting after 20 min: modelhearth logs vllm --follow shows why")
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

    def _activity(self) -> Iterator[str]:
        """monitor.py's live view, until vLLM stops (or Ctrl+C)."""
        client = self._vllm_client()

        def at(text: str) -> str:
            return f"[{datetime.now():%H:%M:%S}] {text}"

        yield at(f"monitoring vLLM on {client.base}: per-request prefill/decode speed, live throughput while busy. "
                 "Ctrl+C stops watching (vLLM keeps running).")
        c = self._compose().container("vllm")
        if c is None or c.state != "running":
            yield at("vLLM is not running (modelhearth start).")
            return
        prev = client.metrics()
        while prev is None:
            if not self._running(c.id):
                yield at("vLLM is not running.")
                return
            self._sleep(2)
            prev = client.metrics()
        if "vllm:generation_tokens_total" not in prev:
            yield at("note: this vLLM build doesn't expose the expected metrics; only errors will be shown.")
        view = _vllm.Activity(prev, self._clock(), last_hit=self._clock())

        def status() -> tuple[str | None, int | None]:
            return client.cache_status() if _vllm.expert_cache(self._settings) else (None, None)
        since = "2s"
        n = 0
        while True:
            self._sleep(2)
            n += 1
            lines, since = self._new_log_lines(c.id, since)
            for problem in _vllm.log_problems(lines):
                yield at(problem)
            cur = client.metrics()
            if cur is None:
                if not self._running(c.id):
                    yield at("vLLM stopped.")
                    return
                continue
            for line in view.update(cur, self._clock(), status):
                yield at(line)
            if n % 15 == 0 and not self._running(c.id):
                yield at("vLLM stopped.")
                return

    # LiteLLM

    def _start_litellm(self, r: Report) -> None:
        r.section(f"Secrets ({self._secrets.dir})")
        secrets = self._secrets.ensure(r)
        r.section("Starting Postgres and LiteLLM")
        compose = self._compose_for(secrets)
        compose.up(["db", "litellm"])
        if not self._after_up(compose, r):
            return
        r.section("Client keys")
        _litellm.ensure_keys(self._settings, self._secrets,
                             _litellm.LiteLLMAdmin(self._http, self.gateway_url, secrets.master_key), r)
        if secrets.has_cloud_key:
            r.good("OpenRouter key present (cloud/* models)")
        else:
            r.warn(f"no OPENROUTER_API_KEY in {self._secrets.dir / 'litellm.env'}: cloud models fail until you add "
                   "it (then modelhearth restart litellm)")
        r.say(f"Endpoint: {self.gateway_url}/v1 (on this computer)   Admin UI: {self.gateway_url}/ui "
              "(log in with LITELLM_MASTER_KEY from litellm.env)")
        r.say("A client's key: modelhearth key <name>")

    def _after_up(self, compose: Compose, r: Report) -> bool:
        def running() -> bool:
            c = compose.container("litellm")
            return c is not None and c.state == "running"
        if not _litellm.wait_ready(self._http, self.gateway_url, running, self._sleep):
            r.bad(f"LiteLLM didn't become ready on {self.gateway_url}. Its last log lines:")
            lines = compose.logs("litellm", tail=30, follow=False)
            for line in lines if isinstance(lines, list) else []:
                r.say(f"  {line}")
            return False
        r.good(f"ready on {self.gateway_url}")
        self._check_digest(compose, "litellm", self._settings.litellm.image, "litellm.image", r)
        return True

    def _check_digest(self, compose: Compose, service: str, ref: ImageRef, setting: str, r: Report) -> None:
        """The running container must use exactly the pinned digest."""
        c = compose.container(service)
        container = self._docker.inspect("container", c.id) if c else None
        image = self._docker.inspect("image", str(container.get("Image", ""))) if container else None
        if image is None:
            r.bad(f"no {service} container")
        elif ref.pinned in (image.get("RepoDigests") or []):
            r.good(f"running the pinned image {ref.digest}")
        else:
            r.bad(f"the running {service} image doesn't match {setting} in the defaults "
                  f"(modelhearth restart {service})")

    def _answers(self, url: str) -> bool:
        try:
            return self._http.request("GET", url, timeout=5).ok
        except NotRunning:
            return False

    def _litellm_status(self) -> PartStatus:
        url = self.gateway_url
        if self._secrets.load() is None:
            return PartStatus(Part.LITELLM, "missing", url, "not set up (modelhearth start)")
        try:
            c = self._compose().container("litellm")
        except (CommandFailed, NotRunning) as e:
            return PartStatus(Part.LITELLM, "stopped", url, f"Docker isn't answering: {str(e)[:100]}")
        if c is None or c.state != "running":
            return PartStatus(Part.LITELLM, "stopped", url, "stopped (modelhearth start)")
        state: PartState = "running" if self._answers(f"{url}/health/liveliness") else "starting"
        return PartStatus(Part.LITELLM, state, url, f"compose project {_compose.PROJECT}")

    def _vllm_status(self) -> PartStatus:
        client = self._vllm_client()
        url = f"{client.base}/v1"
        up = client.healthy()
        if self._settings.litellm.local_model is None and not up:
            return PartStatus(Part.VLLM, "off", None, "no local model in the model list (cloud-only)")
        if self._docker.platform == "darwin" and not up:
            return PartStatus(Part.VLLM, "off", None, "a Mac can't run the local model (no NVIDIA GPU)")
        try:
            c = self._compose().container("vllm")
        except (CommandFailed, NotRunning) as e:
            return PartStatus(Part.VLLM, "running" if up else "stopped", url, f"Docker isn't answering: {str(e)[:100]}")
        if c is None:
            if up:
                return PartStatus(Part.VLLM, "running", url, "not this stack's container")
            return PartStatus(Part.VLLM, "missing", url, "not started yet (modelhearth start)")
        if c.state != "running":
            if up:
                return PartStatus(Part.VLLM, "running", url,
                                  "not this stack's container (modelhearth start says which)")
            return PartStatus(Part.VLLM, "stopped", url, "stopped (modelhearth start)")
        if not up:
            return PartStatus(Part.VLLM, "starting", url, "loading (modelhearth logs vllm --follow)")
        local = self._settings.litellm.local_model
        return PartStatus(Part.VLLM, "running", url, local.vllm.folder if local and local.vllm else "")

    def _openwebui_status(self) -> PartStatus:
        url = self._owui_url
        up = self._answers(f"{url}/health")
        try:
            c = self._compose().container("openwebui")
        except (CommandFailed, NotRunning) as e:
            return PartStatus(Part.OPENWEBUI, "running" if up else "stopped", url,
                              f"Docker isn't answering: {str(e)[:100]}")
        if c is None:
            if up:
                return PartStatus(Part.OPENWEBUI, "running", url, "not this stack's container")
            return PartStatus(Part.OPENWEBUI, "missing", url, "not started yet (modelhearth start)")
        if c.state != "running":
            return PartStatus(Part.OPENWEBUI, "stopped", url, "stopped (modelhearth start)")
        if not up:
            return PartStatus(Part.OPENWEBUI, "starting", url, "starting (modelhearth logs openwebui)")
        return PartStatus(Part.OPENWEBUI, "running", url, f"compose project {_compose.PROJECT}")

    # Open WebUI

    @property
    def _owui_url(self) -> str:
        return f"http://localhost:{self._settings.openwebui.port}"

    @property
    def _owui_volume(self) -> str:
        return _compose.volume(_compose.OWUI_VOLUME)

    @property
    def _owui_secret_file(self) -> Path:
        return self._data_dir / "openwebui" / "secret_key"

    def _owui_secret(self) -> str | None:
        """Open WebUI's WEBUI_SECRET_KEY (<data>/openwebui/secret_key): it signs logins, so it must not change."""
        try:
            return self._owui_secret_file.read_text(encoding="utf-8").strip() or None
        except FileNotFoundError:
            return None

    def _owui_running(self, compose: Compose) -> bool:
        c = compose.container("openwebui")
        return c is not None and c.state == "running"

    def _owui_python(self, mounts: list[str], script: str) -> str:
        """Runs a Python script in Open WebUI's image (sent on stdin) with these mounts; returns what it printed."""
        user: list[str] = []
        getuid, getgid = getattr(os, "getuid", None), getattr(os, "getgid", None)
        if self._docker.mode == "native" and getuid and getgid:
            user = ["--user", f"{getuid()}:{getgid()}"]   # files it writes in your folders stay yours
        done = self._docker.run(["run", "--rm", "-i", *user, *mounts, "--entrypoint", "python3",
                                 self._settings.openwebui.image.pinned, "-"], input=script, timeout=900)
        return done.stdout.strip()

    def _backup_volume(self, dest_dir: Path, label: str = "") -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        name = f"openwebui-{datetime.now():%Y%m%d-%H%M%S}{'-' + label if label else ''}.zip"
        self._owui_python(["-v", f"{self._owui_volume}:/data:ro", "-v", f"{self._docker.host_path(dest_dir)}:/backup"],
                          _openwebui.backup_script(name, self._owui_secret()))
        return dest_dir / name

    def _start_openwebui(self, r: Report, *, recreate: bool = False) -> None:
        r.section("Open WebUI")
        url = self._owui_url
        compose = self._compose()
        c = compose.container("openwebui")
        if c is not None and c.state == "running" and not recreate and self._answers(f"{url}/health"):
            r.good(f"already running on {url}")
            return
        if c is None and self._answers(f"{url}/health"):
            r.bad(f"something else answers on {url} (another Open WebUI?): not "
                  "starting a second one")
            return
        if self._owui_secret() is None:
            _litellm.write_private(self._owui_secret_file, token_urlsafe(32) + "\n")
            r.good(f"made Open WebUI's secret key ({self._owui_secret_file}; it keeps logins valid)")
        if self._settings.litellm.client("openwebui") is None or self._secrets.key("openwebui") is None:
            r.warn("no LiteLLM key for openwebui ([litellm.keys.openwebui], then modelhearth start): a new install "
                   "talks to vLLM directly")
        compose = self._compose()   # again, with the secret key
        compose.up(["openwebui"], recreate=recreate)
        t0 = self._clock()
        while not self._answers(f"{url}/health"):
            if not self._owui_running(compose):
                r.bad("Open WebUI's container stopped. Its last log lines:")
                lines = compose.logs("openwebui", tail=25, follow=False)
                for line in lines if isinstance(lines, list) else []:
                    r.say(f"  {line}")
                return
            if self._clock() - t0 >= OWUI_LIMIT:
                r.bad("Open WebUI isn't answering after 5 min: modelhearth logs openwebui --follow shows why")
                return
            self._sleep(3)
        r.good(f"ready on {url}")
        self._check_digest(compose, "openwebui", self._settings.openwebui.image, "openwebui.image", r)

    def _test_openwebui(self, r: Report) -> None:
        url = self._owui_url
        r.section(f"Open WebUI on {url}")
        if not self._answers(f"{url}/health"):
            r.bad(f"not answering on {url} (modelhearth start)")
            return
        r.good("Open WebUI health")
        compose = self._compose()
        try:
            self._check_digest(compose, "openwebui", self._settings.openwebui.image, "openwebui.image", r)
        except ModelhearthError as e:
            r.bad(str(e))
        c = compose.container("openwebui")
        if c is None:
            return
        done = self._docker.run(["exec", "-i", c.id, "python3", "-"], input=_openwebui.check_script(
            self._settings.litellm.port), check=False, timeout=60)
        try:
            found = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            r.bad(f"couldn't check Open WebUI's connections: {(done.stderr or done.stdout)[-200:]}")
            return
        target = f"http://litellm:{self._settings.litellm.port}"
        if found.get("litellm") == "200":
            r.good(f"reaches LiteLLM at {target} on the project's network")
        else:
            r.bad(f"can't reach LiteLLM at {target}: {found.get('litellm')}")
        urls = [u for u in found.get("urls", []) if isinstance(u, str)]
        stale = [u for u in urls if u.startswith(tuple(_openwebui.moves(self._settings)))]
        if stale:
            r.bad(f"its connection {stale[0]} points at localhost, which the container can't reach: Admin Panel > "
                  f"Settings > Connections, use {target}/v1")
        elif urls:
            r.good(f"connections: {', '.join(urls)}")


def _time_key(stamp: str) -> str:
    """An RFC 3339 time from docker logs --timestamps in a form that sorts (fractions padded to nanoseconds), or ""
    for anything else."""
    if len(stamp) < 20 or stamp[4] != "-" or stamp[10] != "T" or not stamp.endswith("Z"):
        return ""
    whole, _, fraction = stamp[:-1].partition(".")
    return f"{whole}.{fraction:0<9}"
