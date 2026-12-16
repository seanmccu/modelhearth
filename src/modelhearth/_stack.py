"""Stack: the one entry point to the local AI stack, for the command line (cli.py).

Internal, like the rest of the Python API: the commands are the public interface.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

from . import _bench, _compose, _config, _litellm, _pin, _project, _setup, _tailnet, _use, _userconfig
from ._docker import Compose, Docker
from ._engine import Engine, Place
from ._engines import engine_for
from ._errors import CommandFailed, ModelhearthError, NotRunning, SettingsError
from ._http import Http, UrllibHttp
from ._paths import home_dir
from ._report import OnLine, Report
from ._runner import Runner, SubprocessRunner
from ._server import ModelServer, remove_old_container
from ._settings import APP_NAME, HOME_ENV_VAR, Part, Settings
from ._types import BenchResult, PartState, PartStatus, PinResult, Share


def parts(names: Collection[Part | str]) -> set[Part]:
    """Part names checked: SettingsError for one that isn't model or litellm."""
    found = set()
    for name in names:
        try:
            found.add(Part(name))
        except ValueError:
            raise SettingsError([f"'{name}' is not a part: use {', '.join(p.value for p in Part)}"]) from None
    return found


def _repo_digest(image: str) -> str:
    """An image by digest as Docker lists it: without a tag and without Docker Hub's own name. One by tag stays."""
    name, at, digest = image.partition("@")
    if not at:
        return image
    name = name.removeprefix("docker.io/").removeprefix("library/")
    return f"{re.sub(r':[^/:]*$', '', name)}@{digest}"


class Stack:
    """The local AI stack on this computer: the local model (with an NVIDIA GPU), LiteLLM with its Postgres.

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
        self._environ: Mapping[str, str] = os.environ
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
        wait: until the local model answers, reporting its startup milestones."""
        r = Report(on_line)
        chosen = self._in_use(self._chosen(skip, r), r)
        if not chosen:
            return r
        self._docker_ready(r)
        server = self._model_server() if Part.MODEL in chosen else None
        if server is not None and self._old_container():
            server.check_files()      # before LiteLLM is pointed at a model that can't start
        if Part.MODEL not in chosen and Part.LITELLM in chosen:
            self._warn_old_container(r)
        # LiteLLM first: it doesn't need the GPU, so a model that has to wait for VRAM or can't start (its port
        # taken) doesn't keep the gateway down
        if Part.LITELLM in chosen:
            self._start_litellm(r)
        if server is not None and server.launch(r) and wait:
            server.wait(r)
        return r

    def stop(self, *, skip: Collection[Part | str] = (), on_line: OnLine | None = None) -> Report:
        """Stops the parts not skipped. Their data stays."""
        r = Report(on_line)
        chosen = self._chosen(skip, r)
        if not chosen:
            return r
        self._docker.check(self._sleep)
        compose = self._compose()
        if Part.LITELLM in chosen:
            r.section("LiteLLM")
            compose.stop(["litellm", "db"])
            r.good("stopped (the database volume stays)")
        if Part.MODEL in chosen:
            r.section(self._engine.title if self._engine else "The local model")
            remove_old_container(self._docker, compose, r)
            compose.stop([_project.MODEL_SERVICE])
            r.good("stopped (the model stays in its volume)")
        if set(Part) <= chosen and self._docker.mode == "wsl":
            self._docker.let_wsl_sleep()
            r.good("WSL may shut down once nothing else uses it")
        return r

    def restart(self, part: Part | str, *, on_line: OnLine | None = None) -> Report:
        """Recreates one part with the current settings, e.g. after a change to the model list (LiteLLM's models, or
        the local model's entry)."""
        p = parts([part]).pop()
        r = Report(on_line)
        self._docker_ready(r)
        if p is Part.MODEL:
            server = self._model_server()
            if self._no_model is not None or server is None:
                raise SettingsError([self._no_model or "there is no local model"])
            r.section("Recreating the local model")
            server.check_files()
            self._compose().stop([_project.MODEL_SERVICE])
            if server.launch(r, recreate=True):
                server.wait(r)
            return r
        r.section("Recreating LiteLLM")
        self._warn_old_container(r)
        compose = self._litellm_compose()
        compose.up(["litellm"], recreate=True)
        secrets = self._secrets.load()
        if self._after_up(compose, r) and secrets is not None:
            # local/* in a key's models is another name after a change of model
            _litellm.ensure_keys(self._settings, self._secrets,
                                 _litellm.LiteLLMAdmin(self._http, self.gateway_url, secrets.master_key), r)
        return r

    def use(self, name: str, *, on_line: OnLine | None = None) -> Report:
        """Switches to another local model in the model list: downloads it if it isn't here (the running one goes on
        meanwhile), writes [model] use to the user's config.toml, then stops the old one, starts the new one, points
        LiteLLM at it and checks it with a chat."""
        _use.check(self._settings, name, self._environ)
        if self._docker.platform == "darwin":
            raise SettingsError([self._no_model or "a Mac can't run the local model"])
        before = self._settings.local_model
        config = self._settings.config or self._data_dir / _config.CONFIG_NAME
        _userconfig.check_list(config, self._settings.litellm.models_file, "modelhearth use")
        settings = replace(self._settings, model=replace(self._settings.model, use=name))
        engine = engine_for(settings)
        assert before is not None and engine is not None
        r = Report(on_line)
        self._docker_ready(r)
        place = Place(self._docker, self._runner, self._data_dir, self._docker.mode == "wsl")
        if not engine.setup_image(place, r):
            return r
        engine.setup_files(place, r, skip_model=False)
        if not r.ok:
            r.say(f"nothing changed: {before.name} stays in use")
            return r
        r.section(f"Switching to {name}")
        _use.write(config, name)
        r.good(f'use = "{name}" under [model] in {config}')
        self._settings = settings
        try:
            self._switch(r)
        except ModelhearthError as e:
            r.bad(str(e))
        if not r.ok and before.name != name:
            r.say(f"to go back: modelhearth use {before.name}")
        return r

    def _switch(self, r: Report) -> None:
        """Starts the model now in use in place of the one that runs, and points LiteLLM at it."""
        settings, server = self._settings, self._model_server()
        assert server is not None
        compose = self._compose()
        remove_old_container(self._docker, compose, r)
        compose.stop([_project.MODEL_SERVICE])
        booting = server.launch(r, recreate=True)
        litellm = compose.container("litellm")
        gateway = self._secrets.load() if litellm is not None and litellm.state == "running" else None
        if gateway is not None:
            r.section("Pointing LiteLLM at it")
            compose.up(["litellm"], recreate=True)
            if self._after_up(compose, r):
                _litellm.ensure_keys(settings, self._secrets,
                                     _litellm.LiteLLMAdmin(self._http, self.gateway_url, gateway.master_key), r)
        if booting and server.wait(r):
            self._test_model(r)
            if gateway is not None:
                keys = {c.name: key for c in settings.litellm.clients if (key := self._secrets.key(c.name))}
                r.section("Through LiteLLM")
                _litellm.local_check(settings, self._http, self.gateway_url, keys, True, r)

    def status(self) -> list[PartStatus]:
        """One status per part."""
        return [self._model_status(), self._litellm_status()]

    def test(self, *, skip: Collection[Part | str] = (), on_line: OnLine | None = None) -> Report:
        """Each part's checks: answers, pinned images, cloud models through LiteLLM, the client keys' limits."""
        r = Report(on_line)
        chosen = self._in_use(self._chosen(skip, r), r)
        if Part.MODEL in chosen:
            self._test_model(r)
        if Part.LITELLM in chosen:
            self._test_litellm(r)
        return r

    def _test_model(self, r: Report) -> None:
        engine, server = self._engine, self._model_server()
        if engine is None or server is None:
            return
        r.section(f"{engine.model.name} on {engine.title}, {server.client.base}")
        server.test(r)
        if server.client.healthy():
            try:
                self._check_digest(self._compose(), _project.MODEL_SERVICE, engine.image, engine.image_setting, r)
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
            self._check_digest(self._litellm_compose(), "litellm", self._settings.litellm.image.pinned,
                               "litellm.image", r)
        except ModelhearthError as e:
            r.bad(str(e))
        _litellm.smoke_test(self._settings, self._http, self.gateway_url, self._secrets, secrets,
                            self._model_up(), r)

    def logs(self, part: Part | str, *, follow: bool = False, tail: int = 200,
             activity: bool = False) -> Iterator[str]:
        """A part's log lines. activity (the local model only): one line per request with its prefill and decode speed.
        follow: the log goes straight to this terminal until Ctrl+C, and nothing is returned."""
        p = parts([part]).pop()
        if activity and p is not Part.MODEL:
            raise SettingsError(["activity is for the local model's log only (logs model --activity)"])
        if activity:
            server = self._model_server()
            if server is None:
                raise SettingsError([self._no_model or "there is no local model"])
            return server.activity()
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
            names = " ".join(c.name for c in self._settings.litellm.clients) or "none"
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

    def share(self) -> list[Share]:
        """Shares LiteLLM's /v1 on the tailnet."""
        return _tailnet.share(self._runner, self._settings)

    def unshare(self) -> None:
        """Stops this stack's tailnet share. Other projects' shares stay."""
        _tailnet.unshare(self._runner, self._settings)

    def shares(self) -> list[Share]:
        """Every tailnet share on this computer, this stack's and other projects'."""
        return _tailnet.shares(self._runner, self._settings)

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
        """Benchmarks the running local model and writes a report to the home folder's benchmarks folder."""
        r = Report(on_line)
        engine, server = self._engine, self._model_server()
        if engine is None or server is None:
            raise SettingsError([self._no_model or "there is no local model"])
        client = server.client
        if not client.healthy():
            raise NotRunning(f"{engine.title} is not ready on {client.base} (modelhearth start)")
        model = engine.served_name
        lines: list[str] = []

        def say(text: str) -> None:
            lines.append(text)
            r.say(text)

        say(f"=== modelhearth benchmark {datetime.now():%Y-%m-%d %H:%M:%S}")
        say(f"model={engine.model.name} engine={engine.name} context={engine.model.context} {engine.bench_settings()} "
            f"(config) image={engine.image.rpartition('sha256:')[2]}")
        gpu = self._docker.gpu_query("name,driver_version,memory.used,memory.total")
        say(", ".join(gpu) if gpu else "GPU: nvidia-smi didn't answer")
        say("note: other clients (apps, tailnet users, agents) skew results; pause them first")
        rates: list[float] = []
        totals: dict[int, float] = {}
        prefill: float | None = None
        if kind in ("all", "decode"):
            say("")
            say("--- decode, run 1 (may be cold)")
            rates, totals = _bench.decode(client, model, say)
            say("")
            say("--- decode, run 2 (warm)")
            rates, totals = _bench.decode(client, model, say)
        if kind in ("all", "prefill"):
            say("")
            say("--- prefill")
            prefill = _bench.prefill(client, model, say)
        status, status_lines = engine.bench_status(self._http, self._model_key())
        if status_lines:
            say("")
            say(f"--- {engine.title} after")
            for line in status_lines:
                say(line)
        say("")
        say("--- VRAM after")
        vram = self._docker.gpu_query("memory.used,memory.total")
        say(" / ".join(f"{x} MiB" for x in vram) if vram else "nvidia-smi didn't answer")
        path = self._data_dir / "benchmarks" / f"{datetime.now():%Y%m%d-%H%M%S}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return BenchResult(rates, totals, prefill, status, int(vram[0]) if vram and vram[0].isdigit() else None, path)

    # Docker, and the parts' compose services

    def _chosen(self, skip: Collection[Part | str], r: Report) -> set[Part]:
        return set(Part) - parts(skip)

    @property
    def _engine(self) -> Engine | None:
        """The local model with its engine; None for a cloud-only stack."""
        return engine_for(self._settings)

    @property
    def _no_model(self) -> str | None:
        """Why this stack runs without a local model, or None when it runs one: a cloud-only model list, or a Mac
        (it needs an NVIDIA GPU, which a Mac doesn't have)."""
        if self._settings.local_model is None:
            return (f"there is no local model in the model list ({self._settings.litellm.models_file}), so this "
                    f"stack runs without one")
        if self._docker.platform == "darwin":
            return "a Mac can't run the local model (it needs an NVIDIA GPU), so this stack runs without one"
        return None

    def _in_use(self, chosen: set[Part], r: Report) -> set[Part]:
        """The parts this stack uses, without --skip for the others: a cloud-only stack, or one on a Mac, leaves the
        local model out."""
        if Part.MODEL in chosen and self._no_model is not None:
            r.say(self._no_model)
            chosen = chosen - {Part.MODEL}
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

    def _model_key(self) -> str | None:
        """The model server's API key, when you made one (<data>/model/api_key, or where it was before,
        <data>/vllm/api_key): the server then wants it, and LiteLLM sends it."""
        for folder in (_project.MODEL_SERVICE, _project.OLD_MODEL_SERVICE):
            try:
                return "".join((self._data_dir / folder / "api_key").read_text(encoding="utf-8").split()) or None
            except FileNotFoundError:
                continue
        return None

    def _model_server(self) -> ModelServer | None:
        engine = self._engine
        return ModelServer(self._settings, engine, self._docker, self._http, self._compose, self._model_key(),
                           self._sleep, self._clock) if engine else None

    def _model_up(self) -> bool:
        server = self._model_server()
        return server is not None and server.client.healthy()

    def _compose_for(self, secrets: _litellm.Secrets | None) -> Compose:
        env, password = (secrets.litellm_env, secrets.db_password) if secrets else ({}, "")
        return self._docker.compose(_project.PROJECT,
                                    _compose.render(self._settings, env, password, self._model_key()))

    def _compose(self) -> Compose:
        """The project, with LiteLLM's secrets when it is set up (the model doesn't need them)."""
        return self._compose_for(self._secrets.load())

    def _litellm_compose(self) -> Compose:
        secrets = self._secrets.load()
        if secrets is None:
            raise NotRunning("LiteLLM is not set up yet: run modelhearth start")
        return self._compose_for(secrets)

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

    def _old_container(self) -> bool:
        """Whether the model server still runs in the container of an earlier modelhearth's name for it."""
        c = self._compose().container(_project.OLD_MODEL_SERVICE)
        return c is not None and c.state == "running"

    def _warn_old_container(self, r: Report) -> None:
        if self._model_server() is not None and self._old_container():
            r.warn(f"the local model still runs in the container of its old name, {_project.OLD_MODEL_SERVICE}, where "
                   "LiteLLM won't find it: modelhearth setup, then modelhearth restart model")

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
        self._check_digest(compose, "litellm", self._settings.litellm.image.pinned, "litellm.image", r)
        return True

    def _check_digest(self, compose: Compose, service: str, pinned: str, setting: str, r: Report) -> None:
        """The running container must use exactly the pinned image: that digest, or the tag of one built here."""
        c = compose.container(service)
        container = self._docker.inspect("container", c.id) if c else None
        image = self._docker.inspect("image", str(container.get("Image", ""))) if container else None
        if image is None:
            r.bad(f"no {service} container")
        elif _repo_digest(pinned) in {_repo_digest(name) for name in (*(image.get("RepoDigests") or []),
                                                                      *(image.get("RepoTags") or []))}:
            r.good(f"running the pinned image {pinned.rpartition('@')[2]}")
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
        return PartStatus(Part.LITELLM, state, url, f"compose project {_project.PROJECT}")

    def _model_status(self) -> PartStatus:
        if self._no_model is not None and not self._answers(f"http://localhost:{self._settings.model.port}/health"):
            return PartStatus(Part.MODEL, "off", None, "no local model in the model list (cloud-only)"
                              if self._engine is None else "a Mac can't run the local model (no NVIDIA GPU)")
        server = self._model_server()
        if server is None:
            url = f"http://localhost:{self._settings.model.port}/v1"
            return PartStatus(Part.MODEL, "running", url, "not in the model list (cloud-only)")
        return server.status()
