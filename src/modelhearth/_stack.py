"""Stack: the one entry point to the local AI stack, for the command line (cli.py).

Internal, like the rest of the Python API: the commands are the public interface.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

from . import _bench, _compose, _config, _disk, _litellm, _openwebui, _project, _setup, _tailnet, _userconfig
from ._card import this_card
from ._docker import Compose, Docker
from ._engine import Engine, Place
from ._engines import engine_for
from ._errors import ModelhearthError, NotRunning, SettingsError
from ._gateway import Gateway
from ._http import Http, UrllibHttp, answers
from ._keys import DEFAULT_BUDGET, Keys
from ._local import Ask, LocalModels, nobody
from ._models import ANY_LOCAL
from ._paths import home_dir
from ._project import APPS_PAGE
from ._report import OnLine, Report
from ._runner import Runner, SubprocessRunner
from ._server import ModelServer
from ._settings import APP_NAME, HOME_ENV_VAR, Part, Settings
from ._types import BenchResult, KeyStatus, ModelStatus, NewKey, PartStatus, Share


def parts(names: Collection[Part | str]) -> set[Part]:
    """Part names checked: SettingsError for one that isn't model or litellm."""
    found = set()
    for name in names:
        try:
            found.add(Part(name))
        except ValueError:
            raise SettingsError([f"'{name}' is not a part: use {', '.join(p.value for p in Part)}"]) from None
    return found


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
        # What setup looks at on this computer (tests replace them)
        self._home = Path.home()
        self._which: Callable[[str], str | None] = shutil.which
        self._ram: Callable[[], float | None] = _setup.total_ram_gib
        self._free: Callable[[], int | None] = lambda: _disk.free_bytes(self._docker)

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    # Lifecycle

    def start(self, *names: Part | str, wait: bool = True, on_line: OnLine | None = None) -> Report:
        """Starts the parts named, or every one. The first start makes LiteLLM's secrets and the missing keys.
        wait: until the local model answers, reporting its startup milestones."""
        r = Report(on_line)
        self._start(names, wait, r)
        return r

    def _start(self, names: Sequence[Part | str], wait: bool, r: Report) -> None:
        chosen = self._chosen(names, r)
        self._docker_ready(r)
        server = self._model_server() if Part.MODEL in chosen else None
        # LiteLLM first: it doesn't need the GPU, so a model that has to wait for VRAM or can't start (its port
        # taken) doesn't keep the gateway down
        if Part.LITELLM in chosen:
            self._gateway.start(r)
        if server is not None and server.launch(r) and wait:
            server.wait(r)
        if r.ok and Part.LITELLM in chosen:
            r.section("Ready")
            r.good(f"address for the apps on this computer: {self._gateway.url}/v1")
            r.say("each app needs a key of its own: modelhearth key add NAME makes one, and prints what the app needs")
            if not self._settings.keys:
                r.say(f"for a chat in your browser, or another app: {APPS_PAGE}")

    def stop(self, *names: Part | str, on_line: OnLine | None = None) -> Report:
        """Stops the parts named, or every one. Their data stays."""
        r = Report(on_line)
        chosen = parts(names) or set(Part)
        self._docker.check(self._sleep)
        compose = self._compose()
        if Part.LITELLM in chosen:
            r.section("LiteLLM")
            compose.stop(["litellm", "db"])
            r.good("stopped (the database volume stays)")
        if Part.MODEL in chosen:
            r.section(self._engine.title if self._engine else "The local model")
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
        self._gateway.recreate("Recreating LiteLLM", r)
        return r

    # The local models

    @property
    def _local(self) -> LocalModels:
        place = Place(self._docker, self._runner, self._http, self._data_dir, self._docker.mode == "wsl")
        return LocalModels(self._settings, place, self._free)

    def _runnable(self, name: str) -> Engine:
        """A local model in the list with its engine, on a computer that isn't a Mac."""
        engine = self._local.engine(name)
        if self._no_model is not None:
            raise SettingsError([self._no_model])
        return engine

    def models(self) -> list[ModelStatus]:
        """The local models in the model list."""
        return self._local.status()

    def download_model(self, name: str, *, ask: Ask = nobody, on_line: OnLine | None = None) -> Report:
        """Puts a local model and its engine on this computer, asking for each first. What runs goes on."""
        engine = self._runnable(name)
        r = Report(on_line)
        self._docker_ready(r)
        if self._local.download(engine, ask, r):
            in_use = engine.model == self._settings.local_model
            r.section("Done")
            r.good("next: " + ("modelhearth start" if in_use else f"modelhearth model use {name}"))
        return r

    def remove_model(self, name: str, *, ask: Ask = nobody, on_line: OnLine | None = None) -> Report:
        """Deletes a local model's files, not its entry in the model list. SettingsError for the one in use."""
        engine = self._local.engine(name)
        r = Report(on_line)
        self._docker.check(self._sleep)
        self._local.remove(engine, self._running_model(), ask, r)
        return r

    def _running_model(self) -> str:
        """What the local model's container runs now, as its label says it, or ""."""
        c = self._compose().container(_project.MODEL_SERVICE)
        if c is None or c.state != "running":
            return ""
        labels = (self._docker.inspect("container", c.id) or {}).get("Config", {}).get("Labels") or {}
        return str(labels.get(_project.MODEL_LABEL) or "")

    def use_model(self, name: str, *, on_line: OnLine | None = None) -> Report:
        """Switches to another local model in the model list, which has to be on this computer: writes [model] use to
        the user's config.toml, then stops the old one, starts the new one, points LiteLLM at it and checks it with a
        chat. Without the model it changes nothing."""
        engine = self._runnable(name)
        before = self._settings.local_model
        assert before is not None
        config = self._config_file
        _userconfig.check_list(config, self._settings.litellm.models_file, "modelhearth model use")
        r = Report(on_line)
        self._docker_ready(r)
        if not self._local.ready(engine, r):
            r.say(f"nothing changed: {before.name} stays in use")
            return r
        r.section(f"Switching to {name}")
        _userconfig.write(config, "model", "use", name,
                          "modelhearth restart model and modelhearth restart litellm")
        r.good(f'use = "{name}" under [model] in {config}')
        self._settings = replace(self._settings, model=replace(self._settings.model, use=name))
        try:
            self._switch(r)
        except ModelhearthError as e:
            r.bad(str(e))
        if not r.ok and before.name != name:
            r.say(f"to go back: modelhearth model use {before.name}")
        return r

    def _switch(self, r: Report) -> None:
        """Starts the model now in use in place of the one that runs, and points LiteLLM at it."""
        server, gateway = self._model_server(), self._gateway
        assert server is not None
        self._compose().stop([_project.MODEL_SERVICE])
        booting = server.launch(r, recreate=True)
        through = gateway.running()
        if through:
            gateway.recreate("Pointing LiteLLM at it", r)
        if booting and server.wait(r):
            self._test_model(r)
            if through:
                gateway.test_local_model(r)

    def status(self) -> list[PartStatus]:
        """One status per part."""
        return [self._model_status(), self._gateway.status()]

    def test(self, *names: Part | str, on_line: OnLine | None = None) -> Report:
        """The checks of the parts named, or of every one: it answers, runs the pinned image, the cloud models work
        through LiteLLM, and the keys have their limits."""
        r = Report(on_line)
        chosen = self._chosen(names, r)
        if Part.MODEL in chosen:
            self._test_model(r)
        if Part.LITELLM in chosen:
            self._gateway.test(self._model_up(), r)
        return r

    def _test_model(self, r: Report) -> None:
        engine, server = self._engine, self._model_server()
        if engine is None or server is None:
            return
        r.section(f"{engine.model.name} on {engine.title}, {server.client.base}")
        server.test(r)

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

    # Keys

    def set_openrouter_key(self, key: str) -> None:
        """Stores OpenRouter's API key for the cloud models. A running LiteLLM needs restart("litellm")."""
        self._gateway.set_openrouter_key(key)

    def has_openrouter_key(self) -> bool:
        secrets = self._secrets.load()
        return secrets is not None and secrets.has_cloud_key

    def litellm_running(self) -> bool:
        """Whether LiteLLM answers."""
        return answers(self._http, f"{self._gateway.url}/health/liveliness")

    def client_key(self, name: str) -> str:
        """The key of a [keys.<name>] table. NotRunning before the first start."""
        return self._keys.show(name)

    def keys(self) -> list[KeyStatus]:
        """Every key, without the keys themselves."""
        return self._keys.status()

    def add_key(self, name: str, *, models: Sequence[str] = (), budget: float = DEFAULT_BUDGET,
                on_line: OnLine | None = None) -> NewKey:
        """Makes a key and saves its table in the user's config.toml. models: the local model, else every cloud one."""
        return self._keys.add(name, models, budget, Report(on_line))

    def rotate_key(self, name: str, *, on_line: OnLine | None = None) -> NewKey:
        """Revokes a key and makes a new one in its place."""
        return self._keys.rotate(name, Report(on_line))

    def remove_key(self, name: str, *, on_line: OnLine | None = None) -> None:
        """Revokes a key and takes its table out of config.toml."""
        self._keys.remove(name, Report(on_line))

    @property
    def _keys(self) -> Keys:
        return Keys(self._settings, self._config_file, self._secrets, self._gateway, local=self._no_model is None)

    @property
    def _config_file(self) -> Path:
        """The user's config.toml, which may not be there yet."""
        return self._settings.config or self._data_dir / _config.CONFIG_NAME

    # Tailnet

    def share(self, *, on_line: OnLine | None = None) -> Report:
        """Shares LiteLLM's /v1 on the tailnet. LiteLLM doesn't have to run for it."""
        r = Report(on_line)
        _tailnet.share(self._runner, self._settings, r)
        if r.ok and not self.litellm_running():
            r.warn("LiteLLM isn't running, so nothing answers there yet: modelhearth start")
        return r

    def unshare(self, *, on_line: OnLine | None = None) -> Report:
        """Stops this stack's tailnet share. Other projects' shares stay."""
        r = Report(on_line)
        _tailnet.unshare(self._runner, self._settings, r)
        return r

    def shares(self) -> list[Share]:
        """Every tailnet share on this computer, this stack's and other projects'."""
        return _tailnet.shares(self._runner, self._settings)

    # Setup and upgrades

    def setup(self, *, skip_model: bool = False, open_webui: bool = False, ask: Ask = nobody,
              ask_after: Ask = nobody, on_line: OnLine | None = None) -> Report:
        """Checks and installs what this computer needs (Docker, GPU support, WSL on Windows), pulls LiteLLM's images,
        and gets the local model with its engine, asking first. Safe to run again. ask_after: the questions at the end,
        whether to start what was set up and whether to install Open WebUI. open_webui: install it without asking."""
        r = Report(on_line)
        ready = _setup.Setup(self._settings, self._runner, self._docker, self._local, home=self._home,
                             which=self._which, ram=self._ram, sleep=self._sleep).run(r, ask, skip_model=skip_model)
        if ready and ask_after("Start it now?"):
            self._start(ready, True, r)
        if ready and r.ok:
            self._open_webui(open_webui, ask_after, r)
        elif open_webui:
            r.bad(f"Open WebUI isn't installed: it needs the rest first. Then: {_openwebui.COMMAND}")
        return r

    def _open_webui(self, asked_for: bool, ask: Ask, r: Report) -> None:
        """Installs Open WebUI as an app of its own, when the user asked for it or says yes to the offer."""
        app = _openwebui.OpenWebUI(self._docker, self._http, home=self._home, data_dir=self._data_dir,
                                   free=self._free, sleep=self._sleep)
        try:
            if not asked_for and not app.wanted(self.litellm_running(), ask, r):
                return
            if app.can_install(r):
                if not self.litellm_running():      # it makes the key, and Open WebUI joins its network
                    self._start([Part.LITELLM], True, r)
                    r.section("Installing Open WebUI")
                if r.ok:
                    app.install(lambda: self._open_webui_key(r), self._settings.litellm.port, r)
                if r.ok and self._no_model is None and not self._model_up():
                    r.say("the local model isn't running, so it can't answer there yet: modelhearth start")
        except ModelhearthError as e:
            r.bad(str(e))
        if not r.ok:
            r.say(f"The rest of modelhearth is set up. To try Open WebUI again: {_openwebui.COMMAND}")

    def _open_webui_key(self, r: Report) -> str:
        """The key it has, or a new one: for the local model under its own name, else for every cloud model."""
        if self._settings.key(_openwebui.KEY) is not None:
            return self._keys.show(_openwebui.KEY)
        models = [ANY_LOCAL] if self._no_model is None else []
        return self._keys.add(_openwebui.KEY, models, DEFAULT_BUDGET, r).key

    def runs_local(self, r: Report) -> bool:
        """Whether this computer can run the local model in use. Reports what it found."""
        engine = self._engine
        return engine is not None and engine.check_card(this_card(self._runner, self._docker.platform), r)

    def bench(self, kind: _bench.Kind = "all", *, on_line: OnLine | None = None) -> BenchResult:
        """Benchmarks the running local model and writes a report to the home folder's benchmarks folder."""
        r = Report(on_line)
        engine, server = self._engine, self._model_server()
        if engine is None or server is None:
            raise SettingsError([self._no_model or "there is no local model"])
        client = server.client
        if not client.healthy():
            raise NotRunning(f"{engine.title} is not ready on {client.base} (modelhearth start)")
        return _bench.run(engine, client, self._docker, self._http, self._model_key(), self._data_dir / "benchmarks",
                          kind, r)

    # Docker, and the parts' compose services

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

    def _chosen(self, names: Collection[Part | str], r: Report) -> set[Part]:
        """The parts named, or every part this stack uses: a cloud-only stack, or one on a Mac, has no local model.
        SettingsError when the local model is named there."""
        chosen = parts(names)
        if self._no_model is None:
            return chosen or set(Part)
        if Part.MODEL in chosen:
            raise SettingsError([self._no_model])
        if not chosen:
            r.say(self._no_model)
        return {Part.LITELLM}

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
        """The model server's API key, when you made one (<data>/model/api_key): the server then wants it, and
        LiteLLM sends it."""
        try:
            return "".join((self._data_dir / "model" / "api_key").read_text(encoding="utf-8").split()) or None
        except FileNotFoundError:
            return None

    def _model_server(self) -> ModelServer | None:
        engine = self._engine
        return ModelServer(self._settings, engine, self._docker, self._http, self._compose, self._model_key(),
                           self._sleep, self._clock) if engine else None

    @property
    def _gateway(self) -> Gateway:
        return Gateway(self._settings, self._http, self._secrets, self._compose_for, self._sleep)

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

    def _model_status(self) -> PartStatus:
        if self._no_model is not None and not answers(
                self._http, f"http://localhost:{self._settings.model.port}/health"):
            return PartStatus(Part.MODEL, "off", None, "no local model in the model list (cloud-only)"
                              if self._engine is None else "a Mac can't run the local model (no NVIDIA GPU)")
        server = self._model_server()
        if server is None:
            url = f"http://localhost:{self._settings.model.port}/v1"
            return PartStatus(Part.MODEL, "running", url, "not in the model list (cloud-only)")
        return server.status()
