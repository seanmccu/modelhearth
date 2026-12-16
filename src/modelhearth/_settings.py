"""The local AI stack's settings: the package's defaults/config.toml, the user's config.toml on top
and MODELHEARTH_* environment variables over both (_config.py says how), for the local model, LiteLLM, Open WebUI, the
tailnet and Docker, typed and checked.

Every problem is reported at once, as one SettingsError.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from . import _config
from ._models import ANY_LOCAL, DEFAULT_LOCAL, MODELS_NAME, GatewayModel, read_models
from ._paths import home_dir

APP_NAME = "modelhearth"
# The package's defaults and pins, shipped in the package, so an installed tool finds them too. pin
# writes them in a checkout of the project.
DEFAULTS = Path(__file__).resolve().parent / "defaults" / _config.CONFIG_NAME
# The user's config.toml, when it isn't the home folder's (~/.modelhearth/config.toml)
CONFIG_ENV_VAR = "MODELHEARTH_CONFIG"
# Moves the home folder
HOME_ENV_VAR = "MODELHEARTH_HOME"
# MODELHEARTH_<TABLE>_<KEY> sets one setting, like MODELHEARTH_MODEL_PORT
ENV_PREFIX = "MODELHEARTH"
_DIGEST = r"sha256:[0-9a-f]{64}"
_VERSION = r"\d+(\.\d+)*[0-9A-Za-z.+-]*"
_NAME = r"[a-z0-9][a-z0-9_-]*"
DockerMode = Literal["auto", "native", "wsl"]


class Part(StrEnum):
    """What the stack runs. LITELLM includes its Postgres database."""

    MODEL = "model"          # the local model, on whichever engine runs it
    LITELLM = "litellm"
    OPENWEBUI = "openwebui"


@dataclass(frozen=True)
class ImageRef:
    repo: str      # ghcr.io/berriai/litellm
    tag: str       # the version `pin` resolves
    digest: str    # sha256:...: what runs

    @property
    def pinned(self) -> str:
        return f"{self.repo}@{self.digest}"


@dataclass(frozen=True)
class ExtensionRef:
    repo: str        # git URL of the expert-cache extension
    commit: str


@dataclass(frozen=True)
class VramGuard:
    """The local model starts only when the GPU has at most max_used_mib in use, waiting up to wait_minutes."""

    max_used_mib: int
    wait_minutes: int


@dataclass(frozen=True)
class ModelSettings:
    """Which local model the stack runs, where it answers on this computer and when it may start, whatever engine
    runs it."""

    use: str        # its name in the model list; "": the first local one there
    port: int
    vram: VramGuard


@dataclass(frozen=True)
class VllmSettings:
    """vLLM's pins; the models it serves are in the model list (GatewayModel.vllm)."""

    image: ImageRef
    extension: ExtensionRef


@dataclass(frozen=True)
class BasaltSettings:
    """What Basalt's image is built from (_basalt_image.py): pins only."""

    version: str
    release_sha256: str     # of the release's basalt-v<version>-linux-x64.tar.gz
    base: ImageRef          # what the image is built on: CUDA's runtime libraries
    uv: ImageRef            # installs Python and the server's packages during the build
    python_version: str


@dataclass(frozen=True)
class CosignPin:
    version: str
    checksums_sha256: str   # of the release's cosign_checksums.txt, which covers every system's binary; "" until pinned


@dataclass(frozen=True)
class ClientKey:
    """A LiteLLM key for one client (an app, a person, an agent sandbox)."""

    name: str
    budget: float                   # USD; applied only when the key is created
    models: tuple[str, ...]


@dataclass(frozen=True)
class LiteLLMSettings:
    image: ImageRef
    postgres_image: ImageRef
    cosign: CosignPin
    port: int
    db_port: int
    clients: tuple[ClientKey, ...]
    models: tuple[GatewayModel, ...] = ()   # the model list, from models_file
    models_file: Path | None = None          # models.toml beside the user's config.toml, else the defaults'

    def client(self, name: str) -> ClientKey | None:
        return next((c for c in self.clients if c.name == name), None)

    def model(self, name: str) -> GatewayModel | None:
        return next((m for m in self.models if m.name == name), None)


@dataclass(frozen=True)
class OpenWebUISettings:
    enabled: bool                     # False: start, test, share and setup leave it out
    image: ImageRef                   # openwebui.image_tag, openwebui.image
    port: int
    web_search_engine: str
    function_calling: Literal["native", "legacy"]


@dataclass(frozen=True)
class TailnetSettings:
    litellm_port: int | None          # LiteLLM's /v1 on the tailnet; None: not shared
    openwebui_https_port: int | None  # Open WebUI over HTTPS on the tailnet; None: not shared


@dataclass(frozen=True)
class DockerSettings:
    mode: DockerMode                  # auto: native if `docker` works here, else Docker Engine in WSL
    wsl_distro: str                   # Windows: the WSL distro that runs Docker Engine
    wsl_memory: str | None            # Windows: WSL's memory limit (.wslconfig)
    wsl_swap: str | None


@dataclass(frozen=True)
class Settings:
    defaults: Path                    # the package's defaults/config.toml
    model: ModelSettings              # which local model runs, its port and its start-up guard
    vllm: VllmSettings                # vLLM's pins
    litellm: LiteLLMSettings
    openwebui: OpenWebUISettings
    tailnet: TailnetSettings
    docker: DockerSettings
    basalt: BasaltSettings            # what Basalt's image is built from
    config: Path | None = None        # the user's config.toml read on top of the defaults, if any

    @property
    def local_model(self) -> GatewayModel | None:
        """The model this stack runs itself: the one in use. None for a cloud-only stack."""
        local = [m for m in self.litellm.models if not m.cloud]
        return next((m for m in local if m.name == self.model.use), None if self.model.use or not local else local[0])

    @property
    def offered(self) -> tuple[GatewayModel, ...]:
        """The models LiteLLM offers: the local one in use (the card runs one at a time), by its own name and as
        local/default, and the cloud ones."""
        local = self.local_model
        named = (replace(local, name=DEFAULT_LOCAL, title="Local model"), local) if local else ()
        return (*named, *(m for m in self.litellm.models if m.cloud))

    @property
    def clients(self) -> tuple[ClientKey, ...]:
        """The client keys this stack makes and checks: one per [litellm.keys.<name>] table, without Open WebUI's while
        it is off. A key it already has stays as it is."""
        return tuple(c for c in self.litellm.clients if c.name != Part.OPENWEBUI or self.openwebui.enabled)

    def key_models(self, client: ClientKey) -> tuple[str, ...]:
        """The models a client's key may call, local/* as the name of the local model in use."""
        local = self.local_model
        names = [local.name if name == ANY_LOCAL and local else name for name in client.models]
        return tuple(dict.fromkeys(names))


def _image(v: _config.Values, key: str, repo: str, tag: str, fix: str) -> ImageRef:
    value = v.match(key, (re.escape(repo) if repo else r"[^@\s]+") + "@" + _DIGEST,
                    f"an image pinned by digest, like {repo or 'repo'}@sha256:<digest> ({fix})")
    return ImageRef(repo or value.partition("@")[0], tag, value.partition("@")[2])


def _vllm(v: _config.Values) -> VllmSettings:
    return VllmSettings(
        image=_image(v, "vllm.image", "", v.text("vllm.image_tag"), "see README, Updates"),
        extension=ExtensionRef(v.text("vllm.extension.repo"),
                               v.match("vllm.extension.commit", r"[0-9a-f]{40}", "a full commit hash")),
    )


# Settings that have another name now: naming the new one beats "isn't one of these settings"
MOVED = {f"vllm.{name}": f"model.{name}" for name in ("port", "start_max_used_mib", "start_wait_minutes")}


def _moved(v: _config.Values, personal: frozenset[_config.Key], config: Path | None) -> frozenset[_config.Key]:
    """A problem for each setting of the user's that has another name now; returns the others."""
    old = {_config.key_of(name): new for name, new in MOVED.items()}
    for key in sorted(personal & set(old)):
        v.problem(f"{config} sets {_config.dotted(key)}, which is called {old[key]} now")
    for key, new in old.items():
        env = _config.env_name(v.prefix, key)
        if env in v.environ:
            v.env_used.add(env)
            v.problem(f"the environment variable {env} is called "
                      f"{_config.env_name(v.prefix, _config.key_of(new))} now")
    return personal - set(old)


def _basalt(v: _config.Values) -> BasaltSettings:
    exact = r"\d+\.\d+\.\d+"
    return BasaltSettings(
        version=v.match("basalt.version", exact, "an exact version, like 0.7.3"),
        release_sha256=v.match("basalt.release_sha256", r"[0-9a-f]{64}", "the release archive's sha256"),
        base=_image(v, "basalt.base.image", "", v.text("basalt.base.image_tag"), "see README, Updates"),
        uv=_image(v, "basalt.uv.image", "", v.text("basalt.uv.image_tag"), "see README, Updates"),
        python_version=v.match("basalt.python.version", exact, "an exact version, like 3.12.16"),
    )


def _clients(v: _config.Values) -> tuple[ClientKey, ...]:
    """One key per [litellm.keys.<name>] table: the defaults' first, then the user's."""
    clients = []
    names = v.children("litellm.keys")
    if not names:
        v.problem("there are no client keys: [litellm.keys.<name>] tables")
    for name in names:
        if not re.fullmatch(_NAME, name):
            v.problem(f"litellm.keys: '{name}' can't be a key name (a-z, 0-9, _ and -)")
            continue
        key = ("litellm", "keys", name)
        missing = [field for field in ("budget", "models") if not v.has((*key, field))]
        if missing:
            v.problem(f"[litellm.keys.{name}] needs {' and '.join(missing)}")
            continue
        clients.append(ClientKey(name, v.number((*key, "budget")), v.words((*key, "models"), required=True)))
    return tuple(clients)


def models_file(defaults: Path, config: Path | None) -> Path:
    """The model list: models.toml beside the user's config.toml when there is one, else the defaults'."""
    if config is not None and (config.parent / MODELS_NAME).is_file():
        return config.parent / MODELS_NAME
    return defaults.parent / MODELS_NAME


def _litellm(v: _config.Values, models: tuple[GatewayModel, ...], path: Path, openwebui: bool) -> LiteLLMSettings:
    clients = _clients(v)
    names = {m.name for m in models}
    if any(not m.cloud for m in models):
        names |= {DEFAULT_LOCAL, ANY_LOCAL}
    for client in clients:
        if client.name == Part.OPENWEBUI and not openwebui:
            continue   # not used while Open WebUI is off, so the defaults' local/* is fine in a cloud-only list
        for name in client.models:
            if name in (DEFAULT_LOCAL, ANY_LOCAL) and name not in names:
                v.problem(f"{v.name(('litellm', 'keys', client.name, 'models'))} names {name}, but {path} has no "
                          "local model")
            elif name not in names:
                v.problem(f"{v.name(('litellm', 'keys', client.name, 'models'))} names {name}, which {path} "
                          "doesn't define")
    return LiteLLMSettings(
        image=_image(v, "litellm.image", v.text("litellm.image_repo"), v.match("litellm.version", _VERSION,
                     "an exact version"), "run: modelhearth pin litellm"),
        postgres_image=_image(v, "postgres.image", "docker.io/library/postgres",
                              v.match("postgres.version", r"\d+", "a major version"), "run: modelhearth pin postgres"),
        cosign=CosignPin(v.match("cosign.version", _VERSION, "an exact version"),
                         v.match("cosign.checksums_sha256", r"[0-9a-f]{64}",
                                 "a sha256 (modelhearth pin litellm records it)", required=False)),
        port=v.port("litellm.port"),
        db_port=v.port("litellm.db_port"),
        clients=clients,
        models=models,
        models_file=path,
    )


def _use(v: _config.Values, models: tuple[GatewayModel, ...], path: Path) -> str:
    """model.use: a local model in the list, or "" for its first one."""
    use = v.text("model.use", required=False)
    local = [m.name for m in models if not m.cloud]
    if use and use not in local:
        v.problem(f"{v.name('model.use')} is {use}, which isn't a local model in {path} "
                  f"({'it has ' + ', '.join(local) if local else 'it has none'})")
    return use


def _openwebui(v: _config.Values) -> OpenWebUISettings:
    calling = v.choice("openwebui.function_calling", ("native", "legacy"))
    return OpenWebUISettings(
        enabled=v.flag("openwebui.enabled"),
        image=_image(v, "openwebui.image", "", v.match("openwebui.image_tag", r"v\d+\.\d+\.\d+",
                                                       "an exact version, like v0.14.0"),
                     "run: modelhearth pin openwebui"),
        port=v.port("openwebui.port"),
        web_search_engine=v.text("openwebui.web_search_engine"),
        function_calling="legacy" if calling == "legacy" else "native",
    )


def settings_from_values(values: Mapping[_config.Key, Any], defaults: Path, config: Path | None = None,
                         personal: frozenset[_config.Key] = frozenset(),
                         environ: Mapping[str, str] | None = None) -> Settings:
    """Settings from already-read values (what load_settings does after reading the files). defaults: the defaults
    file they came from; config: the user's config.toml, if any, whose settings are personal: each must be one these
    settings read. environ: the MODELHEARTH_* environment variables that win over both (None: none)."""
    v = _config.Values(values, defaults, ENV_PREFIX, environ)
    mode = v.choice("docker.mode", ("auto", "native", "wsl"), required=False, default="auto")
    path = models_file(defaults, config)
    models = read_models(path, v.problem)
    openwebui = _openwebui(v)
    settings = Settings(
        defaults=defaults,
        config=config,
        model=ModelSettings(_use(v, models, path), v.port("model.port"),
                            VramGuard(v.integer("model.start_max_used_mib"), v.integer("model.start_wait_minutes"))),
        vllm=_vllm(v),
        litellm=_litellm(v, models, path, openwebui.enabled),
        openwebui=openwebui,
        tailnet=TailnetSettings(v.optional_port("tailnet.litellm_http_port"),
                                v.optional_port("tailnet.openwebui_https_port")),
        docker=DockerSettings(
            mode="native" if mode == "native" else "wsl" if mode == "wsl" else "auto",
            wsl_distro=v.text("wsl.distro"),
            wsl_memory=v.match("wsl.memory", r"\d+[KMGT]?B", "like 48GB", required=False) or None,
            wsl_swap=v.match("wsl.swap", r"\d+[KMGT]?B", "like 16GB", required=False) or None,
        ),
        basalt=_basalt(v),
    )
    ports = {"model.port": settings.model.port, "litellm.port": settings.litellm.port,
             "litellm.db_port": settings.litellm.db_port}
    if openwebui.enabled:
        ports["openwebui.port"] = openwebui.port
    seen: dict[int, str] = {}
    for key, port in ports.items():
        if port and port in seen:
            v.problem(f"{v.name(key)} and {v.name(seen[port])} are both {port}")
        seen.setdefault(port, key)
    personal = _moved(v, personal, config)
    if config is not None:
        v.unused(personal, config)
    v.unused_env(frozenset({CONFIG_ENV_VAR, HOME_ENV_VAR}))
    v.check()
    return settings


def load_settings(config: Path | str | None = None, *, defaults: Path = DEFAULTS, home: Path | None = None,
                  environ: Mapping[str, str] | None = None) -> Settings:
    """Reads and checks the local AI stack's settings.

    config: the user's config.toml, read on top of the defaults. When None: the file MODELHEARTH_CONFIG names, else
    config.toml in the home folder when there is one, else none (the defaults alone).
    defaults: the defaults and pins (the package's own; another for tests and maintainers).
    home: the home folder (default: the one MODELHEARTH_HOME names, else ~/.modelhearth).
    environ: the environment, for MODELHEARTH_CONFIG, MODELHEARTH_HOME and the MODELHEARTH_* settings
        (default: os.environ).
    Raises SettingsError listing every problem.
    """
    env = os.environ if environ is None else environ
    folder = home if home is not None else home_dir(APP_NAME, HOME_ENV_VAR, env)
    found = _config.find_config(Path(config) if config else None, CONFIG_ENV_VAR, folder, env)
    loaded = _config.load(defaults, found)
    return settings_from_values(loaded.values, loaded.defaults, loaded.config, loaded.personal, env)
