"""The stack's model list: models.toml beside the user's config.toml, else the package's own
(DEFAULT_MODELS).

Each model is defined there once, with its limits. LiteLLM's config and OpenCode's provider entries are made from it,
and every cloud model gets the same OpenRouter provider filters, so nobody has to remember them (AGENTS.md, Never):

- data_collection: deny   only hosts that don't keep or train on prompts
- ignore                  the China-based providers (by parent company; OpenRouter lists some as Singapore)
- quantizations           fp8 or better, for open-weight models only: the cheapest hosts often run fp4 builds that
                          score below the published benchmarks. Closed models (OpenAI, Anthropic) don't get it:
                          OpenRouter lists their hosts as "unknown", so it would match none.

Each model's context and output limits go into LiteLLM's model info, where a key's holder can read them
(GET /v1/model/info lists the key's models); the agent platform takes its models from there.

A local model's entry also says which engine runs it and how: where it comes from, its names, its memory settings, its
own flags and the expert cache's tuning, so one entry describes the model. There can be several; the stack runs one,
the one [model] use names in config.toml.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MODELS_NAME = "models.toml"
# The default model list, beside the default config.toml in the package; its comments describe each field
DEFAULT_MODELS = Path(__file__).resolve().parent / "defaults" / MODELS_NAME
# OpenRouter's China-based providers. When OpenRouter adds one, add it here and to CHINA_PROVIDERS in
# ci/check_repo.py, which checks the two are the same.
CHINA_PROVIDERS = ("baidu", "alibaba", "deepseek", "z-ai", "streamlake", "stepfun", "siliconflow", "moonshotai",
                   "minimax", "tencent", "xiaomi", "novita", "nex-agi")
# What clients can always ask for, whichever local model runs. The gateway adds it; a model list can't define it.
DEFAULT_LOCAL = "local/default"
# In a client key's models: the local model in use, by its own name
ANY_LOCAL = "local/*"
FP8_OR_BETTER = ("fp8", "fp16", "bf16", "fp32")
_NAME = re.compile(r"(local|cloud)/[a-z0-9][a-z0-9._-]*")
_OPENROUTER_ID = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._:-]*")
_HF_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_SERVED_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_PACK = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.basalt")
_IMAGE = re.compile(r"[a-z0-9][a-z0-9._:/-]*@sha256:[0-9a-f]{64}")
# What runs a local model, by its name in the model list, with the keys its entry may have besides every local model's
ENGINES: dict[str, tuple[str, ...]] = {
    "vllm": ("folder", "kv_cache_bytes", "max_batched_tokens", "expert_cache"),
    "basalt": ("file", "sha256", "kv", "max_running"),
}
_LOCAL_KEYS = ("engine", "image", "repo", "revision", "served_names", "vision", "args")
_CLOUD_KEYS = ("openrouter", "open_weights")
_KEYS = {"name", "title", "context", "output", *_LOCAL_KEYS, *_CLOUD_KEYS,
         *(key for keys in ENGINES.values() for key in keys)}
# Keys an older model list has: what to write now
_OLD_KEYS = {"vllm": 'engine = "vllm" replaces vllm = true', "vllm_args": "vllm_args is called args now"}
_EXPERT_CACHE_KEYS = {"active", "slots", "host_rows"}


@dataclass(frozen=True)
class ExpertCache:
    """The vllm-expert-cache extension's tuning: how many experts per layer the GPU's bank holds."""

    active: int                       # bank slots per layer actually backed
    slots: int                        # slots reserved, so the bank can grow live with ec_resize
    host_rows: int | Literal["auto"]  # experts kept in system RAM; auto = 256 - active + 6


@dataclass(frozen=True)
class VllmModel:
    """How vLLM serves a local model: the rest of its entry in the model list."""

    repo: str                         # on Hugging Face
    revision: str                     # its commit there, all 40 characters
    folder: str                       # its folder in the models volume
    served_names: tuple[str, ...]     # vLLM's names for it: the first is LiteLLM's, the rest are aliases
    kv_cache_bytes: int | None = None     # the KV pool; None: vLLM's default
    max_batched_tokens: int | None = None  # the prefill chunk size; None: vLLM's default
    vision: bool = False              # image input; False runs it text only (--language-model-only)
    args: tuple[str, ...] = ()        # its own vLLM flags
    expert_cache: ExpertCache | None = None   # runs the vllm-expert-cache extension with this tuning


@dataclass(frozen=True)
class BasaltModel:
    """How Basalt serves a local model: the rest of its entry in the model list."""

    repo: str                         # on Hugging Face
    revision: str                     # its commit there, all 40 characters
    file: str                         # the model file (.basalt pack) in the repo
    sha256: str                       # that file's
    served_name: str                  # Basalt's name for it (--alias): it has one
    kv: str = ""                      # the KV cache's format, like int8; "": Basalt's default
    max_running: int = 1              # requests at once; the rest wait
    vision: bool = False              # image input
    args: tuple[str, ...] = ()        # its own Basalt flags


@dataclass(frozen=True)
class GatewayModel:
    """One model the gateway offers, by its name there (<local|cloud>/<model name with version>)."""

    name: str
    title: str                       # how clients like OpenCode show it
    context: int                     # tokens in, at most (a local model: what its engine is given)
    output: int                      # tokens out, at most
    vllm: VllmModel | None = None    # a local model vLLM runs, like this
    basalt: BasaltModel | None = None   # a local model Basalt runs, like this
    image: str = ""                  # a local model's own engine image, by digest; "": the engine's pinned one
    openrouter: str = ""             # a cloud model's id on OpenRouter, like deepseek/deepseek-v4.1-flash
    open_weights: bool = False       # an open-weight cloud model: only fp8-or-better hosts

    @property
    def cloud(self) -> bool:
        return bool(self.openrouter)

    @property
    def engine(self) -> str:
        """What runs a local model, by its name in the model list; "" for a cloud model."""
        return "vllm" if self.vllm else "basalt" if self.basalt else ""

    @property
    def served_name(self) -> str:
        """A local model's name in its engine, which LiteLLM asks for; "" for a cloud model."""
        if self.basalt:
            return self.basalt.served_name
        return self.vllm.served_names[0] if self.vllm else ""


def _number(entry: Mapping[str, Any], key: str, where: str, problem: Callable[[str], None]) -> int:
    value = entry.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        problem(f"{where}: {key} must be a whole number of tokens above 0, not {value!r}")
        return 0
    return value


def _positive(entry: Mapping[str, Any], key: str, where: str, problem: Callable[[str], None]) -> int | None:
    """An optional whole number above 0: None when it isn't set."""
    if key not in entry:
        return None
    value = entry[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        problem(f"{where}: {key} must be a whole number above 0, not {value!r}")
        return None
    return value


def _expert_cache(value: Any, where: str, problem: Callable[[str], None]) -> ExpertCache | None:
    """[model.expert_cache], checked: None when it isn't set or has a problem."""
    if value is None:
        return None
    fix = ("a table with active, slots and host_rows, like [model.expert_cache] after the model's other keys "
           f"({DEFAULT_MODELS} has the default model's)")
    if not isinstance(value, dict):
        problem(f"{where}: expert_cache must be {fix}")
        return None
    bad = [f"unknown {k}" for k in sorted(set(value) - _EXPERT_CACHE_KEYS)]
    numbers = {k: value.get(k) for k in ("active", "slots")}
    bad += [f"{k} must be a whole number above 0" for k, n in numbers.items()
            if not isinstance(n, int) or isinstance(n, bool) or n < 1]
    host_rows = value.get("host_rows", "auto")
    if host_rows != "auto" and (not isinstance(host_rows, int) or isinstance(host_rows, bool)
                                or not 1 <= host_rows <= 256):
        bad.append('host_rows must be "auto" or a whole number from 1 to 256')
    if bad:
        problem(f"{where}: expert_cache: {'; '.join(bad)} ({fix})")
        return None
    return ExpertCache(value["active"], value["slots"], host_rows)


@dataclass(frozen=True)
class _Local:
    """What every local model's entry has, whatever runs it."""

    repo: str
    revision: str
    served_names: tuple[str, ...]
    vision: bool
    args: tuple[str, ...]


def _local(entry: Mapping[str, Any], where: str, problem: Callable[[str], None]) -> _Local:
    """The settings every engine takes, checked; each problem goes to problem()."""
    repo = entry.get("repo")
    if not isinstance(repo, str) or not _HF_REPO.fullmatch(repo):
        problem(f"{where}: repo must be the model's Hugging Face repo, like local-inference-lab/Qwen4-35B-A3B-NVFP4")
        repo = ""
    revision = entry.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        problem(f"{where}: revision must be the model's commit on Hugging Face, all 40 characters (it refuses "
                "short ones)")
        revision = ""
    names = entry.get("served_names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and _SERVED_NAME.fullmatch(n)
                                                         for n in names):
        problem(f"{where}: served_names must list the engine's names for the model, like [\"qwen4\"] (the first is the "
                "one LiteLLM asks for)")
        names = []
    vision = entry.get("vision", False)
    if not isinstance(vision, bool):
        problem(f"{where}: vision is true or false")
        vision = False
    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) and a for a in args):
        problem(f"{where}: args must list the engine's flags for the model as strings, like [\"--reasoning-parser\", "
                f"\"qwen4\"] ({DEFAULT_MODELS} has the default model's)")
        args = []
    return _Local(repo, revision, tuple(names), vision, tuple(args))


def _vllm_model(entry: Mapping[str, Any], where: str, problem: Callable[[str], None]) -> VllmModel:
    """A local model's vLLM settings, checked."""
    local = _local(entry, where, problem)
    folder = entry.get("folder", local.repo.rpartition("/")[2])
    if not isinstance(folder, str) or not _SERVED_NAME.fullmatch(folder):
        problem(f"{where}: folder must be a folder name (letters, digits, '.', '_' and '-')")
        folder = ""
    return VllmModel(local.repo, local.revision, folder, local.served_names,
                     _positive(entry, "kv_cache_bytes", where, problem),
                     _positive(entry, "max_batched_tokens", where, problem), local.vision, local.args,
                     _expert_cache(entry.get("expert_cache"), where, problem))


def _basalt_model(entry: Mapping[str, Any], where: str, problem: Callable[[str], None]) -> BasaltModel:
    """A local model's Basalt settings, checked."""
    local = _local(entry, where, problem)
    file = entry.get("file")
    if not isinstance(file, str) or not _PACK.fullmatch(file):
        problem(f"{where}: file must be the .basalt model file in the repo, like Qwen4-35B-A3B-NVFP4.basalt "
                "(Basalt runs no other kind)")
        file = ""
    sha256 = entry.get("sha256")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        problem(f"{where}: sha256 must be the file's sha256, 64 hex digits (its page on Hugging Face shows it)")
        sha256 = ""
    if len(local.served_names) > 1:
        problem(f"{where}: served_names must be one name, because Basalt has one for a model")
    kv = entry.get("kv", "")
    if not isinstance(kv, str) or (kv and not re.fullmatch(r"[a-z0-9_]+", kv)):
        problem(f"{where}: kv must be a KV cache format, like int8")
        kv = ""
    max_running = _positive(entry, "max_running", where, problem) or 1
    if max_running > 64:
        problem(f"{where}: max_running is at most 64")
    return BasaltModel(local.repo, local.revision, file, sha256, (local.served_names or ("",))[0], kv, max_running,
                       local.vision, local.args)


def _engines() -> str:
    return " or ".join(f'engine = "{name}"' for name in ENGINES)


def read_models(path: Path, problem: Callable[[str], None]) -> tuple[GatewayModel, ...]:
    """The models in a models.toml, checked; each problem goes to problem()."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        problem(f"can't read {path}: {e.strerror or e}")
        return ()
    except tomllib.TOMLDecodeError as e:
        problem(f"{path} isn't valid TOML: {e}")
        return ()
    unknown = set(data) - {"model"}
    if unknown:
        problem(f"{path}: only [[model]] tables belong here, not {', '.join(sorted(unknown))}")
    entries = data.get("model", [])
    if not isinstance(entries, list):
        problem(f"{path}: model must be a list of [[model]] tables")
        return ()
    models: list[GatewayModel] = []
    for i, entry in enumerate(entries, 1):
        name = entry.get("name")
        where = f"{path.name}, model {i}" + (f" ({name})" if isinstance(name, str) else "")
        for key in sorted(set(entry) & set(_OLD_KEYS)):
            problem(f"{where}: {_OLD_KEYS[key]}")
        others = sorted(set(entry) - _KEYS - set(_OLD_KEYS))
        if others:
            problem(f"{where}: unknown {', '.join(others)} (known: {', '.join(sorted(_KEYS))})")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            problem(f"{where}: name must be <local|cloud>/<model name with version>, like cloud/glm-5.3")
            continue
        if name == DEFAULT_LOCAL:
            problem(f"{where}: {DEFAULT_LOCAL} is the gateway's name for the local model in use; give this one a name "
                    "of its own")
            continue
        engine, openrouter = entry.get("engine"), entry.get("openrouter", "")
        if set(entry) & set(_OLD_KEYS):
            continue   # its problem is above
        if (engine is None) != bool(openrouter):
            problem(f"{where}: set either {_engines()} (a local model) or openrouter = \"<its id>\"")
            continue
        if engine is not None and (not isinstance(engine, str) or engine not in ENGINES):
            problem(f"{where}: engine must be {_engines()}, not {engine!r}")
            continue
        if engine and not name.startswith("local/"):
            problem(f"{where}: a model with an engine is named local/...")
        others = sorted({k for keys in ENGINES.values() for k in keys} - set(ENGINES.get(engine or "", ())))
        wrong = [k for k in (others if engine else [*_LOCAL_KEYS, *others]) if k in entry]
        if wrong:
            problem(f"{where}: {f'a model on {engine}' if engine else 'a cloud model'} has no {', '.join(wrong)}")
        image = entry.get("image", "")
        if "image" in entry and (not isinstance(image, str) or not _IMAGE.fullmatch(image)):
            problem(f"{where}: image must be the engine's image with its digest, like repo/name@sha256:<64 hex digits>")
            image = ""
        if openrouter and (not name.startswith("cloud/") or not isinstance(openrouter, str)
                           or not _OPENROUTER_ID.fullmatch(openrouter)):
            problem(f"{where}: a cloud model is named cloud/... and its openrouter is an id like "
                    "deepseek/deepseek-v4.1-flash")
        title = entry.get("title", name)
        models.append(GatewayModel(name, str(title), _number(entry, "context", where, problem),
                                   _number(entry, "output", where, problem),
                                   vllm=_vllm_model(entry, where, problem) if engine == "vllm" else None,
                                   basalt=_basalt_model(entry, where, problem) if engine == "basalt" else None,
                                   image=image,
                                   openrouter=openrouter if isinstance(openrouter, str) else "",
                                   open_weights=entry.get("open_weights", False) is True))
    names = [m.name for m in models]
    for name in sorted({n for n in names if names.count(n) > 1}):
        problem(f"{path.name} defines {name} twice")
    folders: dict[str, tuple[str, str, str]] = {}
    for m in models:
        if m.vllm is not None and m.vllm.folder:
            first, *model = folders.setdefault(m.vllm.folder, (m.name, m.vllm.repo, m.vllm.revision))
            if model != [m.vllm.repo, m.vllm.revision]:
                problem(f"{path.name}: {first} and {m.name} are different models in the same folder, {m.vllm.folder}: "
                        "give one another folder")
    return tuple(models)


def provider_filters(model: GatewayModel) -> dict[str, Any]:
    """The OpenRouter provider filters every cloud model sends (the module's docstring says why)."""
    filters: dict[str, Any] = {"data_collection": "deny"}
    if model.open_weights:
        filters["quantizations"] = list(FP8_OR_BETTER)
    filters["ignore"] = list(CHINA_PROVIDERS)
    return filters


def litellm_entry(model: GatewayModel) -> dict[str, Any]:
    limits = {"max_input_tokens": model.context, "max_output_tokens": model.output}
    if not model.cloud:
        return {"model_name": model.name,
                # LiteLLM's name for any server with vLLM's OpenAI-style API
                "litellm_params": {"model": f"hosted_vllm/{model.served_name}",
                                   "api_base": "os.environ/MODEL_API_BASE",
                                   # "none" unless the model server has a key (modelhearth passes it through)
                                   "api_key": "os.environ/MODEL_API_KEY", "timeout": 600},
                "model_info": limits}
    return {"model_name": model.name,
            "litellm_params": {"model": f"openrouter/{model.openrouter}", "api_key": "os.environ/OPENROUTER_API_KEY",
                               "extra_body": {"provider": provider_filters(model)}},
            "model_info": {"disable_background_health_check": True, **limits}}


def litellm_config(models: tuple[GatewayModel, ...]) -> str:
    """LiteLLM's config: the model list, and the rest as it was in payload/litellm-config.yaml. JSON, which YAML
    reads too. Secrets come from litellm.env in modelhearth's home folder, never from here."""
    config = {
        "model_list": [litellm_entry(m) for m in models],
        "litellm_settings": {
            # The local model is one server: retrying it before failing only adds delay
            "num_retries": 0,
            "request_timeout": 600,
        },
        "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY", "database_url": "os.environ/DATABASE_URL"},
    }
    return json.dumps(config, indent=2) + "\n"


def opencode_config(models: tuple[GatewayModel, ...], base_url: str) -> str:
    """OpenCode's config for the gateway: a provider with these models (opencode.json; the key comes from
    LITELLM_API_KEY, never from the file)."""
    entries = {m.name: {"name": f"{m.title} ({'cloud' if m.cloud else 'local'}, via LiteLLM)",
                        "limit": {"context": m.context, "output": m.output}} for m in models}
    config: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "providers": {"litellm": {
            "name": "LiteLLM (local gateway)",
            "env": ["LITELLM_API_KEY"],
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": base_url, "apiKey": "{env:LITELLM_API_KEY}"},
            "models": entries,
        }},
    }
    if models:
        config["model"] = f"litellm/{models[0].name}"
    return json.dumps(config, indent=2) + "\n"
