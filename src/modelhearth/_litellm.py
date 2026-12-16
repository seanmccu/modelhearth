"""LiteLLM: its secrets, the client keys and the smoke test (it replaced start-litellm.sh and smoke-test.sh).

Secrets live in <data>/litellm, made on the first start and never in the repo:
    db.env        Postgres' password
    litellm.env   master key, salt key (and OPENROUTER_API_KEY for the cloud models: modelhearth openrouter-key); the
                  database's address comes from the compose file, so a DATABASE_URL here (as the PowerShell
                  version wrote) is unused
    keys/<name>   one key per client ([litellm.keys.<name>])
Don't change LITELLM_SALT_KEY after the first start: it encrypts what LiteLLM stores in Postgres.
"""

from __future__ import annotations

import os
import re
import secrets
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._errors import ModelhearthError, NotRunning
from ._http import Http
from ._models import DEFAULT_LOCAL
from ._report import Report
from ._settings import ClientKey, Settings

KEY_TEXT = re.compile(r"[A-Za-z0-9._~+/=-]{8,512}")
# What the chat checks ask for: a short answer, so they cost little
CHAT_PROMPT = "Reply with the single word: ready"


def private_dir(path: Path) -> Path:
    """A folder only you can read (mode 700 outside Windows; on Windows the home folder is under %USERPROFILE%,
    which only you, administrators and SYSTEM can read)."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        path.chmod(0o700)
    return path


def write_private(path: Path, text: str) -> None:
    """Writes a file only you can read, replacing it in one step."""
    private_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def parse_env(text: str) -> dict[str, str]:
    """KEY=value lines, in order (an env file as Docker reads one: no quotes removed, # starts a comment line)."""
    values: dict[str, str] = {}
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class Secrets:
    litellm_env: dict[str, str]
    db_password: str

    @property
    def master_key(self) -> str:
        return self.litellm_env.get("LITELLM_MASTER_KEY", "")

    @property
    def has_cloud_key(self) -> bool:
        return bool(self.litellm_env.get("OPENROUTER_API_KEY"))


class SecretStore:
    """<data>/litellm: the secrets and the client keys."""

    def __init__(self, data_dir: Path) -> None:
        self.dir = data_dir / "litellm"
        self.keys_dir = self.dir / "keys"

    def load(self) -> Secrets | None:
        """The secrets, or None before the first start."""
        try:
            env = parse_env((self.dir / "litellm.env").read_text(encoding="utf-8"))
            db = parse_env((self.dir / "db.env").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        return Secrets(env, db.get("POSTGRES_PASSWORD", ""))

    def ensure(self, report: Report) -> Secrets:
        """Makes the missing secrets (a fresh computer's first start) and returns them."""
        private_dir(self.keys_dir)
        db_file, env_file = self.dir / "db.env", self.dir / "litellm.env"
        if not db_file.exists():
            write_private(db_file, f"POSTGRES_PASSWORD={secrets.token_hex(24)}\n")
            report.good("made Postgres' password")
        if not env_file.exists():
            write_private(env_file, f"LITELLM_MASTER_KEY=sk-{secrets.token_hex(24)}\n"
                                    f"LITELLM_SALT_KEY=sk-{secrets.token_hex(24)}\n")
            report.good("made the master key and the salt key")
        found = self.load()
        assert found is not None
        return found

    def key_file(self, name: str) -> Path:
        return self.keys_dir / name

    def key(self, name: str) -> str | None:
        try:
            text = self.key_file(name).read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        return text or None

    def store_key(self, name: str, key: str) -> None:
        if not KEY_TEXT.fullmatch(key):
            raise ModelhearthError(f"LiteLLM sent something that isn't a key for {name}; nothing was stored")
        write_private(self.key_file(name), key + "\n")

    def set_env(self, name: str, value: str, report: Report) -> None:
        """Sets one line of litellm.env (made first if it's missing), keeping the others."""
        self.ensure(report)
        path = self.dir / "litellm.env"
        lines = [line for line in path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
                 if line.strip() and line.partition("=")[0].strip() != name]
        write_private(path, "\n".join([*lines, f"{name}={value}"]) + "\n")


class LiteLLMAdmin:
    """LiteLLM's key API, with the master key."""

    def __init__(self, http: Http, url: str, master_key: str) -> None:
        self._http = http
        self._url = url
        self._headers = {"Authorization": f"Bearer {master_key}"}

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        answer = self._http.request("POST", f"{self._url}{path}", json=body, headers=self._headers, timeout=60)
        if not answer.ok:
            raise ModelhearthError(f"LiteLLM {path}: HTTP {answer.status}: {answer.text[:300]}")
        return answer.json()

    def generate(self, client: ClientKey, models: Iterable[str]) -> str:
        data = self._post("/key/generate", {"key_alias": client.name, "models": list(models),
                                            "max_budget": client.budget, "budget_duration": "30d"})
        return str(data["key"]) if isinstance(data, dict) and data.get("key") else ""

    def update_models(self, key: str, models: Iterable[str]) -> None:
        self._post("/key/update", {"key": key, "models": list(models)})


def ensure_keys(settings: Settings, store: SecretStore, admin: LiteLLMAdmin, report: Report) -> None:
    """One key per client with a 30-day budget, made once. Each key's models are applied on every run, so
    litellm.keys.<name>.models stays the source of truth; budgets apply only when a key is made."""
    if not settings.litellm.clients:
        report.say("none to make: add a [litellm.keys.<name>] table to your config.toml for each client, then "
                   "modelhearth sync-keys")
    for client in settings.litellm.clients:
        allowed = settings.key_models(client)
        models = ", ".join(allowed)
        key = store.key(client.name)
        try:
            if key:
                admin.update_models(key, allowed)
                report.good(f"key for {client.name} exists (models: {models})")
                continue
            store.store_key(client.name, admin.generate(client, allowed))
            report.good(f"made the key for {client.name} (${client.budget:g} / 30 days, models: {models})")
        except ModelhearthError as e:
            report.bad(f"key for {client.name}: {e}")


def wait_ready(http: Http, url: str, running: Callable[[], bool], sleep: Callable[[float], None],
               tries: int = 90) -> bool:
    """Waits until LiteLLM says it is ready (up to 3 minutes); False when it stops or never gets there."""
    for i in range(tries):
        try:
            if http.request("GET", f"{url}/health/readiness", timeout=5).ok:
                return True
        except NotRunning:
            pass
        if not running():
            return False
        if i + 1 < tries:
            sleep(2)
    return False


def _chat(http: Http, url: str, key: str, body: dict[str, Any], timeout: float = 300) -> tuple[int, Any]:
    try:
        answer = http.request("POST", f"{url}/v1/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
    except NotRunning as e:
        return 0, str(e)
    try:
        return answer.status, answer.json()
    except ValueError:
        return answer.status, answer.text


def _reply_text(data: Any) -> str:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ""
    text = str(message.get("content") or "").strip()
    return text[:80] if text else "(still thinking at max_tokens; the route works)"


def _short(data: Any) -> str:
    return str(data)[:200]


def local_check(settings: Settings, http: Http, url: str, keys: Mapping[str, str], model_up: bool,
                report: Report) -> None:
    """A chat and a tool call through to the local model, with the first client key that may use it (keys: each
    client's)."""
    served = settings.local_model
    local = None if served is None else next(
        ((c, name) for c in settings.litellm.clients if c.name in keys for name in (DEFAULT_LOCAL, served.name)
         if name in settings.key_models(c)), None)
    if served is None:
        report.say("no local model in the model list (cloud-only), so no chat through to one")
    elif not model_up:
        report.warn(f"the local model isn't answering on :{settings.model.port}, so no chat through to it")
    elif local is None:
        report.warn("no client key may call a local model, so no chat through to it")
    else:
        client, model = local
        status, data = _chat(http, url, keys[client.name], {
            "model": model, "max_tokens": 200, "messages": [{"role": "user", "content": CHAT_PROMPT}]})
        reply = _reply_text(data) if status == 200 else ""
        if reply:
            report.good(f'chat through LiteLLM to {model}: "{reply}"')
        else:
            report.bad(f"chat through LiteLLM to {model} failed: HTTP {status} {_short(data)}")
        # Native function calling (a chat app's web search, a coding agent): tools must reach the
        # engine and come back as tool_calls
        status, data = _chat(http, url, keys[client.name], {
            "model": model, "max_tokens": 1500, "tool_choice": "auto",
            "messages": [{"role": "user", "content": "Search the web for the latest vLLM release."}],
            "tools": [{"type": "function", "function": {
                "name": "search_web", "description": "Search the web",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                               "required": ["query"]}}}]})
        try:
            call = data["choices"][0]["message"]["tool_calls"][0]["function"]
            report.good(f"tool call through LiteLLM to {model}: {call['name']} {str(call['arguments'])[:60]}")
        except (KeyError, IndexError, TypeError):
            report.bad(f"no tool call came back: HTTP {status} {_short(data)}")


def smoke_test(settings: Settings, http: Http, url: str, store: SecretStore, secrets_: Secrets,
               model_up: bool, report: Report) -> None:
    """Auth, each key's models, chat and a tool call through to the local model, each cloud model, and a refusal per
    client for a model it may not call."""
    keys: dict[str, str] = {}
    try:
        no_key = http.request("GET", f"{url}/v1/models", timeout=30).status
    except NotRunning:
        no_key = 0
    if no_key == 401:
        report.good("requests without a key are refused")
    else:
        report.bad(f"a request without a key got HTTP {no_key}, not 401")
    for client in settings.litellm.clients:
        key = store.key(client.name)
        if not key:
            report.bad(f"no key for {client.name} (modelhearth sync-keys makes it)")
            continue
        keys[client.name] = key
        answer = http.request("GET", f"{url}/key/info?key={key}", headers={"Authorization": f"Bearer {key}"},
                              timeout=30)
        try:
            have = sorted(answer.json()["info"]["models"])
        except (ValueError, KeyError, TypeError):
            have = []
        want = sorted(settings.key_models(client))
        if have == want:
            report.good(f"key {client.name} allows exactly: {', '.join(have)}")
        else:
            report.bad(f"key {client.name} allows: {', '.join(have) or 'unknown'} "
                       f"(litellm.keys.{client.name}.models: {', '.join(want)})")

    local_check(settings, http, url, keys, model_up, report)
    if not secrets_.has_cloud_key:
        report.warn("no OPENROUTER_API_KEY in litellm.env yet, so no cloud check")
        return
    cloud = sorted({m.name for m in settings.litellm.models if m.cloud})
    # Every cloud model a client may call: each has its own OpenRouter provider filters, and a filter that leaves
    # no host shows up here as "No endpoints found"
    for model in cloud:
        client_ = next((c for c in settings.litellm.clients if c.name in keys and model in c.models), None)
        if client_ is None:
            continue
        status, data = _chat(http, url, keys[client_.name], {
            "model": model, "max_tokens": 300, "messages": [{"role": "user", "content": CHAT_PROMPT}]}, timeout=180)
        reply = _reply_text(data) if status == 200 else ""
        if reply:
            report.good(f'{model} (through OpenRouter): "{reply}"')
        else:
            report.bad(f"{model} failed: HTTP {status} {_short(data)}")
    # A refusal costs nothing: one per client, for a cloud model it may not call
    for client in settings.litellm.clients:
        refused = next((m for m in cloud if m not in client.models), None)
        if refused is None or client.name not in keys:
            continue
        status, _ = _chat(http, url, keys[client.name], {
            "model": refused, "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}, timeout=60)
        if status in (400, 401, 403):
            report.good(f"key {client.name} is refused {refused} ({status})")
        else:
            report.bad(f"key {client.name} got HTTP {status} for {refused} (expected a refusal)")
