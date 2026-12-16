"""Runs LiteLLM and its Postgres in Docker, and makes the client keys in it. Its secrets, its API and the checks are in
_litellm.py."""

from __future__ import annotations

from collections.abc import Callable

from . import _litellm
from ._docker import Compose, check_image
from ._errors import CommandFailed, ModelhearthError, NotRunning, SettingsError
from ._http import Http, answers
from ._project import PROJECT
from ._report import Report
from ._settings import Part, Settings
from ._types import PartState, PartStatus


class Gateway:
    """LiteLLM's containers in the compose project. The Stack makes one per command."""

    def __init__(self, settings: Settings, http: Http, secrets: _litellm.SecretStore,
                 compose: Callable[[_litellm.Secrets | None], Compose], sleep: Callable[[float], None]) -> None:
        self._settings = settings
        self._http = http
        self._secrets = secrets
        self._compose = compose
        self._sleep = sleep
        self.url = f"http://localhost:{settings.litellm.port}"   # as clients on this computer reach it (/v1 for most)

    # Start and recreate

    def start(self, r: Report) -> None:
        """Starts Postgres and LiteLLM. The first start makes the secrets, and every one the missing client keys."""
        r.section(f"Secrets ({self._secrets.dir})")
        secrets = self._secrets.ensure(r)
        r.section("Starting Postgres and LiteLLM")
        compose = self._compose(secrets)
        compose.up(["db", "litellm"])
        if not self._wait(compose, r):
            return
        r.section("Client keys")
        self._apply_keys(secrets, r)
        if secrets.has_cloud_key:
            r.good("OpenRouter key present (cloud/* models)")
        else:
            r.warn(f"no OPENROUTER_API_KEY in {self._secrets.dir / 'litellm.env'}: cloud models fail until you add "
                   "it (then modelhearth restart litellm)")
        r.say(f"Endpoint: {self.url}/v1 (on this computer)   Admin UI: {self.url}/ui "
              "(log in with LITELLM_MASTER_KEY from litellm.env)")
        r.say("A client's key: modelhearth key <name>")

    def recreate(self, title: str, r: Report) -> None:
        """Recreates LiteLLM with the current settings, and applies the keys' models: local/* in them is another name
        after a change of model."""
        r.section(title)
        secrets = self._secrets.load()
        if secrets is None:
            raise NotRunning("LiteLLM is not set up yet: run modelhearth start")
        compose = self._compose(secrets)
        compose.up(["litellm"], recreate=True)
        if self._wait(compose, r):
            self._apply_keys(secrets, r)

    def _wait(self, compose: Compose, r: Report) -> bool:
        def running() -> bool:
            c = compose.container("litellm")
            return c is not None and c.state == "running"
        if not _litellm.wait_ready(self._http, self.url, running, self._sleep):
            r.bad(f"LiteLLM didn't become ready on {self.url}. Its last log lines:")
            lines = compose.logs("litellm", tail=30, follow=False)
            for line in lines if isinstance(lines, list) else []:
                r.say(f"  {line}")
            return False
        r.good(f"ready on {self.url}")
        self._check_image(compose, r)
        return True

    def _check_image(self, compose: Compose, r: Report) -> None:
        check_image(compose, "litellm", self._settings.litellm.image.pinned, "litellm.image", r)

    # What it runs

    def running(self) -> bool:
        """Whether it is set up and its container runs."""
        secrets = self._secrets.load()
        c = self._compose(secrets).container("litellm")
        return secrets is not None and c is not None and c.state == "running"

    def status(self) -> PartStatus:
        secrets = self._secrets.load()
        if secrets is None:
            return PartStatus(Part.LITELLM, "missing", self.url, "not set up (modelhearth start)")
        try:
            c = self._compose(secrets).container("litellm")
        except (CommandFailed, NotRunning) as e:
            return PartStatus(Part.LITELLM, "stopped", self.url, f"Docker isn't answering: {str(e)[:100]}")
        if c is None or c.state != "running":
            return PartStatus(Part.LITELLM, "stopped", self.url, "stopped (modelhearth start)")
        state: PartState = "running" if answers(self._http, f"{self.url}/health/liveliness") else "starting"
        return PartStatus(Part.LITELLM, state, self.url, f"compose project {PROJECT}")

    def test(self, model_up: bool, r: Report) -> None:
        """It answers, runs the pinned image, and passes _litellm.smoke_test. model_up: the local model answers."""
        r.section(f"LiteLLM on {self.url}")
        secrets = self._secrets.load()
        if secrets is None:
            r.bad("not set up yet: run modelhearth start")
            return
        if answers(self._http, f"{self.url}/health/liveliness"):
            r.good(f"the gateway answers on {self.url}")
        else:
            r.bad(f"the gateway isn't answering on {self.url} (modelhearth start)")
            return
        try:
            self._check_image(self._compose(secrets), r)
        except ModelhearthError as e:
            r.bad(str(e))
        _litellm.smoke_test(self._settings, self._http, self.url, self._secrets, secrets, model_up, r)

    def test_local_model(self, r: Report) -> None:
        """A chat and a tool call through to the local model, which answers."""
        r.section("Through LiteLLM")
        keys = {c.name: key for c in self._settings.litellm.clients if (key := self._secrets.key(c.name))}
        _litellm.local_check(self._settings, self._http, self.url, keys, True, r)

    # Keys

    def _apply_keys(self, secrets: _litellm.Secrets, r: Report) -> None:
        _litellm.ensure_keys(self._settings, self._secrets,
                             _litellm.LiteLLMAdmin(self._http, self.url, secrets.master_key), r)

    def ensure_keys(self, r: Report) -> None:
        """Makes the missing client keys and applies each key's models. Budgets apply only when a key is made."""
        r.section("Client keys")
        secrets = self._secrets.load()
        if secrets is None or not answers(self._http, f"{self.url}/health/readiness"):
            raise NotRunning("LiteLLM isn't running: modelhearth start makes the keys")
        self._apply_keys(secrets, r)

    def client_key(self, name: str) -> str:
        """One client's key (a [litellm.keys.<name>] table). NotRunning before the first start."""
        if self._settings.litellm.client(name) is None:
            names = " ".join(c.name for c in self._settings.litellm.clients) or "none"
            raise SettingsError([f"'{name}' is not a client key (litellm.keys has {names})"])
        key = self._secrets.key(name)
        if key is None:
            raise NotRunning(f"no key for {name} yet: modelhearth start (or modelhearth sync-keys) makes it")
        return key

    def set_openrouter_key(self, key: str) -> None:
        """Stores OpenRouter's API key in LiteLLM's secrets (litellm.env), for the cloud models. LiteLLM reads it
        when it starts, so a running one needs recreating. The key is never printed or logged."""
        key = key.strip().lstrip("﻿").strip()
        if not _litellm.KEY_TEXT.fullmatch(key):
            raise SettingsError(["That is not an API key (one line, 8 to 512 letters, digits and . _ ~ + / = -). "
                                 "Nothing was stored."])
        self._secrets.set_env("OPENROUTER_API_KEY", key, Report())
