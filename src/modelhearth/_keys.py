"""The key commands. A key is what an app, a device, a person or a script gets to use the models: a [keys.<name>] table
in the user's config.toml says which ones and the budget, LiteLLM makes and checks the key, and the key itself is kept
in litellm/keys in the home folder."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from . import _userconfig
from ._errors import ModelhearthError, NotRunning, SettingsError
from ._gateway import Gateway
from ._litellm import SecretStore
from ._models import ANY_LOCAL, DEFAULT_LOCAL
from ._report import Report
from ._settings import KEY_NAME, ClientKey, Settings
from ._types import KeyStatus, NewKey

DEFAULT_BUDGET = 10.0    # USD a month, for key add without --budget


def unknown(settings: Settings, name: str) -> str:
    """The message for a key name the settings don't have."""
    names = ", ".join(k.name for k in settings.keys)
    return (f"there is no key named '{name}' ({f'your keys: {names}' if names else 'you have none'}): "
            f"modelhearth key add {name if re.fullmatch(KEY_NAME, name) else 'NAME'} makes one")


class Keys:
    """config: the user's config.toml, which may not be there yet. local: this stack runs a local model."""

    def __init__(self, settings: Settings, config: Path, store: SecretStore, gateway: Gateway, *, local: bool) -> None:
        self._settings = settings
        self._config = config
        self._store = store
        self._gateway = gateway
        self._local = local

    def _known(self, name: str) -> ClientKey:
        client = self._settings.key(name)
        if client is None:
            raise SettingsError([unknown(self._settings, name)])
        return client

    def show(self, name: str) -> str:
        """The key itself."""
        self._known(name)
        key = self._store.key(name)
        if key is None:
            raise NotRunning(f"no key for {name} yet: modelhearth start makes it")
        return key

    def status(self) -> list[KeyStatus]:
        """Every key in the settings, with what it has spent when LiteLLM runs, and the ones left behind."""
        try:
            admin = self._gateway.admin()
        except NotRunning:
            admin = None
        found = []
        for client in self._settings.keys:
            key = self._store.key(client.name)
            spent = admin.info(key).get("spend") if admin and key else None
            found.append(KeyStatus(client.name, self._settings.key_models(client), client.budget, key is not None,
                                   float(spent) if isinstance(spent, (int, float)) else None))
        return found + [KeyStatus(name, (), None, True, None) for name in self._store.left_behind(self._settings)]

    def add(self, name: str, models: Sequence[str], budget: float, r: Report) -> NewKey:
        """Makes a key and saves its table in the user's config.toml. Everything that can be wrong is checked before
        LiteLLM makes the key."""
        if not re.fullmatch(KEY_NAME, name):
            raise SettingsError([f"'{name}' can't be a key name (a-z, 0-9, _ and -)"])
        if self._settings.key(name) is not None:
            raise SettingsError([f"there is a key named {name} already: modelhearth key show {name} prints it. To "
                                 f"change its models or budget, edit [keys.{name}] in your config.toml, then run "
                                 "modelhearth start litellm"])
        client = ClientKey(name, budget, self._models(models))
        _userconfig.check_list(self._config, self._settings.litellm.models_file, "modelhearth key add")
        changed = _userconfig.with_table(self._config, f"keys.{name}", {
            "budget": int(budget) if budget.is_integer() else budget, "models": list(client.models)})
        admin = self._gateway.admin()
        if self._store.key(name) is not None:
            raise SettingsError([f"an earlier key named {name} still works, though config.toml doesn't have it any "
                                 f"more: run modelhearth key remove {name} first, or pick another name"])
        key = admin.generate(client, self._settings.key_models(client))
        self._store.store_key(name, key)
        r.good(f"made the key (${budget:g} a month)")
        changed.save()
        r.good(f"saved [keys.{name}] in {self._config}")
        return self._new(client, key)

    def _models(self, names: Sequence[str]) -> tuple[str, ...]:
        """The names asked for, checked against the model list; none: the local model, else every cloud model."""
        path = self._settings.litellm.models_file
        local = [m.name for m in self._settings.litellm.models if not m.cloud]
        cloud = [m.name for m in self._settings.litellm.models if m.cloud]
        if not names:
            chosen = [DEFAULT_LOCAL] if self._local else cloud
            if not chosen:
                raise SettingsError([f"this computer runs no local model, and {path} has no cloud model either, so "
                                     "there is nothing for a key to use yet"])
            return tuple(chosen)
        known = [*([DEFAULT_LOCAL, ANY_LOCAL] if local else []), *local, *cloud]
        wrong = [name for name in names if name not in known]
        if wrong:
            raise SettingsError([f"there is no model named {name} in {path} (it has {', '.join(known) or 'none'})"
                                 for name in wrong])
        return tuple(dict.fromkeys(names))

    def rotate(self, name: str, r: Report) -> NewKey:
        """Revokes the key and makes a new one with the same models and budget."""
        client = self._known(name)
        admin = self._gateway.admin()
        admin.delete(name)
        self._store.forget_key(name)
        r.good("revoked the old key")
        try:
            key = admin.generate(client, self._settings.key_models(client))
            self._store.store_key(name, key)
        except ModelhearthError as e:
            raise ModelhearthError(f"the old key is revoked, but there is no new one yet ({e}). "
                                   f"Try again: modelhearth key rotate {name}") from e
        r.good(f"made a new one (${client.budget:g} a month, nothing spent yet)")
        return self._new(client, key)

    def remove(self, name: str, r: Report) -> None:
        """Revokes the key and takes its table out of config.toml. LiteLLM has to run: the key would go on working
        otherwise."""
        there = self._settings.key(name) is not None
        if not there and (not re.fullmatch(KEY_NAME, name) or self._store.key(name) is None):
            raise SettingsError([unknown(self._settings, name)])
        changed = _userconfig.without_table(self._config, f"keys.{name}") if there else None
        self._gateway.admin().delete(name)
        self._store.forget_key(name)
        r.good("revoked the key")
        if changed is not None:
            changed.save()
            r.good(f"took [keys.{name}] out of {self._config}")

    def _new(self, client: ClientKey, key: str) -> NewKey:
        return NewKey(client.name, key, f"{self._gateway.url}/v1", self._settings.key_models(client))
