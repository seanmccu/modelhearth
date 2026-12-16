"""The local models in the model list: which are on this computer, getting one with its engine, and deleting one.
Stack.use_model switches between them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from . import _project
from ._engine import Engine, Place
from ._engines import engine_for
from ._errors import ModelhearthError, SettingsError
from ._report import Report
from ._settings import Settings
from ._types import ModelStatus

# Asks the user a yes-or-no question. None: there is nobody to ask, and no --yes
Ask = Callable[[str], bool | None]
MARGIN = 2 * 10**9          # bytes to leave free on the disk


@dataclass(frozen=True)
class Missing:
    """What of a model isn't on this computer."""

    engine: bool
    model: bool


def nobody(question: str) -> bool | None:
    return None


def gb(size: float) -> str:
    """Bytes as people read them: 34 GB, 0.4 GB."""
    value = size / 1e9
    return f"{value:.0f} GB" if value >= 10 else f"{value:.1f} GB"


class LocalModels:
    """The Stack makes one per command. free: how many bytes Docker can still store, None when it can't be told."""

    def __init__(self, settings: Settings, place: Place, free: Callable[[], int | None]) -> None:
        self._settings = settings
        self._place = place
        self._docker = place.docker
        self._free = free

    def engine(self, name: str) -> Engine:
        """A local model with its engine, as if it was in use. SettingsError when the list has no such local model."""
        local = [m.name for m in self._settings.litellm.models if not m.cloud]
        if name not in local:
            raise SettingsError([f"{name} isn't a local model in {self._settings.litellm.models_file} "
                                 f"({'it has ' + ', '.join(local) if local else 'it has none'})"])
        engine = engine_for(replace(self._settings, model=replace(self._settings.model, use=name)))
        assert engine is not None
        return engine

    def _engines(self) -> list[Engine]:
        return [self.engine(m.name) for m in self._settings.litellm.models if not m.cloud]

    def status(self) -> list[ModelStatus]:
        """Every local model in the list. Whether it's here is None when Docker doesn't answer."""
        up = self._docker.run(["info", "--format", "{{.ServerVersion}}"], check=False, timeout=60).ok
        found = []
        for engine in self._engines():
            m = engine.model
            found.append(ModelStatus(m.name, m.title, engine.title, m.context, m == self._settings.local_model,
                                     self._model_here(engine) if up else None,
                                     engine.installed(self._docker) if up else None))
        return found

    # What is here

    def _viewer(self, engine: Engine) -> str | None:
        """An image on this computer to look into the models volume with, or None: then there's nothing in it, or
        nothing that can tell."""
        if self._docker.inspect("volume", _project.volume(_project.MODEL_VOLUME)) is None:
            return None
        images = (engine.image, self._settings.litellm.postgres_image.pinned)
        return next((image for image in images if self._docker.inspect("image", image) is not None), None)

    def _model_here(self, engine: Engine) -> bool:
        viewer = self._viewer(engine)
        return viewer is not None and engine.downloaded(self._place, viewer)

    def _size(self, engine: Engine) -> int:
        """The bytes its folder holds, whole or not."""
        viewer = self._viewer(engine)
        if viewer is None:
            return 0
        done = self._docker.run(["run", "--rm", "-v", f"{_project.volume(_project.MODEL_VOLUME)}:/models:ro",
                                 "--entrypoint", "du", viewer, "-sb", f"/models/{engine.folder}"], check=False,
                                timeout=600)
        first = done.stdout.split()[:1]
        return int(first[0]) if done.ok and first and first[0].isdigit() else 0

    def ready(self, engine: Engine, r: Report) -> bool:
        """Whether the model could start now: this computer can run it, and everything it needs is here."""
        name = engine.model.name
        r.section(f"Checking {engine.runs}")
        if not engine.check_card(self._place.card(), r):
            return False
        if not engine.installed(self._docker) or not self._model_here(engine):
            r.bad(f"{name} isn't on this computer yet: modelhearth model download {name}")
            return False
        try:
            engine.check_files(self._docker)
        except ModelhearthError as e:
            r.bad(str(e))
            return False
        r.good("it's on this computer")
        return True

    # Getting one

    def missing(self, engine: Engine) -> Missing:
        return Missing(not engine.installed(self._docker), not self._model_here(engine))

    def download(self, engine: Engine, ask: Ask, r: Report) -> bool:
        """Puts the model and its engine on this computer, and returns whether they are there now. First the checks,
        then the questions, one for the engine and one for the model, then the downloads: after the last question
        nothing needs the user. With nobody to ask, a model whose engine is here is downloaded."""
        name, title = engine.model.name, engine.title
        r.section(f"Checking {engine.runs}")
        if not engine.check_card(self._place.card(), r):
            return False
        missing = self.missing(engine)
        if missing.engine or missing.model:
            answer = self.agreed(engine, missing, ask, r)
            if answer is None and missing.engine:
                r.bad(f"{name} runs on {title}, which isn't on this computer yet (about {engine.download_gb} GB): add "
                      "--yes to download both")
            elif answer is False and r.ok:
                r.bad("nothing downloaded" + (f": {name} can't run without {title}" if missing.engine else ""))
            if not r.ok:
                return False
        return self.fetch(engine, r)

    def agreed(self, engine: Engine, missing: Missing, ask: Ask, r: Report) -> bool | None:
        """Checks the model at its source and the disk space, then asks for what's missing. None: nobody to ask.
        Without enough space it reports that, and asks nothing."""
        name, title = engine.model.name, engine.title
        size = engine.model_size(self._place) if missing.model else 0
        here = min(self._size(engine), size) if missing.model else 0
        need = size - here + (engine.disk_gb * 10**9 if missing.engine else 0)
        free = self._free()
        if free is None:
            r.warn(f"can't tell how much disk space is free: this needs {gb(need)}")
        elif free < need + MARGIN:
            r.bad(f"not enough disk space: this needs {gb(need)}, and {gb(free)} is free where Docker keeps its data")
            return False
        else:
            r.good(f"needs {gb(need)} of disk space, {gb(free)} is free")
        if missing.engine:
            answer = ask(f"{name} runs on {title}, which isn't on this computer yet. Download {title} (about "
                         f"{engine.download_gb} GB, {engine.disk_gb} GB on disk)?")
            if not answer:
                return answer
        if not missing.model:
            return True
        what = f"the rest of {engine.model.title} ({gb(size - here)} of {gb(size)})" if here else \
            f"{engine.model.title} ({gb(size)})"
        return ask(f"Download {what}?")

    def fetch(self, engine: Engine, r: Report) -> bool:
        """Gets what's missing and checks what's there, without a question."""
        if not engine.setup_image(self._place, r):
            return False
        engine.setup_files(self._place, r)
        return r.ok

    # Deleting one

    def remove(self, engine: Engine, running: str, ask: Ask, r: Report) -> None:
        """Deletes a model's files. Its entry in the list and its engine stay. running: what the local model's
        container runs now, as its label says it, or ""."""
        name = engine.model.name
        same = [other for other in self._engines() if other.folder == engine.folder]
        used = next((o for o in same if o.model == self._settings.local_model), None)
        if used is not None:
            shared = "" if used.model.name == name else f", which has the same files as {name},"
            raise SettingsError([f"{used.model.name}{shared} is the model in use: switch to another one first "
                                 "(modelhearth model use)"])
        if any(o.runs == running for o in same):
            raise SettingsError([f"{running} is running: stop it first (modelhearth stop model)"])
        r.section(f"Deleting {name}")
        size = self._size(engine)
        if not size:
            r.good("its files aren't on this computer")
            return
        others = [o.model.name for o in same if o.model.name != name]
        also = f" {' and '.join(others)} {'uses' if len(others) == 1 else 'use'} the same files." if others else ""
        answer = ask(f"Delete {engine.model.title}'s files ({gb(size)})?{also} It can be downloaded again.")
        if answer is None:
            r.bad(f"this deletes {gb(size)}: add --yes to do it without a question")
            return
        if not answer:
            r.bad("nothing deleted")
            return
        viewer = self._viewer(engine)
        assert viewer is not None
        self._docker.run(["run", "--rm", "-v", f"{_project.volume(_project.MODEL_VOLUME)}:/models", "--entrypoint",
                          "rm", viewer, "-rf", f"/models/{engine.folder}"], timeout=600)
        engine.forget(self._place)
        r.good(f"deleted {gb(size)}. To get it again: modelhearth model download {name}")
