"""What runs the local model. An Engine says what to run, how to read its log and what setup has to fetch for it;
_server.py runs it in Docker. _engines.py picks the one the model in use needs.

Nothing here assumes Docker except service() and setup's Place, so an engine that runs on the computer itself can
come with a server class of its own.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

from ._card import Card, this_card
from ._docker import Docker
from ._errors import ModelhearthError, NotRunning
from ._http import Http
from ._models import GatewayModel
from ._report import Report
from ._runner import Runner
from ._settings import Settings


class Client:
    """An engine's OpenAI-style HTTP API on this computer."""

    def __init__(self, http: Http, port: int, api_key: str | None, title: str) -> None:
        self.http = http
        self.base = f"http://localhost:{port}"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.title = title

    def healthy(self) -> bool:
        """Whether it answers and has its model loaded."""
        try:
            answer = self.http.request("GET", f"{self.base}/health", timeout=5)
        except NotRunning:
            return False
        try:
            body = answer.json()
        except ValueError:
            body = None       # vLLM's is empty
        # Basalt answers "ok" for a moment after it couldn't load its model, with loaded = false
        return answer.ok and not (isinstance(body, dict) and body.get("loaded") is False)

    def models(self) -> list[str]:
        """The names it serves its model under. NotRunning or ValueError when it doesn't say."""
        r = self.http.request("GET", f"{self.base}/v1/models", headers=self.headers, timeout=10)
        return [str(m.get("id")) for m in r.json().get("data", [])] if r.ok else []

    def chat(self, model: str, text: str, max_tokens: int, *, timeout: float = 600) -> tuple[int, int, str, float]:
        """(prompt tokens, completion tokens, the reply, seconds)."""
        t = time.perf_counter()
        r = self.http.request("POST", f"{self.base}/v1/chat/completions", headers=self.headers, timeout=timeout,
                              json={"model": model, "max_tokens": max_tokens, "temperature": 0.7,
                                    "messages": [{"role": "user", "content": text}]})
        seconds = time.perf_counter() - t
        if not r.ok:
            raise ModelhearthError(f"{self.title} answered HTTP {r.status}: {r.text[:200]}")
        body = r.json()
        msg = body["choices"][0]["message"]
        reply = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
        return body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"], reply, seconds


class Milestones(Protocol):
    """Turns an engine's startup log into milestone lines and a current phase."""

    phase: str     # what it is doing now, for the status line
    last: str      # the last log line, cleaned

    def feed(self, line: str) -> list[str]:
        """One log line; returns the lines worth showing ("!! ..." for a problem)."""
        ...


class Watch(ABC):
    """The live activity view (modelhearth logs model --activity)."""

    answering = True    # False after a poll the engine didn't answer: the caller then checks that it still runs

    @abstractmethod
    def begin(self, now: float) -> list[str] | None:
        """The view's first lines, or None while the engine isn't answering yet."""

    @abstractmethod
    def poll(self, log: list[str], now: float) -> list[str]:
        """What happened since the last poll; log: the new log lines."""


@dataclass(frozen=True)
class Place:
    """Where an engine's files go: this computer's Docker and modelhearth's home folder."""

    docker: Docker
    runner: Runner
    http: Http
    data_dir: Path
    in_wsl: bool         # Docker Engine in WSL, on Windows

    def card(self) -> Card | None:
        return this_card(self.runner, self.docker.platform)


class Engine(ABC):
    """One local model with the engine that runs it, from the settings."""

    name: ClassVar[str]          # in the model list, like vllm
    title: ClassVar[str]         # in messages, like vLLM
    start_time: ClassVar[str]    # how long a start takes, like "~3 min"
    pin: ClassVar[str]           # the setting that pins its image, like vllm.image
    download_gb: ClassVar[int]   # about what getting its image downloads
    disk_gb: ClassVar[int]       # about what its image takes on disk
    fits_itself: ClassVar[bool] = False     # it puts what fits in the card's free memory there, and the rest in RAM

    def __init__(self, settings: Settings, model: GatewayModel) -> None:
        self.settings = settings
        self.model = model

    # What runs

    @property
    def runs(self) -> str:
        """The model and its engine, like "local/qwen4-35b-a3b on Basalt": the container's label, and in messages.
        The engine too, since a model list can move a name to another one."""
        return f"{self.model.name} on {self.title}"

    @property
    def served_name(self) -> str:
        """The name the engine knows the model by: the one LiteLLM asks it for."""
        return self.model.served_name

    @property
    @abstractmethod
    def pinned_image(self) -> str:
        """The image the defaults pin for this engine: repo@sha256:..., or the tag of one modelhearth builds, which
        names its pins."""

    @property
    def image(self) -> str:
        """The container image it runs in: the model's own, when its entry names one."""
        return self.model.image or self.pinned_image

    @property
    def image_setting(self) -> str:
        """Where the image comes from, for messages."""
        return f"{self.model.name}'s image in the model list" if self.model.image else self.pin

    @abstractmethod
    def service(self, api_key: str | None) -> dict[str, Any]:
        """Its part of the compose service: image, command, environment and volumes. It listens on
        _project.MODEL_PORT. _compose.py adds the GPU, the loopback port and the rest, the same for every engine."""

    @abstractmethod
    def launched(self, api_key: str | None) -> str:
        """What was just started, in a line."""

    # Reading it

    def client(self, http: Http, api_key: str | None) -> Client:
        return Client(http, self.settings.model.port, api_key, self.title)

    @abstractmethod
    def milestones(self) -> Milestones:
        """A fresh reader for one startup's log."""

    @abstractmethod
    def watch(self, http: Http, api_key: str | None) -> Watch:
        """A fresh activity view."""

    def clean(self, line: str) -> str:
        """A log line without its prefixes, cut to 150 characters."""
        return line[:150]

    # Getting it ready

    @property
    @abstractmethod
    def folder(self) -> str:
        """The model's folder in the models volume."""

    @abstractmethod
    def check_card(self, card: Card | None, r: Report) -> bool:
        """Whether this card and its driver can run the engine. Reports what it found."""

    def installed(self, docker: Docker) -> bool:
        """Whether its image is on this computer."""
        return docker.inspect("image", self.image) is not None

    @abstractmethod
    def downloaded(self, place: Place, viewer: str) -> bool:
        """Whether the whole model is in its volume, which must be there. viewer: an image to look into it with."""

    @abstractmethod
    def model_size(self, place: Place) -> int:
        """The model's size in bytes, asked where it's downloaded from. ModelhearthError when it isn't there, or as
        far as that can be told ahead, when the engine can't run it."""

    def forget(self, place: Place) -> None:  # noqa: B027 - most engines keep no record
        """Deletes what modelhearth's home folder says about the model's files, after they were deleted."""

    @abstractmethod
    def check_files(self, docker: Docker) -> None:
        """ModelhearthError saying what is missing when not everything this model needs is here."""

    @abstractmethod
    def setup_image(self, place: Place, r: Report) -> bool:
        """Gets the image and checks that a container can use the GPU with it, after check_card. False when something
        failed."""

    @abstractmethod
    def setup_files(self, place: Place, r: Report) -> None:
        """Puts the model, and whatever else the engine needs, into their volumes."""

    # The benchmark report

    @abstractmethod
    def bench_settings(self) -> str:
        """The settings that decide its speed, in a line."""

    def bench_status(self, http: Http, api_key: str | None) -> tuple[dict[str, Any], list[str]]:
        """The engine's own counters after a benchmark: (the counters, lines to show)."""
        return {}, []


def gpu_in_container(docker: Docker, image: str, r: Report) -> bool:
    """Whether a container of this image sees the GPU."""
    done = docker.run(["run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi", image, "-L"], check=False,
                      timeout=600)
    if not done.ok or "GPU" not in done.stdout:
        r.bad(f"containers can't see the GPU: {(done.stderr or done.stdout).strip()[-300:]}")
        return False
    r.good(done.stdout.strip().splitlines()[0])
    return True


def no_card(needs: str, r: Report) -> None:
    r.bad(f"no NVIDIA card found (nvidia-smi doesn't answer), and {needs}. If this computer has one, install its "
          "NVIDIA driver first")
