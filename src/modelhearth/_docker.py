"""Docker, wherever it runs: natively (Linux, a Mac, Docker Desktop on Windows) or as Docker Engine inside a WSL
distro ([docker] mode is auto, native or wsl).

Compose files never name a host path (named volumes, inline configs), so the same file works on every engine.
They are sent on stdin (`docker compose -f -`), so nothing with secrets is written to disk.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ._errors import CommandFailed, NotRunning, SettingsError
from ._report import Report
from ._runner import Completed, Runner
from ._settings import DockerSettings

Mode = Literal["native", "wsl"]
# What the WSL keep-alive is called inside the distro, so it can be found and stopped
WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
KEEP_ALIVE = "modelhearth-keep-wsl-up"


def spawn_detached(args: Sequence[str]) -> None:
    """Starts a program that outlives this one, with no window (Windows) and no terminal."""
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        try:   # out of the terminal's job too, if it allows that, so closing the terminal doesn't end it
            subprocess.Popen(list(args), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
            return
        except OSError:
            pass
    subprocess.Popen(list(args), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=flags, start_new_session=sys.platform != "win32")


@dataclass(frozen=True)
class Container:
    """One container of a compose project, from `docker compose ps`."""

    id: str
    service: str
    state: str        # running, exited, created, ...
    health: str       # healthy, starting, unhealthy, or "" without a health check


class Docker:
    """Runs docker in the engine settings.docker picks. With mode auto: native when a `docker` on this computer
    answers, else (Windows only) Docker Engine in settings.docker.wsl_distro."""

    def __init__(self, runner: Runner, settings: DockerSettings, *, platform: str = sys.platform,
                 which: Callable[[str], str | None] = shutil.which, cwd: Path | None = None,
                 spawn: Callable[[Sequence[str]], None] = spawn_detached) -> None:
        self._runner = runner
        self._settings = settings
        self._platform = platform
        self._which = which
        self._cwd = cwd
        self._spawn = spawn
        self._mode: Mode | None = None

    @property
    def distro(self) -> str:
        return self._settings.wsl_distro

    @property
    def platform(self) -> str:
        """This computer's system, as sys.platform names it (win32, linux, darwin)."""
        return self._platform

    @property
    def mode(self) -> Mode:
        """native or wsl, decided on first use."""
        if self._mode is None:
            self._mode = self._decide()
        return self._mode

    def _decide(self) -> Mode:
        wanted = self._settings.mode
        if wanted == "wsl" and self._platform != "win32":
            raise SettingsError(["docker.mode wsl is for Windows only; use auto or native"])
        if wanted != "auto":
            return wanted
        if self._platform != "win32":
            return "native"
        if self._which("docker") and self._runner.run(["docker", "info"], check=False, timeout=60).ok:
            return "native"
        return "wsl"

    def argv(self, args: Sequence[str]) -> list[str]:
        """The command line that runs `docker ARGS` in the chosen engine."""
        if self.mode == "wsl":
            return ["wsl.exe", "-d", self.distro, "--exec", "docker", *args]
        return ["docker", *args]

    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = 300) -> Completed:
        return self._runner.run(self.argv(args), input=input, check=check, timeout=timeout, cwd=self._cwd)

    def in_wsl(self, args: Sequence[str], *, check: bool = True, timeout: float | None = 120) -> Completed:
        """Runs a program in the WSL distro (Windows only)."""
        if self._platform != "win32":
            raise SettingsError(["WSL is only on Windows"])
        return self._runner.run(["wsl.exe", "-d", self.distro, "--exec", *args], check=check, timeout=timeout)

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        """Runs docker with this terminal attached (input, when given, is its stdin). Returns the exit code."""
        return self._runner.interactive(self.argv(args), input=input)

    def build(self, tag: str, dockerfile: str, build_args: Mapping[str, str]) -> int:
        """Builds an image from a Dockerfile's text, sent on stdin with no build context, with docker's progress on
        this terminal. Returns the exit code."""
        given = [part for name, value in build_args.items() for part in ("--build-arg", f"{name}={value}")]
        return self._runner.interactive(self.argv(["build", "--tag", tag, *given, "-"]), input=dockerfile)

    def on_host(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
                timeout: float | None = 120) -> Completed:
        """Runs a program where Docker runs: in the WSL distro, or on this computer."""
        if self.mode == "wsl":
            return self._runner.run(["wsl.exe", "-d", self.distro, "--exec", *args], input=input, check=check,
                                    timeout=timeout)
        return self._runner.run(list(args), input=input, check=check, timeout=timeout)

    def on_host_interactive(self, args: Sequence[str]) -> int:
        """on_host with the terminal attached (sudo asks for a password there). Returns the exit code."""
        if self.mode == "wsl":
            return self._runner.interactive(["wsl.exe", "-d", self.distro, "--exec", *args])
        return self._runner.interactive(list(args))

    def gpu_query(self, fields: str) -> list[str] | None:
        """nvidia-smi's CSV values for the first GPU (where Docker runs), or None without one."""
        query = [f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
        try:
            # wsl.exe --exec skips the login shell that puts /usr/lib/wsl/lib, where WSL mounts it, on PATH
            done = self.in_wsl([WSL_NVIDIA_SMI, *query], check=False, timeout=30) if self.mode == "wsl" else \
                self._runner.run(["nvidia-smi", *query], check=False, timeout=30)
        except (OSError, CommandFailed):
            return None
        lines = done.stdout.strip().splitlines()
        return [v.strip() for v in lines[0].split(",")] if done.ok and lines else None

    def memory_used_gib(self) -> float | None:
        """RAM in use where Docker runs (the WSL VM, or this Linux computer), or None where it can't tell."""
        try:
            if self.mode == "wsl":
                text = self.in_wsl(["cat", "/proc/meminfo"], check=False, timeout=30).stdout
            elif self._platform.startswith("linux"):
                text = Path("/proc/meminfo").read_text(encoding="utf-8")
            else:
                return None
        except (OSError, CommandFailed):
            return None
        kb = {line.split(":")[0]: int(line.split()[1]) for line in text.splitlines() if len(line.split()) >= 2
              and line.split()[1].isdigit()}
        if "MemTotal" not in kb or "MemAvailable" not in kb:
            return None
        return (kb["MemTotal"] - kb["MemAvailable"]) / 1048576

    def keep_wsl_up(self) -> bool:
        """WSL shuts its distro down a while after its last session ends, which stops Docker and the stack (vllm.ps1
        kept a window open for that). This starts a hidden session that sleeps until let_wsl_sleep. Returns whether
        it started one (False: one is running already, or Docker isn't in WSL)."""
        if self.mode != "wsl":
            return False
        if self.in_wsl(["pgrep", "-f", KEEP_ALIVE], check=False, timeout=30).ok:
            return False
        self._spawn(["wsl.exe", "-d", self.distro, "--exec", "bash", "-c", f"exec -a {KEEP_ALIVE} sleep infinity"])
        return True

    def let_wsl_sleep(self) -> None:
        """Ends keep_wsl_up's session, so WSL can shut down once nothing else uses it."""
        if self.mode == "wsl":
            self.in_wsl(["pkill", "-f", KEEP_ALIVE], check=False, timeout=30)

    def host_path(self, path: Path) -> str:
        """A folder on this computer as Docker's bind mounts see it: through wslpath for Docker in WSL
        (C:\\x becomes /mnt/c/x)."""
        if self.mode != "wsl":
            return str(path)
        return self.in_wsl(["wslpath", "-a", str(path).replace("\\", "/")]).stdout.strip()

    def create_volume(self, project: str, name: str) -> str:
        """Makes a compose project's named volume ahead of compose (labelled as compose would), to fill it.
        Returns Docker's name for it."""
        full = f"{project}_{name}"
        if self.inspect("volume", full) is None:
            self.run(["volume", "create", "--label", f"com.docker.compose.project={project}",
                      "--label", f"com.docker.compose.volume={name}", full], timeout=60)
        return full

    def check(self, sleep: Callable[[float], None], *, tries: int = 60) -> None:
        """Waits until the engine answers (WSL starts Docker with the distro). NotRunning when it doesn't."""
        last: Completed | None = None
        for i in range(tries):
            last = self.run(["info", "--format", "{{.ServerVersion}}"], check=False, timeout=60)
            if last.ok:
                break
            if i + 1 < tries:
                sleep(2)
        if last is None or not last.ok:
            where = f"in WSL ({self.distro})" if self.mode == "wsl" else "on this computer"
            said = (last.stderr or last.stdout).strip()[-300:] if last else ""
            raise NotRunning(f"Docker is not running {where}: {said}")
        if not self.run(["compose", "version"], check=False, timeout=60).ok:
            raise NotRunning("the docker compose plugin is missing "
                             "(in WSL: sudo apt-get install -y docker-compose-plugin)")

    def compose(self, project: str, file_text: str) -> Compose:
        return Compose(self, project, file_text)

    def inspect(self, kind: Literal["container", "image", "volume"], name: str) -> dict[str, Any] | None:
        """docker <kind> inspect NAME as a dict, or None when there is no such thing."""
        done = self.run([kind, "inspect", name], check=False, timeout=60)
        if not done.ok:
            return None
        try:
            data = json.loads(done.stdout)
        except ValueError:
            return None
        return data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else None


class Compose:
    """One compose project, its file passed on stdin to every call."""

    def __init__(self, docker: Docker, project: str, file_text: str) -> None:
        self.docker = docker
        self.project = project
        self._file = file_text

    def args(self, args: Sequence[str]) -> list[str]:
        return ["compose", "-p", self.project, "-f", "-", *args]

    def run(self, args: Sequence[str], *, check: bool = True, timeout: float | None = 600) -> Completed:
        return self.docker.run(self.args(args), input=self._file, check=check, timeout=timeout)

    def up(self, services: Sequence[str] = (), *, recreate: bool = False) -> None:
        args = ["up", "-d", "--quiet-pull"]
        if recreate:
            args.append("--force-recreate")
        self.run([*args, *services])

    def stop(self, services: Sequence[str]) -> None:
        """Stops these services; their containers and the volumes (the data) stay."""
        self.run(["stop", *services])

    def containers(self) -> list[Container]:
        done = self.run(["ps", "--all", "--format", "json"], check=False, timeout=60)
        if not done.ok:
            raise CommandFailed(self.docker.argv(self.args(["ps"])), done.returncode, done.stderr or done.stdout)
        return parse_ps(done.stdout)

    def container(self, service: str) -> Container | None:
        return next((c for c in self.containers() if c.service == service), None)

    def logs(self, service: str, *, tail: int, follow: bool) -> list[str] | int:
        """The last lines of a service's log; with follow, prints it on this terminal until Ctrl+C and returns the
        exit code (the file goes on stdin, which a following log doesn't need, so no file is passed)."""
        if follow:
            return self.docker.interactive(["compose", "-p", self.project, "logs", "--tail", str(tail), "--follow",
                                            service])
        done = self.run(["logs", "--no-color", "--tail", str(tail), service], timeout=120)
        return (done.stdout + done.stderr).splitlines()


def repo_digest(image: str) -> str:
    """An image by digest as Docker lists it: without a tag and without Docker Hub's own name. One by tag stays."""
    name, at, digest = image.partition("@")
    if not at:
        return image
    name = name.removeprefix("docker.io/").removeprefix("library/")
    return f"{re.sub(r':[^/:]*$', '', name)}@{digest}"


def check_image(compose: Compose, service: str, pinned: str, setting: str, r: Report) -> None:
    """The running container must use exactly the pinned image: that digest, or the tag of one built here."""
    c = compose.container(service)
    container = compose.docker.inspect("container", c.id) if c else None
    image = compose.docker.inspect("image", str(container.get("Image", ""))) if container else None
    if image is None:
        r.bad(f"no {service} container")
    elif repo_digest(pinned) in {repo_digest(name) for name in (*(image.get("RepoDigests") or []),
                                                                *(image.get("RepoTags") or []))}:
        r.good(f"running the pinned image {pinned.rpartition('@')[2]}")
    else:
        r.bad(f"the running {service} image doesn't match {setting} in the defaults (modelhearth restart {service})")


def parse_ps(output: str) -> list[Container]:
    """`docker compose ps --format json`: one JSON object per line (Compose 2.21+) or one array (older)."""
    text = output.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        items = data if isinstance(data, list) else [data]
    except ValueError:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [Container(str(c.get("ID", "")), str(c.get("Service", "")), str(c.get("State", "")).lower(),
                      str(c.get("Health", "")).lower()) for c in items if isinstance(c, dict)]
