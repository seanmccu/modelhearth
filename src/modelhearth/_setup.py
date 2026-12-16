"""modelhearth setup: what this computer needs for the stack, checked and installed in order. Safe to
run again: each step checks first, and it stops with a clear message where you have to act.

First the card: nothing is installed for a local model this computer can't run. Then, on Windows, .wslconfig and the
WSL distro, and there or on Linux Docker Engine and the NVIDIA Container Toolkit. Then LiteLLM's images, and the local
model with its engine, after asking. On a Mac, or with no local model in the model list (a cloud-only stack): Docker and
LiteLLM's images.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ._card import this_card
from ._docker import Docker
from ._engine import Engine
from ._engines import engine_for
from ._errors import CommandFailed, ModelhearthError, NotRunning
from ._local import Ask, LocalModels
from ._project import payload
from ._report import Report
from ._runner import Runner
from ._settings import Part, Settings

MIN_RAM_GIB = 48          # the expert cache pins ~17 GiB, and Windows caps pinned memory near half of RAM
_TAILSCALE_WINDOWS = Path(r"C:\Program Files\Tailscale\tailscale.exe")

# What the Linux side has, one name=value per line (sh, sent on stdin)
STATE_SCRIPT = """echo systemd=$(ps -p 1 -o comm= 2>/dev/null)
echo user=$(id -un)
if command -v docker >/dev/null; then echo docker=yes; else echo docker=no; fi
if id -nG $(id -un) | tr ' ' '\\n' | grep -qx docker; then echo group=yes; else echo group=no; fi
if dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then echo toolkit=yes; else echo toolkit=no; fi
if command -v git >/dev/null; then echo git=yes; else echo git=no; fi
"""


def total_ram_gib() -> float | None:
    """This computer's RAM, or None where it can't tell."""
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                        ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.total) / 2**30
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


@dataclass(frozen=True)
class Host:
    """What the Linux side (the WSL distro, or this Linux computer) has, from STATE_SCRIPT."""

    systemd: bool
    user: str
    docker: bool
    group: bool
    toolkit: bool
    git: bool

    @classmethod
    def parse(cls, text: str) -> Host:
        v = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        return cls(systemd=v.get("systemd", "").strip() == "systemd", user=v.get("user", "").strip(),
                   docker=v.get("docker") == "yes", group=v.get("group") == "yes",
                   toolkit=v.get("toolkit") == "yes", git=v.get("git") == "yes")


class Setup:
    """One run of modelhearth setup. Stack.setup makes it with the Stack's runner, Docker and folders."""

    def __init__(self, settings: Settings, runner: Runner, docker: Docker, local: LocalModels, *, home: Path,
                 which: Callable[[str], str | None], ram: Callable[[], float | None],
                 sleep: Callable[[float], None]) -> None:
        self._settings = settings
        self._runner = runner
        self._docker = docker
        self._local = local
        self._home = home
        self._which = which
        self._ram = ram
        self._sleep = sleep

    @property
    def _windows(self) -> bool:
        return self._docker.platform == "win32"

    @property
    def _in_wsl(self) -> bool:
        return self._windows and self._docker.mode == "wsl"

    def run(self, r: Report, ask: Ask, *, skip_model: bool) -> tuple[Part, ...]:
        """Returns the parts that can start now."""
        engine = self._this_computer(r)
        if not r.ok:
            return ()
        if self._in_wsl and not (self._wslconfig(r, ask) and self._distro(r)):
            return ()
        if self._docker.platform.startswith("linux") or self._in_wsl:
            if not self._linux_side(r, engine is not None, ask):
                return ()
        if not self._docker_answers(r):
            return ()
        # The questions come before LiteLLM's images, so the user can leave once they are answered
        wanted = engine is not None and self._wanted(engine, r, ask, skip_model)
        if not self._images(r):
            return ()
        if wanted and engine is not None and not self._local.fetch(engine, r):
            return ()
        return self._next(engine, wanted, r) if r.ok else ()

    def _wanted(self, engine: Engine, r: Report, ask: Ask, skip_model: bool) -> bool:
        """Whether to get the local model and its engine now. Nothing here keeps the rest from being set up."""
        name = engine.model.name
        missing = self._local.missing(engine)
        if not missing.engine and not missing.model:
            return True
        r.section(f"The local model, {engine.runs}")
        later = f"To get it later: modelhearth model download {name}"
        if skip_model:
            r.good(f"left out (--skip-model). {later}")
            return False
        try:
            answer = self._local.agreed(engine, missing, ask, r)
        except ModelhearthError as e:
            r.bad(str(e))
            return False
        if answer is None:
            r.bad(f"{name} isn't on this computer: add --yes to download it, or --skip-model to leave it out")
        elif answer is False and r.ok:
            r.say(f"not downloaded. {later}")
        return bool(answer)

    def _next(self, engine: Engine | None, model_here: bool, r: Report) -> tuple[Part, ...]:
        r.section("Done")
        if engine is None or model_here:
            r.good("next: modelhearth start")
            return (Part.LITELLM,) if engine is None else tuple(Part)
        if any(m.cloud for m in self._settings.litellm.models):
            r.good("next: modelhearth start litellm, for the cloud models")
            return (Part.LITELLM,)
        r.good(f"next: modelhearth model download {engine.model.name}, then modelhearth start")
        return ()

    # This computer

    def _this_computer(self, r: Report) -> Engine | None:
        """The checks before anything is installed. Returns the local model's engine, None for a stack without one.
        A local model this computer can't run is a failure: setting up the rest would leave a stack with no model."""
        r.section("This computer")
        engine = engine_for(self._settings)
        if engine is None:
            r.good(f"no local model in the model list ({self._settings.litellm.models_file}): no GPU needed, setting "
                   "up LiteLLM only")
            return None
        if self._docker.platform == "darwin":
            r.warn("a Mac has no NVIDIA GPU, so it can't run the local model: setting up LiteLLM "
                   "only, for cloud models (modelhearth start leaves the model out here)")
            return None
        if not engine.check_card(this_card(self._runner, self._docker.platform), r):
            r.say("For cloud models only, on any computer: modelhearth setup --models cloud")
            return None
        ram = self._ram()
        if ram is not None:
            if ram < MIN_RAM_GIB - 1:
                r.warn(f"{ram:.0f} GB RAM: the expert cache pins ~17 GiB" + (
                    ", and Windows caps pinned memory near half of RAM" if self._windows else "")
                    + f" ({MIN_RAM_GIB} GB recommended)")
            else:
                r.good(f"{ram:.0f} GB RAM")
        if self._which("tailscale") or (self._windows and _TAILSCALE_WINDOWS.exists()):
            r.good("Tailscale found (modelhearth share start)")
        else:
            r.say("Tailscale isn't installed. It's optional: only modelhearth share needs it, to reach the models from "
                  "your other devices")
        return engine

    # Windows: .wslconfig and the distro

    def _restart_wsl(self, what: str, r: Report, ask: Ask, *, distro: str = "") -> bool | None:
        """Restarts WSL, or one distro, after asking when something runs there. what: what it's for, as a sentence.
        False: the user said no. None: nobody to ask."""
        done = self._runner.run(["wsl.exe", "-l", "--running", "-q"], check=False, timeout=60)
        running = _distros(done.stdout) if done.ok else []     # it fails when none runs
        if distro in running or (running and not distro):
            answer = ask(f"{what} That needs a restart of {distro or 'WSL'}, which ends everything that runs in "
                         f"{distro or ', '.join(running)} now. Restart it?")
            if not answer:
                return answer
        self._runner.run(["wsl.exe", *(["--terminate", distro] if distro else ["--shutdown"])], check=False,
                         timeout=120)
        return True

    def _wslconfig(self, r: Report, ask: Ask) -> bool:
        d = self._settings.docker
        r.section(".wslconfig (the WSL VM's memory)")
        path = self._home / ".wslconfig"
        if d.wsl_memory is None:
            r.good("wsl.memory is empty: leaving .wslconfig as it is")
            return True
        if not path.exists():
            lines = ["[wsl2]", f"memory={d.wsl_memory}"] + ([f"swap={d.wsl_swap}"] if d.wsl_swap else [])
            path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))   # CRLF on every system, as written
            r.good(f"written ({', '.join(lines[1:])})")
            restarted = self._restart_wsl("The new memory limit isn't in use yet.", r, ask)
            if restarted is None:
                r.bad("WSL has to restart for it: save what runs in it, run wsl --shutdown, then modelhearth setup "
                      "again (or add --yes)")
                return False
            if restarted:
                r.good("restarted WSL to apply it")
            else:
                r.warn("WSL uses it after its next restart (wsl --shutdown)")
            return True
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(line.replace(" ", "").lower() == f"memory={d.wsl_memory}".lower() for line in text.splitlines()):
            r.good(f"memory={d.wsl_memory} already set")
        else:
            r.warn(f"{path} doesn't set memory={d.wsl_memory} (wsl.memory): add it under [wsl2], then run "
                   "wsl --shutdown")
        return True

    def _distro(self, r: Report) -> bool:
        distro = self._docker.distro
        r.section(f"WSL distro {distro}")
        done = self._runner.run(["wsl.exe", "-l", "-q"], check=False, timeout=60)
        if distro not in _distros(done.stdout):
            r.bad(f"not installed: run wsl --install -d {distro}, create your Linux user when it asks, then run "
                  "modelhearth setup again")
            return False
        r.good("installed")
        return True

    # The Linux side: Docker Engine and the NVIDIA toolkit

    def _host(self) -> Host:
        return Host.parse(self._docker.on_host(["sh", "-s"], input=STATE_SCRIPT, check=False, timeout=120).stdout)

    def _linux_side(self, r: Report, gpu: bool, ask: Ask) -> bool:
        r.section("Docker Engine" + (" and the NVIDIA Container Toolkit" if gpu else "")
                  + (f" in {self._docker.distro}" if self._in_wsl else ""))
        for _ in range(3):
            host = self._host()
            needs = (("systemd", host.systemd or not self._in_wsl), ("git", host.git), ("Docker Engine", host.docker),
                     ("the docker group", host.group), ("the NVIDIA Container Toolkit", host.toolkit or not gpu))
            missing = [what for what, have in needs if not have]
            if not missing:
                if self._in_wsl and not self._docker_ok():
                    # The group or the service is new: a fresh WSL session picks them up
                    distro = self._docker.distro
                    if not self._restart_wsl("Docker was just installed, or you were just added to its group.", r, ask,
                                             distro=distro):
                        r.bad(f"{distro} has to restart before Docker works in it: save what runs in it, run wsl "
                              f"--terminate {distro}, then modelhearth setup again (or add --yes)")
                        return False
                    r.good(f"restarted {distro} so Docker and its group apply")
                    if not self._docker_ok(wait=True):
                        break
                r.good("Docker Engine" + (", the NVIDIA Container Toolkit" if gpu else "") + ", git")
                return True
            r.say(f"    installing {', '.join(missing)} (sudo asks for your Linux password)")
            if not self._sudo_setup(r, host, gpu):
                return False
            if not host.systemd and self._in_wsl:
                if not self._restart_wsl("systemd, which starts Docker, was just switched on.", r, ask):
                    r.bad("WSL has to restart before systemd runs in it: save what runs in it, run wsl --shutdown, "
                          "then modelhearth setup again (or add --yes)")
                    return False
                r.good("restarted WSL with systemd on")
            elif not host.group and not self._in_wsl:
                if not self._docker_ok():
                    r.bad(f"{host.user} was just added to the docker group: log out and back in (or run newgrp "
                          "docker), then run modelhearth setup again")
                    return False
        r.bad("Docker still isn't ready after installing it: see the messages above, then run modelhearth setup again")
        return False

    def _sudo_setup(self, r: Report, host: Host, gpu: bool) -> bool:
        """Runs payload/host-setup.sh as root, from a temporary file where Docker runs."""
        made = self._docker.on_host(["sh", "-c", "f=$(mktemp) && cat > $f && echo $f"], input=payload(
            "host-setup.sh"), check=False, timeout=60)
        script = made.stdout.strip()
        if not made.ok or not script.startswith("/"):
            r.bad(f"couldn't write the setup script: {(made.stderr or made.stdout).strip()[-200:]}")
            return False
        try:
            code = self._docker.on_host_interactive(
                ["sudo", "sh", script, host.user, "1" if self._in_wsl else "0", "1" if gpu else "0"])
        finally:
            self._docker.on_host(["rm", "-f", script], check=False, timeout=60)
        if code != 0:
            r.bad(f"installing stopped (exit code {code}): see its messages above, then run modelhearth setup again")
            return False
        return True

    def _docker_ok(self, *, wait: bool = False) -> bool:
        try:
            self._docker.check(self._sleep, tries=30 if wait else 1)
        except (NotRunning, CommandFailed, OSError):
            return False
        return True

    def _docker_answers(self, r: Report) -> bool:
        r.section("Docker")
        try:
            self._docker.check(self._sleep, tries=30)
        except NotRunning as e:
            hint = " (install Docker Desktop, start it, then run modelhearth setup again)" if not (
                self._docker.platform.startswith("linux") or self._in_wsl) else ""
            r.bad(f"{e}{hint}")
            return False
        where = f"in WSL ({self._docker.distro})" if self._docker.mode == "wsl" else "on this computer"
        r.good(f"Docker Engine {where}, with compose")
        return True

    # The gateway's images

    def _images(self, r: Report) -> bool:
        r.section("Images (pinned by digest in the defaults)")
        s = self._settings
        for image in (s.litellm.image, s.litellm.postgres_image):
            if self._docker.inspect("image", image.pinned) is not None:
                r.good(f"{image.repo}:{image.tag} is here")
                continue
            if self._docker.interactive(["pull", image.pinned]) != 0:
                r.bad(f"couldn't pull {image.pinned}: see Docker's message above, then run modelhearth setup again")
                return False
            r.good(f"pulled {image.repo}:{image.tag}")
        return True


def _distros(text: str) -> list[str]:
    """wsl.exe -l's list. It writes UTF-16: as UTF-8 that is each letter and a NUL."""
    return [name for n in text.replace("\0", "").splitlines() if (name := n.strip().lstrip("\ufeff").strip())]
