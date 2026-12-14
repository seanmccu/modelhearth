"""modelhearth setup: what this computer needs for the stack, checked and installed in order, like
the PowerShell version's bootstrap.ps1 and bootstrap.sh it replaced. Safe to run again: each step checks first, and
it stops with a clear message where you have to act.

On Windows: the NVIDIA driver, .wslconfig, the WSL distro, then the Linux steps in it. On Linux: the Linux steps
(Docker Engine, the NVIDIA Container Toolkit, the images, the extension and the model). On a Mac, or without an
NVIDIA GPU: Docker and the images LiteLLM and Open WebUI need, since vLLM can't run there. With no local model in
the model list (a cloud-only stack): the same, on any computer.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from . import _compose, _litellm, _vllm
from ._docker import Docker
from ._errors import CommandFailed, NotRunning
from ._report import Report
from ._runner import Runner
from ._settings import Settings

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


def payload(name: str) -> str:
    return files("modelhearth").joinpath(f"payload/{name}").read_text(encoding="utf-8")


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


def volume_state(docker: Docker, settings: Settings) -> tuple[str, bool]:
    """The commit the extension's volume has checked out ("" for none, or without the expert cache), and whether
    the model is in its volume."""
    v = settings.vllm
    ext = _vllm.expert_cache(settings)
    model_volume, ext_volume = _compose.volume(_compose.MODEL_VOLUME), _compose.volume(_compose.EXT_VOLUME)
    if docker.inspect("volume", model_volume) is None or (ext and docker.inspect("volume", ext_volume) is None):
        return "", False
    head = f"{_vllm.ext_head_script('/ext')}; " if ext else ""
    local = settings.litellm.local_model
    folder = local.vllm.folder if local and local.vllm else ""
    script = f"{head}echo; test -s '/models/{folder}/config.json' && echo model-ok; true"
    mounts = ["-v", f"{model_volume}:/models:ro"] + (["-v", f"{ext_volume}:/ext:ro"] if ext else [])
    done = docker.run(["run", "--rm", *mounts, "--entrypoint", "sh", v.image.pinned, "-c", script], timeout=1800)
    head, _, rest = done.stdout.partition("\n")
    return head.strip(), "model-ok" in rest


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

    def __init__(self, settings: Settings, runner: Runner, docker: Docker, data_dir: Path, *, home: Path,
                 which: Callable[[str], str | None], ram: Callable[[], float | None],
                 sleep: Callable[[float], None]) -> None:
        self._settings = settings
        self._runner = runner
        self._docker = docker
        self._data_dir = data_dir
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

    def run(self, r: Report, *, skip_model: bool) -> None:
        gpu = self._this_computer(r)
        if not r.ok:
            return
        if self._in_wsl and not (self._wslconfig(r) and self._distro(r)):
            return
        if self._docker.platform.startswith("linux") or self._in_wsl:
            if not self._linux_side(r, gpu):
                return
        if not self._docker_answers(r):
            return
        ext = _vllm.expert_cache(self._settings)
        if gpu:
            # The probe checks the pinned memory the expert cache needs; without it there's nothing to probe
            if not (self._gpu_in_containers(r) and (not ext or self._probe(r))):
                return
        self._images(r, gpu)
        if gpu and r.ok:
            if ext:
                self._extension(r)
            if r.ok:
                self._model(r, skip_model)
        if r.ok:
            r.section("Done")
            skip = "" if gpu or self._settings.litellm.local_model is None or self._docker.platform == "darwin" \
                else " --skip vllm"
            r.good(f"next: modelhearth start{skip} (see README.md)")

    # This computer

    def _this_computer(self, r: Report) -> bool:
        """The checks before anything is installed. Returns whether vLLM can run here (an NVIDIA GPU)."""
        r.section("This computer")
        if self._settings.litellm.local_model is None:
            r.good(f"no local model in the model list ({self._settings.litellm.models_file}): no GPU needed, setting "
                   f"up LiteLLM and Open WebUI only")
            return False
        if self._docker.platform == "darwin":
            r.warn("a Mac has no NVIDIA GPU, so it can't run the local model (vLLM): setting up LiteLLM and Open "
                   "WebUI only, for cloud models (modelhearth start leaves vLLM out here)")
            return False
        found = self._windows_gpu() if self._windows else self._docker.gpu_query("name,driver_version,memory.total")
        if found is None:
            if self._windows:
                r.bad("nvidia-smi not found: install the NVIDIA driver (with WSL support) first")
                return False
            r.warn("no NVIDIA GPU (nvidia-smi): vLLM can't run here, setting up LiteLLM and Open WebUI only")
            return False
        r.good(f"{found[0]}, driver {found[1]}, {found[2]}")
        ram = self._ram()
        if ram is not None:
            if ram < MIN_RAM_GIB - 1:
                r.warn(f"{ram:.0f} GB RAM: the expert cache pins ~17 GiB, and Windows caps pinned memory near half "
                       f"of RAM ({MIN_RAM_GIB} GB recommended)")
            else:
                r.good(f"{ram:.0f} GB RAM")
        if self._which("tailscale") or (self._windows and _TAILSCALE_WINDOWS.exists()):
            r.good("Tailscale found (modelhearth share)")
        else:
            r.warn("Tailscale not found: only needed to share the stack on your tailnet")
        return True

    def _windows_gpu(self) -> list[str] | None:
        try:
            done = self._runner.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"], check=False, timeout=30)
        except (OSError, CommandFailed):
            return None
        lines = done.stdout.strip().splitlines()
        return [v.strip() for v in lines[0].split(",")] if done.ok and lines else None

    # Windows: .wslconfig and the distro

    def _wslconfig(self, r: Report) -> bool:
        d = self._settings.docker
        r.section(".wslconfig (the WSL VM's memory)")
        path = self._home / ".wslconfig"
        if d.wsl_memory is None:
            r.good("wsl.memory is empty: leaving .wslconfig as it is")
            return True
        if not path.exists():
            lines = ["[wsl2]", f"memory={d.wsl_memory}"] + ([f"swap={d.wsl_swap}"] if d.wsl_swap else [])
            path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))   # CRLF on every system, as written
            r.good(f"written ({', '.join(lines[1:])}); restarting WSL to apply it")
            self._runner.run(["wsl.exe", "--shutdown"], check=False, timeout=120)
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
        # wsl.exe -l writes UTF-16: as UTF-8 that is each letter and a NUL
        names = [n.strip().lstrip("\ufeff") for n in done.stdout.replace("\0", "").splitlines()]
        if distro not in names:
            r.bad(f"not installed: run wsl --install -d {distro}, create your Linux user when it asks, then run "
                  "modelhearth setup again")
            return False
        r.good("installed")
        return True

    # The Linux side: Docker Engine and the NVIDIA toolkit

    def _host(self) -> Host:
        return Host.parse(self._docker.on_host(["sh", "-s"], input=STATE_SCRIPT, check=False, timeout=120).stdout)

    def _linux_side(self, r: Report, gpu: bool) -> bool:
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
                    self._runner.run(["wsl.exe", "--terminate", self._docker.distro], check=False, timeout=120)
                    r.good(f"restarted {self._docker.distro} so Docker and its group apply")
                    if not self._docker_ok(wait=True):
                        break
                r.good("Docker Engine" + (", the NVIDIA Container Toolkit" if gpu else "") + ", git")
                return True
            r.say(f"    installing {', '.join(missing)} (sudo asks for your Linux password)")
            if not self._sudo_setup(r, host, gpu):
                return False
            if not host.systemd and self._in_wsl:
                self._runner.run(["wsl.exe", "--shutdown"], check=False, timeout=120)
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

    # GPU, probe, images

    def _gpu_in_containers(self, r: Report) -> bool:
        image = self._settings.vllm.image.pinned
        r.section("The GPU in containers (pulls the vLLM image, ~20 GB the first time)")
        if self._docker.inspect("image", image) is None:
            if self._docker.interactive(["pull", image]) != 0:
                r.bad(f"couldn't pull {image}")
                return False
        done = self._docker.run(["run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi", image, "-L"],
                                check=False, timeout=600)
        if not done.ok or "GPU" not in done.stdout:
            r.bad(f"containers can't see the GPU: {(done.stderr or done.stdout).strip()[-300:]}")
            return False
        r.good(done.stdout.strip().splitlines()[0])
        if self._in_wsl:
            check = ("import vllm.envs as e; print('VLLM_WSL2_ENABLE_PIN_MEMORY' in e.environment_variables)")
            optin = self._docker.run(["run", "--rm", "--entrypoint", "python3", image, "-c", check], check=False,
                                     timeout=600)
            if optin.stdout.strip() != "True":
                r.bad("this vLLM image lacks VLLM_WSL2_ENABLE_PIN_MEMORY, which the extension needs on WSL2")
                return False
            r.good("the image has vLLM's WSL2 pinned-memory opt-in")
        return True

    def _probe(self, r: Report) -> bool:
        """WSL2's go/no-go for the extension's pinned memory (payload/ec_probe.py), once per driver version."""
        if not self._in_wsl:
            return True
        r.section("Pinned-memory probe (WSL2 go/no-go for the expert cache)")
        found = self._docker.gpu_query("driver_version")
        driver = found[0] if found else "unknown"
        done_file = self._data_dir / "vllm" / "probe-go"
        if done_file.is_file() and done_file.read_text(encoding="utf-8").strip() == driver:
            r.good(f"GO with driver {driver} (an earlier run)")
            return True
        names = self._docker.run(["ps", "--format", "{{.Names}}"], check=False, timeout=60).stdout.split()
        if any(n == "vllm" or n.startswith(f"{_compose.PROJECT}-vllm") for n in names):
            r.good("skipped: vLLM is running (the probe's 20 GiB would go on top of its pinned experts)")
            return True
        done = self._docker.on_host(["python3", "-"], input=payload("ec_probe.py"), check=False, timeout=900)
        last = [line for line in done.stdout.strip().splitlines() if line.strip()][-1:] or ["no output"]
        if not done.ok:
            r.bad(f"{last[0]} (the probe's whole output: python3 - < src/modelhearth/payload/ec_probe.py in "
                  f"{self._docker.distro})")
            return False
        _litellm.write_private(done_file, driver + "\n")
        r.good(last[0])
        return True

    def _images(self, r: Report, gpu: bool) -> None:
        r.section("Images (pinned by digest in the defaults)")
        s = self._settings
        images = [s.litellm.image, s.litellm.postgres_image, s.openwebui.image] + ([s.vllm.image] if gpu else [])
        for image in images:
            if self._docker.inspect("image", image.pinned) is not None:
                r.good(f"{image.repo}:{image.tag} is here")
                continue
            if self._docker.interactive(["pull", image.pinned]) != 0:
                r.bad(f"couldn't pull {image.pinned}")
                return
            r.good(f"pulled {image.repo}:{image.tag}")

    # The extension and the model, into their volumes

    def _extension(self, r: Report) -> None:
        ext = self._settings.vllm.extension
        r.section(f"vllm-expert-cache @ {ext.commit[:12]}")
        head, _ = volume_state(self._docker, self._settings)
        if head == ext.commit:
            r.good(f"in the volume {_compose.volume(_compose.EXT_VOLUME)}")
            return
        clone = self._clone(r)
        if clone is None:
            return
        mount, cleanup = clone
        try:
            volume = self._docker.create_volume(_compose.PROJECT, _compose.EXT_VOLUME)
            copy = "find /to -mindepth 1 -delete && cp -a /from/. /to/"
            self._docker.run(["run", "--rm", "-v", f"{mount}:/from:ro", "-v", f"{volume}:/to", "--entrypoint", "sh",
                              self._settings.vllm.image.pinned, "-c", copy], timeout=600)
        finally:
            cleanup()
        r.good(f"checked out and copied into the volume {volume} (a running vLLM keeps its code until modelhearth "
               "restart vllm)")

    def _clone(self, r: Report) -> tuple[str, Callable[[], None]] | None:
        """A temporary clone of the extension at vllm.extension.commit where Docker runs: its path as Docker's bind
        mounts see it, and what deletes it."""
        ext = self._settings.vllm.extension
        if self._docker.mode == "wsl":
            script = (f"set -e\nd=$(mktemp -d)\ngit clone -q {ext.repo} $d\n"
                      f"git -C $d -c advice.detachedHead=false checkout -q {ext.commit}\necho $d\n")
            done = self._docker.on_host(["sh", "-s"], input=script, check=False, timeout=900)
            where = done.stdout.strip().splitlines()[-1:] if done.ok else []
            if not where or not where[0].startswith("/"):
                r.bad(f"couldn't clone {ext.repo}: {(done.stderr or done.stdout).strip()[-300:]}")
                return None
            folder = where[0]

            def remove() -> None:
                self._docker.on_host(["rm", "-rf", folder], check=False)
            return folder, remove
        local = Path(tempfile.mkdtemp(prefix="modelhearth-ext-"))
        try:
            self._runner.run(["git", "clone", "-q", ext.repo, str(local)], timeout=900)
            self._runner.run(["git", "-C", str(local), "-c", "advice.detachedHead=false", "checkout", "-q",
                              ext.commit], timeout=300)
        except (CommandFailed, OSError) as e:
            shutil.rmtree(local, ignore_errors=True)
            r.bad(f"couldn't clone {ext.repo}: {str(e)[-300:]}")
            return None
        return self._docker.host_path(local), lambda: shutil.rmtree(local, ignore_errors=True)

    def _model(self, r: Report, skip_model: bool) -> None:
        m = _vllm.served(self._settings)[1]
        r.section(f"Model {m.repo} @ {m.revision[:12]} (~43 GB the first time)")
        if skip_model:
            r.good("skipped (--skip-model)")
            return
        done_file = self._data_dir / "vllm" / "model-revision"
        _, have = volume_state(self._docker, self._settings)
        if have and done_file.is_file() and done_file.read_text(encoding="utf-8").strip() == m.revision:
            r.good(f"in the volume {_compose.volume(_compose.MODEL_VOLUME)}")
            return
        volume = self._docker.create_volume(_compose.PROJECT, _compose.MODEL_VOLUME)
        image = self._settings.vllm.image.pinned
        download = (f"from huggingface_hub import snapshot_download; snapshot_download('{m.repo}', "
                    f"revision='{m.revision}', local_dir='/models/{m.folder}')")
        # With the terminal attached, so its progress bars show
        code = self._docker.interactive(["run", "--rm", "-e", "HF_HOME=/models/.hf", "-v", f"{volume}:/models",
                                         "--entrypoint", "python3", image, "-c", download])
        if code != 0:
            r.bad(f"the download stopped (exit code {code}): run modelhearth setup again to go on where it stopped")
            return
        size = self._docker.run(["run", "--rm", "-v", f"{volume}:/models:ro", "--entrypoint", "sh", image, "-c",
                                 f"find '/models/{m.folder}' -name '*.incomplete' | grep -q . && echo incomplete || "
                                 f"du -sh '/models/{m.folder}' | cut -f1"], timeout=600).stdout.strip()
        if size == "incomplete" or not size:
            r.bad("the download is incomplete: run modelhearth setup again")
            return
        _litellm.write_private(done_file, m.revision + "\n")
        r.good(f"{size} in the volume {volume}")
