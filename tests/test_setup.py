"""modelhearth setup against a fake computer: Windows with Docker in WSL, Linux, and a Mac."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from stackworld import SERVED, SETTINGS, VLLM_PINNED, World, cloud_only, lines, make, no_expert_cache

from modelhearth._docker import Docker
from modelhearth._runner import Completed
from modelhearth._settings import DockerSettings, Settings
from modelhearth._setup import STATE_SCRIPT, Host
from modelhearth._stack import Stack

WSL = ("wsl.exe", "-d", "Ubuntu", "--exec")
EXT = SETTINGS.vllm.extension.commit


class SetupWorld(World):
    """World, plus what setup asks: Windows' nvidia-smi and wsl.exe, the Linux side's state, sudo, git, the probe,
    and the GPU, image and model checks in containers."""

    def __init__(self, *, wsl: bool = True) -> None:
        super().__init__(wsl=wsl)
        self.distros = ["Ubuntu"]
        self.host = {"systemd": "systemd", "user": "me", "docker": "yes", "group": "yes", "toolkit": "yes",
                     "git": "yes"}
        self.after_sudo: dict[str, str] = {}     # what the sudo script changes
        self.sudo_code = 0
        self.probe_go = True
        self.docker_up = True
        self.missing_images: set[str] = set()
        self.model_size = "43G"
        self.wsl_runs: list[tuple[str, ...]] = []     # wsl.exe --shutdown, --terminate
        self.wsl_up: list[str] = []      # the distros that run
        self.pull_code = 0
        self.sudo: list[tuple[str, ...]] = []
        self.pulls: list[str] = []
        self.downloads = 0

    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = None, env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Completed:
        a = tuple(args)
        inner = a[4:] if a[:4] == WSL else a
        if a[:3] == ("wsl.exe", "-l", "--running"):
            self.calls.append(a)
            return self._done(a, "".join(f"{c}\0" for c in "\r\n".join(self.wsl_up)), 0 if self.wsl_up else 1)
        if a[:2] == ("wsl.exe", "-l"):
            self.calls.append(a)
            # wsl.exe -l writes UTF-16 (here as the runner decodes it: letters and NULs)
            return self._done(a, "".join(f"{c}\0" for c in "﻿" + "\r\n".join(self.distros) + "\r\n"))
        if a[:2] in (("wsl.exe", "--shutdown"), ("wsl.exe", "--terminate")):
            self.calls.append(a)
            self.wsl_runs.append(a)
            return self._done(a)
        if inner[:2] == ("sh", "-s"):
            self.calls.append(a)
            if input == STATE_SCRIPT:
                return self._done(a, "".join(f"{k}={v}\n" for k, v in self.host.items()))
            assert input is not None and "git clone" in input, input
            return self._done(a, "/tmp/tmp.ext\n")
        if inner[:2] == ("sh", "-c") and "mktemp" in inner[2]:
            self.calls.append(a)
            assert input is not None and input.startswith("#!/bin/sh")
            return self._done(a, "/tmp/tmp.setup\n")
        if inner[:2] in (("rm", "-f"), ("rm", "-rf")):
            self.calls.append(a)
            return self._done(a)
        if inner[:2] == ("python3", "-"):
            self.calls.append(a)
            assert input is not None and "cuMemCreate" in input
            if self.probe_go:
                return self._done(a, "...\nGO: the extension's memory model works here.\n")
            return self._done(a, "...\nNO-GO: needs device VMM.\n", 1)
        if inner[0] == "git":
            self.calls.append(a)
            return self._done(a)
        docker = inner[1:] if inner[:1] == ("docker",) else None
        if docker is not None:
            got = self._setup_docker(a, docker)
            if got is not None:
                self.calls.append(a)
                return got
        return super().run(args, input=input, check=check, timeout=timeout, env=env, cwd=cwd)

    def _setup_docker(self, a: tuple[str, ...], d: tuple[str, ...]) -> Completed | None:
        if d[:1] == ("info",) or d[:2] == ("compose", "version"):
            return self._done(a, "29.0") if self.docker_up else self._done(a, code=1, err="permission denied")
        if d[:2] == ("image", "inspect"):
            return self._done(a, code=1) if d[2] in self.missing_images else None
        if d[0] == "run" and "--gpus" in d:
            return self._done(a, "GPU 0: NVIDIA GeForce RTX 5070 Ti (UUID: GPU-x)\n")
        if d[0] == "run" and "VLLM_WSL2_ENABLE_PIN_MEMORY" in d[-1]:
            return self._done(a, "True\n")
        if d[0] == "run" and "du -sh" in d[-1]:
            return self._done(a, self.model_size + "\n")
        return None

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        a = tuple(args)
        self.calls.append(a)
        inner = a[4:] if a[:4] == WSL else a
        if inner[0] == "sudo":
            self.sudo.append(inner)
            if self.sudo_code == 0:
                self.host.update(self.after_sudo)
            return self.sudo_code
        if inner[:2] == ("docker", "pull"):
            self.pulls.append(inner[2])
            if self.pull_code == 0:
                self.missing_images.discard(inner[2])
            return self.pull_code
        if inner[:2] == ("docker", "run") and "snapshot_download" in inner[-1]:
            self.downloads += 1
            self.model_in_volume = True
            return 0
        if inner[:2] == ("docker", "compose"):
            return self._webui_up(inner)
        raise AssertionError(f"unexpected interactive {a}")


def setup_stack(tmp_path: Path, world: SetupWorld, platform: str | None = None,
                settings: Settings = SETTINGS) -> Stack:
    stack = make(tmp_path, world, settings)
    stack._home = tmp_path / "home"
    stack._home.mkdir()
    stack._which = lambda name: None
    stack._ram = lambda: 64.0
    if platform is not None:
        stack._docker = Docker(world, DockerSettings("native", "Ubuntu", None, None), platform=platform,
                               spawn=world.spawn)
    return stack


def yes(question: str) -> bool:
    return True


def no(question: str) -> bool:
    return False


def text(report: Any) -> str:
    return "\n".join(lines(report))


def done_before(tmp_path: Path) -> None:
    """An earlier run's records: the probe said GO with this driver, and the model is at its revision."""
    (tmp_path / "vllm" / "revisions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "vllm" / "probe-go").write_text("590.1\n")
    (tmp_path / "vllm" / "revisions" / SERVED.folder).write_text(SERVED.revision + "\n")


def test_host_state_parses() -> None:
    host = Host.parse("systemd=init\nuser=me\ndocker=yes\ngroup=no\ntoolkit=no\ngit=yes\n")
    assert (host.systemd, host.user, host.docker, host.group, host.toolkit, host.git) == \
        (False, "me", True, False, False, True)


def test_tailscale_is_optional(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    stack = setup_stack(tmp_path, world, platform="linux")
    done_before(tmp_path)
    report = stack.setup()
    assert "Tailscale isn't installed. It's optional: only modelhearth share needs it" in text(report)
    assert not any("Tailscale" in line.text for line in report.warnings)
    stack._which = lambda name: "/usr/bin/tailscale" if name == "tailscale" else None
    assert "Tailscale found (modelhearth share start)" in text(stack.setup())


# Windows, Docker in WSL


def test_windows_on_a_set_up_pc_changes_nothing(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\r\nmemory=48GB\r\nswap=16GB\r\n")
    done_before(tmp_path)
    report = stack.setup()
    t = text(report)
    assert report.ok, t
    assert "NVIDIA GeForce RTX 5070 Ti, 16 GB, driver 590.1" in t and "64 GB RAM" in t
    assert "memory=48GB already set" in t and "WSL distro Ubuntu" in t
    assert "GO with driver 590.1 (an earlier run)" in t
    assert "in the volume modelhearth_vllm-ext" in t and "in the volume modelhearth_models" in t
    assert "next: modelhearth start" in t
    assert not world.sudo and not world.pulls and not world.downloads and not world.wsl_runs
    assert not any(c[:2] == ("docker", "volume") or c[4:6] == ("docker", "volume") and "create" in c
                   for c in world.calls)


def test_without_the_expert_cache_setup_leaves_the_extension_and_the_probe_out(tmp_path: Path) -> None:
    """No [model.expert_cache]: no probe (it checks the cache's pinned memory), no extension volume."""
    world = SetupWorld()
    stack = setup_stack(tmp_path, world, settings=no_expert_cache())
    (stack._home / ".wslconfig").write_text("[wsl2]\r\nmemory=48GB\r\nswap=16GB\r\n")
    (tmp_path / "vllm" / "revisions").mkdir(parents=True)
    (tmp_path / "vllm" / "revisions" / SERVED.folder).write_text(SERVED.revision + "\n")
    world.volumes.discard("modelhearth_vllm-ext")
    report = stack.setup()
    t = text(report)
    assert report.ok, t
    assert "Pinned-memory probe" not in t and "vllm-expert-cache" not in t
    assert "in the volume modelhearth_models" in t
    assert not any("vllm-ext" in " ".join(c) for c in world.calls)


def test_windows_first_run_writes_wslconfig_and_stops_for_the_distro(tmp_path: Path) -> None:
    world = SetupWorld()
    world.distros = ["docker-desktop"]
    stack = setup_stack(tmp_path, world)
    report = stack.setup()           # nothing runs in WSL, so nobody has to be asked
    t = text(report)
    assert not report.ok
    assert (stack._home / ".wslconfig").read_bytes() == b"[wsl2]\r\nmemory=48GB\r\nswap=16GB\r\n"
    assert world.wsl_runs == [("wsl.exe", "--shutdown")]
    assert "not installed: run wsl --install -d Ubuntu" in t
    assert not any(c[:4] == WSL for c in world.calls)   # nothing in a distro that isn't there


def test_windows_keeps_a_wslconfig_it_did_not_write(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=32GB\n")
    done_before(tmp_path)
    t = text(stack.setup())
    assert "doesn't set memory=48GB (wsl.memory)" in t
    assert (stack._home / ".wslconfig").read_text() == "[wsl2]\nmemory=32GB\n"


@pytest.mark.parametrize(("answer", "ok", "said"), [
    (True, True, "restarted WSL to apply it"),
    (False, True, "WSL uses it after its next restart (wsl --shutdown)"),
    (None, False, "run wsl --shutdown, then modelhearth setup again (or add --yes)"),
])
def test_windows_asks_before_it_restarts_wsl(tmp_path: Path, answer: bool | None, ok: bool, said: str) -> None:
    """A new .wslconfig needs it, and something else runs in WSL."""
    world = SetupWorld()
    world.wsl_up = ["Work", "Ubuntu"]
    stack = setup_stack(tmp_path, world)
    done_before(tmp_path)
    asked: list[str] = []

    def ask(question: str) -> bool | None:
        asked.append(question)
        return answer
    report = stack.setup(ask=ask)
    assert report.ok == ok and said in text(report), text(report)
    assert asked == ["The new memory limit isn't in use yet. That needs a restart of WSL, which ends everything that "
                     "runs in Work, Ubuntu now. Restart it?"]
    assert world.wsl_runs == ([("wsl.exe", "--shutdown")] if answer else [])


def test_a_card_that_can_not_run_the_model_stops_before_anything_is_installed(tmp_path: Path) -> None:
    for wsl, platform in ((True, None), (False, "linux")):
        world = SetupWorld(wsl=wsl)
        world.card = None
        world.host.update(docker="no", toolkit="no")
        folder = tmp_path / str(wsl)
        folder.mkdir()
        report = setup_stack(folder, world, platform=platform).setup(ask=yes)
        t = text(report)
        assert not report.ok and "no NVIDIA card found" in t and "install its NVIDIA driver first" in t
        assert "modelhearth setup --models cloud" in t
        assert not world.sudo and not world.pulls and not world.wsl_runs


def test_windows_installs_what_is_missing_with_sudo(tmp_path: Path) -> None:
    world = SetupWorld()
    world.host.update(systemd="init", docker="no", group="no", toolkit="no")
    world.after_sudo = {"systemd": "systemd", "docker": "yes", "group": "yes", "toolkit": "yes"}
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    done_before(tmp_path)
    report = stack.setup()
    t = text(report)
    assert report.ok, t
    assert "installing systemd, Docker Engine, the docker group, the NVIDIA Container Toolkit" in t
    assert "restarted WSL with systemd on" in t
    assert world.sudo == [("sudo", "sh", "/tmp/tmp.setup", "me", "1", "1")]
    assert WSL + ("rm", "-f", "/tmp/tmp.setup") in world.calls
    assert world.wsl_runs == [("wsl.exe", "--shutdown")]   # for systemd


@pytest.mark.parametrize("systemd", [True, False])
def test_windows_stops_when_wsl_may_not_restart(tmp_path: Path, systemd: bool) -> None:
    """Without the restart Docker can't work, so setup says what to run."""
    world = SetupWorld()
    world.wsl_up = ["Ubuntu"]
    if systemd:
        world.host.update(systemd="init")
        world.after_sudo = {"systemd": "systemd"}
    else:
        world.docker_up = False
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(ask=no)
    assert not report.ok and not world.wsl_runs
    assert ("run wsl --shutdown, then" if systemd else "run wsl --terminate Ubuntu, then") in text(report)


def test_windows_restarts_the_distro_when_the_docker_group_is_new(tmp_path: Path) -> None:
    world = SetupWorld()
    world.docker_up = False
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    done_before(tmp_path)
    original = world.run

    def run(args: Sequence[str], **kw: Any) -> Completed:
        if tuple(args)[:2] == ("wsl.exe", "--terminate"):
            world.docker_up = True
        return original(args, **kw)
    world.run = run   # type: ignore[method-assign]
    report = stack.setup()
    assert report.ok, text(report)
    assert world.wsl_runs == [("wsl.exe", "--terminate", "Ubuntu")]


def test_windows_a_failed_install_stops(tmp_path: Path) -> None:
    world = SetupWorld()
    world.host["docker"] = "no"
    world.sudo_code = 1
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup()
    assert not report.ok and "installing stopped (exit code 1)" in text(report)


def test_windows_runs_the_probe_once_per_driver(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(ask=yes)
    assert report.ok, text(report)
    assert "GO: the extension's memory model works here." in text(report)
    assert (tmp_path / "vllm" / "probe-go").read_text().strip() == "590.1"
    world.calls.clear()
    assert "an earlier run" in text(stack.setup())
    assert not any(c[4:6] == ("python3", "-") for c in world.calls)


def test_windows_a_no_go_probe_stops(tmp_path: Path) -> None:
    world = SetupWorld()
    world.probe_go = False
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(ask=yes)
    assert not report.ok and "NO-GO: needs device VMM." in text(report)
    assert not (tmp_path / "vllm" / "probe-go").exists()


def test_windows_skips_the_probe_while_vllm_runs(tmp_path: Path) -> None:
    world = SetupWorld()
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    original = world._docker

    def docker(d: tuple[str, ...], args: tuple[str, ...]) -> Completed:
        if d[0] == "ps":
            return world._done(args, "modelhearth-model-1\nmodelhearth-litellm-1\n")
        return original(d, args)
    world._docker = docker   # type: ignore[method-assign]
    t = text(stack.setup(ask=yes))
    assert "skipped: the local model is running" in t


def test_windows_pulls_missing_images_and_fills_the_volumes(tmp_path: Path) -> None:
    """It asks for the engine and the model, gets LiteLLM's images, then those two."""
    world = SetupWorld()
    asked: list[str] = []
    world.missing_images = {VLLM_PINNED, SETTINGS.litellm.postgres_image.pinned}
    world.ext_head = "0" * 40
    world.model_in_volume = False
    world.volumes -= {"modelhearth_models", "modelhearth_vllm-ext"}
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(ask=lambda question: not asked.append(question))   # type: ignore[func-returns-value]
    t = text(report)
    assert report.ok, t
    assert len(asked) == 2 and "Download vLLM (about 20 GB, 35 GB on disk)?" in asked[0] and "(43 GB)?" in asked[1]
    assert world.pulls == [SETTINGS.litellm.postgres_image.pinned, VLLM_PINNED]
    copy = next(c for c in world.calls if c[-1] == "find /to -mindepth 1 -delete && cp -a /from/. /to/")
    assert "/tmp/tmp.ext:/from:ro" in copy and "modelhearth_vllm-ext:/to" in copy
    assert WSL + ("rm", "-rf", "/tmp/tmp.ext") in world.calls
    assert world.downloads == 1 and "43G in the volume modelhearth_models" in t
    assert (tmp_path / "vllm" / "revisions" / SERVED.folder).read_text().strip() == SERVED.revision


@pytest.mark.parametrize(("skip", "answer", "ok", "said"), [
    (True, True, True, "left out (--skip-model). To get it later: modelhearth model download local/qwen4-35b-a3b"),
    (False, False, True, "not downloaded. To get it later: modelhearth model download local/qwen4-35b-a3b"),
    (False, None, False, "add --yes to download it, or --skip-model to leave it out"),
])
def test_without_the_model_the_rest_is_set_up(tmp_path: Path, skip: bool, answer: bool | None, ok: bool,
                                              said: str) -> None:
    world = SetupWorld()
    world.model_in_volume = False
    world.missing_images = {VLLM_PINNED, SETTINGS.litellm.image.pinned}
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(skip_model=skip, ask=lambda question: answer)
    assert report.ok == ok and said in text(report), text(report)
    assert world.pulls == [SETTINGS.litellm.image.pinned] and world.downloads == 0
    # The test settings have cloud models, which LiteLLM can serve without it
    assert ("next: modelhearth start litellm, for the cloud models" in text(report)) == ok


def test_the_model_s_source_out_of_reach_does_not_stop_the_rest(tmp_path: Path) -> None:
    world = SetupWorld()
    world.model_in_volume = False
    world.hub = []
    world.missing_images = {SETTINGS.litellm.image.pinned}
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(ask=yes)
    assert not report.ok and "Hugging Face doesn't offer" in text(report)
    assert world.pulls == [SETTINGS.litellm.image.pinned]


def test_an_image_that_can_not_be_pulled_stops(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    world.missing_images = {SETTINGS.litellm.image.pinned}
    world.pull_code = 1
    stack = setup_stack(tmp_path, world)
    done_before(tmp_path)
    report = stack.setup()
    assert not report.ok and "see Docker's message above, then run modelhearth setup again" in text(report)
    assert "next:" not in text(report)


def test_docker_not_answering_after_the_install_stops(tmp_path: Path) -> None:
    world = SetupWorld()
    world.docker_up = False
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    report = stack.setup(ask=yes)
    assert not report.ok and "Docker still isn't ready after installing it" in text(report)


def test_setup_offers_to_start(tmp_path: Path) -> None:
    for answer in (True, False):
        world = SetupWorld(wsl=False)
        world.vllm_up, world.boot_after = False, 3
        folder = tmp_path / str(answer)
        folder.mkdir()
        stack = setup_stack(folder, world)
        done_before(folder)
        report = stack.setup(ask_after=lambda question, answer=answer: answer and "Start" in question)
        assert report.ok, text(report)
        assert world.running == ({"model", "litellm", "db"} if answer else set())
        assert ("address for the apps on this computer: http://localhost:4000/v1" in text(report)) == answer


def test_windows_an_incomplete_download_says_so(tmp_path: Path) -> None:
    world = SetupWorld()
    world.model_in_volume = False
    world.model_size = "incomplete"
    stack = setup_stack(tmp_path, world)
    (stack._home / ".wslconfig").write_text("[wsl2]\nmemory=48GB\n")
    done_before(tmp_path)
    report = stack.setup(ask=yes)
    assert not report.ok and "the download is incomplete" in text(report)


# Linux, Docker on this computer


def test_linux_with_a_gpu(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    world.host.update(docker="no", toolkit="no")
    world.after_sudo = {"docker": "yes", "toolkit": "yes"}
    world.ext_head = "0" * 40
    stack = setup_stack(tmp_path, world)
    done_before(tmp_path)
    report = stack.setup()
    t = text(report)
    assert report.ok, t
    assert world.sudo == [("sudo", "sh", "/tmp/tmp.setup", "me", "0", "1")]   # no WSL: systemd left alone
    assert not any(c[0] == "wsl.exe" for c in world.calls)
    assert "Pinned-memory probe" not in t   # a WSL2 limit only
    git = [c for c in world.calls if c[0] == "git"]
    assert git[0][:3] == ("git", "clone", "-q") and git[1][-1] == EXT


def test_linux_a_new_docker_group_needs_a_new_login(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    world.host["group"] = "no"
    world.after_sudo = {"group": "yes"}
    world.docker_up = False
    report = setup_stack(tmp_path, world).setup()
    assert not report.ok and "me was just added to the docker group: log out and back in" in text(report)


def test_too_little_ram(tmp_path: Path) -> None:
    """The limit on pinned memory is Windows' own."""
    for wsl in (True, False):
        folder = tmp_path / str(wsl)
        folder.mkdir()
        stack = setup_stack(folder, SetupWorld(wsl=wsl))
        stack._ram = lambda: 32.0
        t = text(stack.setup())
        assert "32 GB RAM: the expert cache pins ~17 GiB" in t and "(48 GB recommended)" in t
        assert ("Windows caps pinned memory" in t) == wsl


# A Mac


def test_mac_sets_up_litellm(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    world.missing_images = {SETTINGS.litellm.image.pinned}
    report = setup_stack(tmp_path, world, platform="darwin").setup()
    t = text(report)
    assert report.ok, t
    assert "a Mac has no NVIDIA GPU, so it can't run the local model" in t
    assert world.pulls == [SETTINGS.litellm.image.pinned]
    assert not world.sudo and "next: modelhearth start" in t and "start litellm" not in t


def test_mac_without_docker_desktop(tmp_path: Path) -> None:
    world = SetupWorld(wsl=False)
    world.docker_up = False
    report = setup_stack(tmp_path, world, platform="darwin").setup()
    assert not report.ok and "install Docker Desktop, start it" in text(report)


def test_a_cloud_only_stack_needs_no_gpu(tmp_path: Path) -> None:
    """No local model in the model list: no NVIDIA driver, toolkit, vLLM image or model."""
    world = SetupWorld()
    world.card = None
    world.model_in_volume = False
    report = setup_stack(tmp_path, world, settings=cloud_only()).setup()
    t = text(report)
    assert report.ok, t
    assert "no local model in the model list" in t and "no GPU needed" in t
    assert "next: modelhearth start" in t and "start litellm" not in t
    assert world.downloads == 0
    assert not any(VLLM_PINNED in " ".join(c) for c in world.calls)
