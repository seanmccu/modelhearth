"""Basalt's image: what its tag covers, the docker build it runs, and what the Dockerfile and the defaults pin."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from dataclasses import replace

import pytest
from conftest import FakeRunner

from modelhearth import _basalt_image
from modelhearth._docker import Docker
from modelhearth._report import Report
from modelhearth._runner import Completed, SubprocessRunner
from modelhearth._settings import DockerSettings, Settings, load_settings

WSL = ("wsl.exe", "-d", "Ubuntu", "--exec")


@pytest.fixture
def settings() -> Settings:
    return load_settings()


class Builder(FakeRunner):
    """A Docker that has an image once it was built (code: what docker build exits with)."""

    def __init__(self, code: int = 0) -> None:
        super().__init__()
        self.code = code
        self.images: set[str] = set()
        self.builds: list[tuple[tuple[str, ...], str | None]] = []

    def run(self, args: Sequence[str], **kwargs: object) -> Completed:
        self.calls.append(tuple(args))
        if tuple(args[-2:]) == ("buildx", "version"):
            return Completed(tuple(args), 0, "", "")
        assert tuple(args[-4:-1]) == ("docker", "image", "inspect"), args
        here = args[-1] in self.images
        return Completed(tuple(args), 0 if here else 1, "[{}]" if here else "[]", "")

    def interactive(self, args: Sequence[str], *, input: str | None = None) -> int:
        self.builds.append((tuple(args), input))
        if self.code == 0:
            self.images.add(args[args.index("--tag") + 1])
        return self.code


def docker(runner: Builder, *, wsl: bool = False) -> Docker:
    return Docker(runner, DockerSettings("wsl" if wsl else "native", "Ubuntu", None, None),
                  platform="win32" if wsl else "linux")


def test_the_tag_names_the_version_and_changes_with_every_pin(settings: Settings,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    b = settings.basalt
    name = _basalt_image.image_name(settings)
    assert re.fullmatch(r"modelhearth-basalt:0\.7\.3-[0-9a-f]{12}", name)
    assert _basalt_image.image_name(load_settings()) == name
    other = "sha256:" + "0" * 64
    changed = [replace(b, version="0.7.4"), replace(b, release_sha256="0" * 64), replace(b, python_version="3.12.15"),
               replace(b, base=replace(b.base, digest=other)), replace(b, uv=replace(b.uv, digest=other))]
    names = {_basalt_image.image_name(replace(settings, basalt=c)) for c in changed}
    text = _basalt_image.dockerfile()
    monkeypatch.setattr(_basalt_image, "dockerfile", lambda: text + "# more\n")
    names.add(_basalt_image.image_name(settings))
    assert len(names) == 6 and name not in names


@pytest.mark.parametrize("wsl", [False, True])
def test_it_builds_once(settings: Settings, wsl: bool) -> None:
    runner, r = Builder(), Report()
    assert _basalt_image.ensure_image(settings, docker(runner, wsl=wsl), r)
    name = _basalt_image.image_name(settings)
    [(args, sent)] = runner.builds
    start = (*(WSL if wsl else ()), "docker", "build", "--tag", name)
    assert args[:len(start)] == start and args[-1] == "-"      # "-": the Dockerfile on stdin, no build context
    given = args[len(start):-1]
    assert set(given[::2]) == {"--build-arg"}
    assert dict(a.split("=", 1) for a in given[1::2]) == _basalt_image.build_args(settings)
    assert sent == _basalt_image.dockerfile() and "\r" not in sent
    assert r.ok and r.lines[-1].text == f"built {name}"

    again = Report()
    assert _basalt_image.ensure_image(settings, docker(runner, wsl=wsl), again)
    assert len(runner.builds) == 1 and again.lines[-1].text == f"{name} is here"


def test_a_failed_build_says_so(settings: Settings) -> None:
    runner, r = Builder(code=17), Report()
    assert not _basalt_image.ensure_image(settings, docker(runner), r)
    assert [line.text for line in r.failures] == [
        f"couldn't build {_basalt_image.image_name(settings)} (docker build's exit code 17): see its messages above"]


def test_the_dockerfile_takes_every_pin_and_nothing_unpinned(settings: Settings) -> None:
    text = _basalt_image.dockerfile()
    declared = re.findall(r"(?m)^ARG (\S+)$", text)      # no ARG has a default
    assert len(re.findall(r"(?m)^ARG ", text)) == len(declared)
    assert set(declared) == set(_basalt_image.build_args(settings))
    assert set(re.findall(r"(?m)^FROM (\S+)", text)) == {"${BASE_IMAGE}", "${UV_IMAGE}"}
    assert "ADD --checksum=sha256:${RELEASE_SHA256}" in text and text.count("\nADD ") == 1
    code = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert "apt-get" not in code and "# syntax=" not in text
    packages = re.findall(r"(?m)^([a-z0-9]+==\S+) --hash=sha256:[0-9a-f]{64}$", text)
    assert len(packages) == 9 and "--require-hashes" in code
    newer = re.findall(r"s/\^[a-z0-9]+==\S+\$/([a-z0-9]+==[0-9.]+)/", code)     # put in for the release's own version
    assert newer == ["pillow==13.0.0", "pypdf==7.4.0"] and set(newer) <= set(packages)
    assert text.count("==") == len(packages) + 2 * len(newer)


def test_a_runner_sends_input_to_a_program_on_the_terminal(capfd: pytest.CaptureFixture[str]) -> None:
    code = "import sys; data = sys.stdin.buffer.read(); print(data); sys.exit(3)"
    assert SubprocessRunner().interactive([sys.executable, "-c", code], input="a\nb\n") == 3
    assert capfd.readouterr().out.strip() == r"b'a\nb\n'"     # LF on Windows too
