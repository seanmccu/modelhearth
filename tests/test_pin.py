"""tools/pin.py: the registry API, cosign checked against its pinned checksums file, and what it writes."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import DEFAULTS, FakeRunner

from modelhearth._config import read
from modelhearth._errors import ModelhearthError, SettingsError
from modelhearth._http import Response
from modelhearth._runner import Completed
from modelhearth._settings import load_settings


def _load() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "tools" / "pin.py"
    spec = importlib.util.spec_from_file_location("pin_tool", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # its dataclass looks itself up there
    spec.loader.exec_module(module)
    return module


tool = _load()
SETTINGS = load_settings(environ={})
# The defaults' [litellm] version. Change it here by hand, once tools/pin.py litellm has written that version's digest:
# until then these tests fail, which stops a pull request that changed the version but still runs the old image.
LITELLM_VERSION = "1.108.23"
BINARY = b"cosign binary"
ASSET = "cosign-linux-amd64"


def checksums(asset: str = ASSET, binary: bytes = BINARY) -> bytes:
    return f"{hashlib.sha256(binary).hexdigest()}  {asset}\n{'0' * 64}  cosign-other\n".encode()


class Registry:
    """ghcr.io and Docker Hub (anonymous tokens), and cosign's GitHub release."""

    def __init__(self) -> None:
        self.manifests = {("ghcr.io", "berriai/litellm", f"v{LITELLM_VERSION}"): b'{"litellm": 1}',
                          ("registry-1.docker.io", "library/postgres", "16"): b'{"postgres": 16}',
                          ("registry-1.docker.io", "vllm/vllm-openai", "qwen4"): b'{"vllm": 1}'}
        self.sums = checksums()
        self.binary = BINARY
        self.calls: list[str] = []

    def request(self, method: str, url: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30) -> Response:
        self.calls.append(url)
        if url.startswith(tool.COSIGN_RELEASES):
            return Response(200, self.sums if url.endswith("cosign_checksums.txt") else self.binary)
        if "/token?" in url:
            return Response(200, b'{"token": "anon"}')
        registry, _, rest = url.removeprefix("https://").partition("/v2/")
        path, _, tag = rest.partition("/manifests/")
        if not (headers or {}).get("Authorization"):
            return Response(401, b"", {"WWW-Authenticate": f'Bearer realm="https://{registry}/token",service="x"'})
        body = self.manifests.get((registry, path, tag))
        if body is None:
            return Response(404, b"{}")
        return Response(200, body, {"Docker-Content-Digest": "sha256:" + hashlib.sha256(body).hexdigest()})


class Cosign(FakeRunner):
    def __init__(self, verifies: int | None = 0) -> None:
        super().__init__()
        self.verifies = verifies   # which signing method verifies (0 keyless, 1 and 2 keys), None: none

    def run(self, args: Sequence[str], *, input: str | None = None, check: bool = True,
            timeout: float | None = None, env: Mapping[str, str] | None = None,
            cwd: Path | None = None) -> Completed:
        self.calls.append(tuple(args))
        tries = sum(1 for c in self.calls if "verify" in c)
        ok = self.verifies is not None and tries - 1 == self.verifies
        return Completed(tuple(args), 0 if ok else 1, "", "" if ok else "no signature")


def config_copy(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    shutil.copyfile(DEFAULTS, path)
    return path


def trust(monkeypatch: pytest.MonkeyPatch, reg: Registry) -> None:
    """Pins the fake release's checksums file, and downloads cosign for Linux on every system."""
    monkeypatch.setattr(tool, "cosign_asset", lambda: ASSET)
    monkeypatch.setattr(tool, "COSIGN_CHECKSUMS_SHA256", hashlib.sha256(reg.sums).hexdigest())


def digest(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


def test_registry_names() -> None:
    assert tool.registry_and_path("docker.io/library/postgres") == ("registry-1.docker.io", "library/postgres")
    assert tool.registry_and_path("postgres") == ("registry-1.docker.io", "library/postgres")
    assert tool.registry_and_path("ghcr.io/berriai/litellm") == ("ghcr.io", "berriai/litellm")


def test_cosign_assets() -> None:
    assert tool.cosign_asset("win32", "AMD64") == "cosign-windows-amd64.exe"
    assert tool.cosign_asset("linux", "x86_64") == "cosign-linux-amd64"
    assert tool.cosign_asset("darwin", "arm64") == "cosign-darwin-arm64"


def test_pin_writes_every_image_and_keeps_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = Registry()
    trust(monkeypatch, reg)
    config = config_copy(tmp_path)
    text = config.read_bytes().decode()
    runner = Cosign(verifies=1)
    results = tool.pin(reg, runner, config, tmp_path / "data", write=True)
    vllm, litellm, postgres = results
    assert not vllm.verified and (vllm.image, vllm.tag) == ("vllm/vllm-openai", "qwen4")
    assert litellm.verified and litellm.tag == f"v{LITELLM_VERSION}" and litellm.digest == digest(b'{"litellm": 1}')
    assert not postgres.verified and postgres.image == "docker.io/library/postgres"
    after = config.read_bytes().decode()
    for name, ref in (("litellm", litellm), ("postgres", postgres), ("vllm", vllm)):
        assert read(config)[(name, "image")] == f"{ref.image}@{ref.digest}"
    assert f'image = "ghcr.io/berriai/litellm@{litellm.digest}"' in after   # in place, in its table
    new, old = after, text
    for d in (litellm.digest, postgres.digest, vllm.digest):
        new = new.replace(f"@{d}", "")
    for d in (SETTINGS.litellm.image.digest, SETTINGS.litellm.postgres_image.digest, SETTINGS.vllm.image.digest):
        old = old.replace(f"@{d}", "")
    assert new == old   # nothing else in the file changed, its comments included
    verify = [c for c in runner.calls if "verify" in c]
    assert len(verify) == 2 and verify[1][-1] == f"ghcr.io/berriai/litellm@{litellm.digest}"
    assert (tmp_path / "data" / "cosign-3.1.4" / ASSET).read_bytes() == BINARY
    assert "no signature" in (tmp_path / "data" / "cosign-verify.log").read_text()

    dry = tool.pin(reg, runner, config, tmp_path / "data", ["postgres"], write=False)
    assert len(dry) == 1 and not dry[0].changed


def test_pin_refuses_what_it_must(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool, "cosign_asset", lambda: ASSET)
    config = config_copy(tmp_path)
    with pytest.raises(ModelhearthError, match="not COSIGN_CHECKSUMS_SHA256"):
        tool.pin(Registry(), Cosign(), config, tmp_path, ["litellm"], write=False)
    with pytest.raises(SettingsError, match="'ollama' is not an image"):
        tool.pin(Registry(), Cosign(), config, tmp_path, ["ollama"])
    bad = config.read_bytes().decode().replace(f'version = "{LITELLM_VERSION}"', 'version = "1.107.0"')
    config.write_bytes(bad.encode())
    with pytest.raises(ModelhearthError, match="known-malicious"):
        tool.pin(Registry(), Cosign(), config, tmp_path, ["litellm"])


def test_unsigned_litellm_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = Registry()
    trust(monkeypatch, reg)
    config = config_copy(tmp_path)
    with pytest.raises(ModelhearthError, match="Do not use this image"):
        tool.pin(reg, Cosign(verifies=None), config, tmp_path, ["litellm"])
    assert read(config)[("litellm", "image")] == SETTINGS.litellm.image.pinned


def test_a_tampered_cosign_download_is_refused(tmp_path: Path) -> None:
    reg = Registry()
    reg.binary = b"something else"
    with pytest.raises(ModelhearthError, match="doesn't match cosign 3.1.4's checksums file"):
        tool.ensure_cosign(reg, tmp_path, "3.1.4", hashlib.sha256(reg.sums).hexdigest(), asset=ASSET)
    with pytest.raises(ModelhearthError, match="not in cosign"):
        tool.ensure_cosign(reg, tmp_path, "3.1.4", hashlib.sha256(reg.sums).hexdigest(), asset="cosign-plan9-amd64")


def test_changing_one_setting_keeps_the_rest() -> None:
    text = '# c\n[a]\nimage = "old" # note\n[b]\nimage = "other"\n'
    assert tool.changed_text(text, "a.image", "new") == '# c\n[a]\nimage = "new" # note\n[b]\nimage = "other"\n'
    with pytest.raises(SettingsError, match="no c.image"):
        tool.changed_text(text, "c.image", "x")


def test_the_command_says_what_it_did(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[tuple[list[str], bool]] = []

    def fake(http: object, runner: object, defaults: Path, work: Path, images: list[str], *, write: bool) -> list[Any]:
        assert defaults == DEFAULTS
        seen.append((images, write))
        return [tool.PinResult("docker.io/library/postgres", "16", "sha256:" + "a" * 64, False, True)]
    monkeypatch.setattr(tool, "pin", fake)
    assert tool.main(["postgres", "--dry-run"]) == 0
    assert "run without --dry-run to write this one" in capsys.readouterr().out
    assert tool.main([]) == 0
    assert "ok written to the defaults: commit it" in capsys.readouterr().out
    assert seen == [(["postgres"], False), ([], True)]
    monkeypatch.undo()
    assert tool.main(["ollama"]) == 1
    assert capsys.readouterr().err.startswith("FAIL 'ollama' is not an image")
