"""modelhearth pin (the registry API, cosign checked against its pinned checksums file) and the tailnet shares."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from conftest import DEFAULTS, MINE, FakeRunner

from modelhearth import Completed, ModelhearthError, NotRunning, Response, SettingsError, _pin, _tailnet, load_settings
from modelhearth._config import read
from modelhearth._pin import cosign_asset, ensure_cosign, pin, registry_and_path

SETTINGS = load_settings(MINE, environ={})   # at import, before conftest clears the environment
BINARY = b"cosign binary"
ASSET = "cosign-linux-amd64"


def checksums(asset: str = ASSET, binary: bytes = BINARY) -> bytes:
    return f"{hashlib.sha256(binary).hexdigest()}  {asset}\n{'0' * 64}  cosign-other\n".encode()


class Registry:
    """ghcr.io and Docker Hub (anonymous tokens), and cosign's GitHub release."""

    def __init__(self) -> None:
        self.manifests = {("ghcr.io", "berriai/litellm", "v1.108.15"): b'{"litellm": 1}',
                          ("registry-1.docker.io", "library/postgres", "16"): b'{"postgres": 16}',
                          ("registry-1.docker.io", "vllm/vllm-openai", "qwen4"): b'{"vllm": 1}',
                          ("ghcr.io", "open-webui/open-webui", "v0.14.0"): b'{"openwebui": 1}'}
        self.sums = checksums()
        self.binary = BINARY
        self.calls: list[str] = []

    def request(self, method: str, url: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30) -> Response:
        self.calls.append(url)
        if url.startswith(_pin.COSIGN_RELEASES):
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


def digest(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


def test_registry_names() -> None:
    assert registry_and_path("docker.io/library/postgres") == ("registry-1.docker.io", "library/postgres")
    assert registry_and_path("postgres") == ("registry-1.docker.io", "library/postgres")
    assert registry_and_path("ghcr.io/berriai/litellm") == ("ghcr.io", "berriai/litellm")


def test_cosign_assets() -> None:
    assert cosign_asset("win32", "AMD64") == "cosign-windows-amd64.exe"
    assert cosign_asset("linux", "x86_64") == "cosign-linux-amd64"
    assert cosign_asset("darwin", "arm64") == "cosign-darwin-arm64"


def test_pin_writes_every_image_and_keeps_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_pin, "cosign_asset", lambda: ASSET)
    config = config_copy(tmp_path)
    reg = Registry()
    sums = hashlib.sha256(reg.sums).hexdigest()
    text = config.read_bytes().decode().replace(
        f'checksums_sha256 = "{SETTINGS.litellm.cosign.checksums_sha256}"', f'checksums_sha256 = "{sums}"')
    config.write_bytes(text.encode())
    runner = Cosign(verifies=1)
    results = pin(reg, runner, config, tmp_path / "data", write=True)
    vllm, litellm, postgres, owui = results
    assert not vllm.verified and (vllm.image, vllm.tag) == ("vllm/vllm-openai", "qwen4")
    assert not owui.verified and (owui.image, owui.tag) == ("ghcr.io/open-webui/open-webui", "v0.14.0")
    assert litellm.verified and litellm.tag == "v1.108.15" and litellm.digest == digest(b'{"litellm": 1}')
    assert not postgres.verified and postgres.image == "docker.io/library/postgres"
    after = config.read_bytes().decode()
    for name, ref in (("litellm", litellm), ("postgres", postgres), ("vllm", vllm), ("openwebui", owui)):
        assert read(config)[(name, "image")] == f"{ref.image}@{ref.digest}"
    assert f'image = "ghcr.io/berriai/litellm@{litellm.digest}"' in after   # in place, in its table
    new, old = after, text
    for d in (litellm.digest, postgres.digest, vllm.digest, owui.digest):
        new = new.replace(f"@{d}", "")
    for d in (SETTINGS.litellm.image.digest, SETTINGS.litellm.postgres_image.digest, SETTINGS.vllm.image.digest,
              SETTINGS.openwebui.image.digest):
        old = old.replace(f"@{d}", "")
    assert new == old   # nothing else in the file changed, its comments included
    verify = [c for c in runner.calls if "verify" in c]
    assert len(verify) == 2 and verify[1][-1] == f"ghcr.io/berriai/litellm@{litellm.digest}"
    assert (tmp_path / "data" / "bin" / "cosign-3.1.4" / ASSET).read_bytes() == BINARY
    assert "no signature" in (tmp_path / "data" / "cosign-verify.log").read_text()

    dry = pin(reg, runner, config, tmp_path / "data", ["postgres"], write=False)
    assert len(dry) == 1 and not dry[0].changed


def test_pin_refuses_what_it_must(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_pin, "cosign_asset", lambda: ASSET)
    config = config_copy(tmp_path)
    with pytest.raises(ModelhearthError, match="checksums file doesn't match cosign.checksums_sha256"):
        pin(Registry(), Cosign(), config, tmp_path, ["litellm"], write=False)
    with pytest.raises(SettingsError, match="'ollama' is not an image"):
        pin(Registry(), Cosign(), config, tmp_path, ["ollama"])
    bad = config.read_bytes().decode().replace('version = "1.108.15"', 'version = "1.107.0"')
    config.write_bytes(bad.encode())
    with pytest.raises(ModelhearthError, match="known-malicious"):
        pin(Registry(), Cosign(), config, tmp_path, ["litellm"])


def test_unsigned_litellm_is_refused_and_cosign_is_recorded_on_first_use(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_pin, "cosign_asset", lambda: ASSET)
    config = config_copy(tmp_path)
    text = config.read_bytes().decode().replace(
        f'checksums_sha256 = "{SETTINGS.litellm.cosign.checksums_sha256}"', 'checksums_sha256 = ""')
    config.write_bytes(text.encode())
    with pytest.raises(ModelhearthError, match="Do not use this image"):
        pin(Registry(), Cosign(verifies=None), config, tmp_path, ["litellm"])
    recorded = hashlib.sha256(Registry().sums).hexdigest()
    assert read(config)[("cosign", "checksums_sha256")] == recorded
    assert read(config)[("litellm", "image")] == SETTINGS.litellm.image.pinned


def test_a_tampered_cosign_download_is_refused(tmp_path: Path) -> None:
    reg = Registry()
    reg.binary = b"something else"
    with pytest.raises(ModelhearthError, match="doesn't match cosign 3.1.4's checksums file"):
        ensure_cosign(reg, tmp_path, "3.1.4", hashlib.sha256(reg.sums).hexdigest(), asset=ASSET)
    with pytest.raises(ModelhearthError, match="not in cosign"):
        ensure_cosign(reg, tmp_path, "3.1.4", "", asset="cosign-plan9-amd64")


SERVE_STATUS = {
    "TCP": {"4000": {"HTTP": True}, "8443": {"HTTPS": True}, "8444": {"HTTPS": True}},
    "Web": {
        "pc.tail1.ts.net:4000": {"Handlers": {"/v1/": {"Proxy": "http://127.0.0.1:4000/v1/"}}},
        "pc.tail1.ts.net:8443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}},
        "pc.tail1.ts.net:8444": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8100"}}},
    },
}


def test_shares_are_marked_ours() -> None:
    shares = _tailnet.parse_shares(json.dumps(SERVE_STATUS), SETTINGS)
    assert [(s.url, s.target, s.ours) for s in shares] == [
        ("http://pc.tail1.ts.net:4000/v1/", "http://127.0.0.1:4000/v1/", True),
        ("https://pc.tail1.ts.net:8443/", "http://127.0.0.1:3000", True),
        ("https://pc.tail1.ts.net:8444/", "http://127.0.0.1:8100", False),
    ]
    assert _tailnet.parse_shares("not json", SETTINGS) == []


def test_share_and_unshare(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_tailnet, "tailscale_exe", lambda: "tailscale")
    runner = FakeRunner({("tailscale", "serve", "status"): Completed((), 0, json.dumps(SERVE_STATUS), "")})
    ours = _tailnet.share(runner, SETTINGS, openwebui=False)
    assert ("tailscale", "serve", "--bg", "--http=4000", "--set-path=/v1/", "http://127.0.0.1:4000/v1/") in runner.calls
    assert not any("--https=8443" in c for c in runner.calls)
    assert [s.url for s in ours] == ["http://pc.tail1.ts.net:4000/v1/", "https://pc.tail1.ts.net:8443/"]
    _tailnet.unshare(runner, SETTINGS)
    assert ("tailscale", "serve", "--http=4000", "off") in runner.calls
    assert ("tailscale", "serve", "--https=8443", "off") in runner.calls


def test_tailscale_failing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_tailnet, "tailscale_exe", lambda: "tailscale")
    down = FakeRunner({("tailscale", "serve", "status"): Completed((), 1, "", "not running")})
    with pytest.raises(NotRunning, match="is Tailscale running"):
        _tailnet.shares(down, SETTINGS)
    refused = FakeRunner({("tailscale", "serve", "--bg"): Completed((), 1, "", "not signed in")})
    with pytest.raises(ModelhearthError, match="tailscale serve failed"):
        _tailnet.share(refused, SETTINGS)
    mine = tmp_path / "config.toml"
    mine.write_text('[tailnet]\nlitellm_http_port = ""\nopenwebui_https_port = ""\n', encoding="utf-8")
    nothing = load_settings(mine)
    with pytest.raises(ModelhearthError, match="nothing to share"):
        _tailnet.share(FakeRunner(), nothing)
    assert _tailnet.parse_shares("[]", SETTINGS) == []


def test_without_tailscale(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(NotRunning, match="Install Tailscale"):
        _tailnet.tailscale_exe()
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/tailscale")
    assert _tailnet.tailscale_exe() == "/usr/bin/tailscale"
