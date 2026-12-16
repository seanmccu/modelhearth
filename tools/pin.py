"""For maintainers: pins the stack's images (vLLM, LiteLLM, Postgres) by digest in the package's defaults/config.toml,
and checks LiteLLM's cosign signature, the only one of them that is signed. Digests come from the registry's API, so no
Docker is needed. It isn't part of the package.

    uv run python tools/pin.py [--dry-run] [vllm] [litellm] [postgres]       (in the project's folder; default: all)

A valid signature proves the image came from LiteLLM's release pipeline. It does NOT prove the image is clean: in
October 2026 that pipeline itself signed the malicious 1.107.0. The real defenses are the 14-day soak before
choosing a version and the digest pin that stops a moved tag from reaching you.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform as platform_mod
import re
import sys
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelhearth._config import Key, key_of, read
from modelhearth._errors import ModelhearthError, SettingsError
from modelhearth._http import Http, Response, UrllibHttp
from modelhearth._runner import Runner, SubprocessRunner

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = ROOT / "src" / "modelhearth" / "defaults" / "config.toml"
WORK = ROOT / ".build" / "pin"      # cosign and its log (git-ignored)

# cosign, which checks LiteLLM's signature. The sha256 is of the release's cosign_checksums.txt, which lists every
# system's binary; each download must match it. Change both together.
COSIGN_VERSION = "3.1.4"
COSIGN_CHECKSUMS_SHA256 = "e70e59b328d52949b3a9ae3e0d04721ea8f380c4e91c28197aa91df02afbf4c0"

# A multi-platform index first: its digest is what `docker buildx imagetools inspect` shows and what Docker pulls
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])
POSTGRES_REPO = "docker.io/library/postgres"
IMAGES = ("vllm", "litellm", "postgres")
VLLM_REPO = "vllm/vllm-openai"

# Known-malicious releases, and the image index digest LiteLLM published for the 1.107.0 incident
BAD_VERSIONS = ("1.82.7", "1.82.8", "1.107.0")
BAD_DIGESTS = ("sha256:1bbcb1443bc962e45f5aad53fe3d2c30600e0379715fb6c664cdd3ac126c339e",)
# How LiteLLM signs depends on the release date (docs.litellm.ai/docs/proxy/docker_image_security):
#   since Nov 15, 2026: keyless, by their GitHub release workflow (identity below)
#   Oct 24 - Nov 15, 2026: key at commit e82a3c6     before Oct 21, 2026: key at commit 0112e53
# Keys are fetched from fixed commits, never a branch. The first method that verifies wins.
KEYLESS_ID = "https://github.com/BerriAI/project-releaser/.github/workflows/release.yml@refs/heads/main"
KEYLESS_ISSUER = "https://token.actions.githubusercontent.com"
SIGNERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (f"keyless by {KEYLESS_ID}", ("--certificate-identity", KEYLESS_ID, "--certificate-oidc-issuer", KEYLESS_ISSUER)),
    ("with LiteLLM's Oct-Nov 2026 release key (e82a3c6)",
     ("--key", "https://raw.githubusercontent.com/BerriAI/litellm/e82a3c646908ba0a6ee0beddc4310d7a6cac4065/cosign.pub")),
    ("with LiteLLM's pre-October 2026 release key (0112e53)",
     ("--key", "https://raw.githubusercontent.com/BerriAI/litellm/0112e53046018d726492c814b3644b7d376029d0/cosign.pub")),
)
COSIGN_RELEASES = "https://github.com/sigstore/cosign/releases/download"


def registry_and_path(repo: str) -> tuple[str, str]:
    """docker.io/library/postgres -> (registry-1.docker.io, library/postgres)."""
    first, _, rest = repo.partition("/")
    if not rest or ("." not in first and ":" not in first and first != "localhost"):
        first, rest = "docker.io", repo   # no registry named: Docker Hub
    if first == "docker.io":
        first = "registry-1.docker.io"
        if "/" not in rest:
            rest = f"library/{rest}"
    return first, rest


def _header(answer: Response, name: str) -> str:
    return next((v for k, v in answer.headers.items() if k.lower() == name.lower()), "")


def _token(http: Http, challenge: str, path: str) -> str:
    """An anonymous pull token, from the realm a 401's WWW-Authenticate: Bearer realm=...,service=... names."""
    fields = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
    realm = fields.get("realm", "")
    if not challenge.lower().startswith("bearer") or not realm.startswith("https://"):
        raise ModelhearthError(f"the registry wants a sign-in this tool can't do: {challenge or 'no challenge'}")
    query = {"scope": fields.get("scope") or f"repository:{path}:pull"}
    if "service" in fields:
        query["service"] = fields["service"]
    answer = http.request("GET", f"{realm}?{urllib.parse.urlencode(query)}", timeout=30)
    data = answer.json() if answer.ok else None
    token = (data.get("token") or data.get("access_token")) if isinstance(data, dict) else None
    if not token:
        raise ModelhearthError(f"no pull token from {realm}: HTTP {answer.status}")
    return str(token)


def resolve_digest(http: Http, repo: str, tag: str) -> str | None:
    """The digest a tag points to now, checked against the manifest's own bytes. None when there is no such tag."""
    registry, path = registry_and_path(repo)
    url = f"https://{registry}/v2/{path}/manifests/{urllib.parse.quote(tag, safe='')}"
    headers = {"Accept": ACCEPT}
    answer = http.request("GET", url, headers=headers, timeout=60)
    if answer.status == 401:
        headers["Authorization"] = f"Bearer {_token(http, _header(answer, 'WWW-Authenticate'), path)}"
        answer = http.request("GET", url, headers=headers, timeout=60)
    if answer.status == 404:
        return None
    if not answer.ok:
        raise ModelhearthError(f"{repo}:{tag}: the registry answered HTTP {answer.status}: {answer.text[:300]}")
    digest = "sha256:" + hashlib.sha256(answer.body).hexdigest()
    said = _header(answer, "Docker-Content-Digest")
    if said and said != digest:
        raise ModelhearthError(f"{repo}:{tag}: the registry says {said} but the manifest it sent is {digest}")
    return digest


Values = dict[Key, Any]


@dataclass(frozen=True)
class PinResult:
    image: str
    tag: str
    digest: str
    verified: bool           # the cosign signature was checked
    changed: bool            # the defaults had a different digest


def changed_text(text: str, setting: str, value: str) -> str:
    """The defaults file's text with one string setting (a dotted name, like litellm.image) changed in place, keeping
    the rest, its comments included. The setting must be there, as key = "value" in its table."""
    *tables, name = key_of(setting)
    lines = text.split("\n")
    table: tuple[str, ...] = ()
    for i, line in enumerate(lines):
        header = re.fullmatch(r"\s*\[([^\[\]]+)\]\s*(#.*)?", line)
        if header:
            table = key_of(header.group(1).strip().replace('"', ""))
            continue
        match = re.fullmatch(r'(\s*' + re.escape(name) + r'\s*=\s*)"[^"]*"(.*)', line)
        if match and table == tuple(tables):
            lines[i] = f'{match.group(1)}{json.dumps(value)}{match.group(2)}'
            return "\n".join(lines)
    raise SettingsError([f"the defaults have no {setting} to change"])


def _text(values: Values, name: str) -> str:
    value = values.get(key_of(name), "")
    return str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""


def cosign_asset(platform: str = sys.platform, machine: str | None = None) -> str:
    """The cosign release file for this computer."""
    arch = (machine or platform_mod.machine()).lower()
    arch = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(arch, arch)
    system = {"win32": "windows", "darwin": "darwin"}.get(platform, "linux")
    return f"cosign-{system}-{arch}" + (".exe" if system == "windows" else "")


def _download(http: Http, url: str) -> bytes:
    answer = http.request("GET", url, headers={"Accept": "application/octet-stream"}, timeout=600)
    if not answer.ok:
        raise ModelhearthError(f"download failed: {url} (HTTP {answer.status})")
    return answer.body


def ensure_cosign(http: Http, work: Path, version: str, checksums_sha256: str, *, asset: str | None = None) -> Path:
    """cosign VERSION for this computer in the work folder, checked against the release's checksums file, which must
    have this sha256."""
    asset = asset or cosign_asset()
    base = f"{COSIGN_RELEASES}/v{version}"
    checksums = _download(http, f"{base}/cosign_checksums.txt")
    got = hashlib.sha256(checksums).hexdigest()
    if got != checksums_sha256:
        raise ModelhearthError(f"cosign {version}'s checksums file has sha256 {got}, not COSIGN_CHECKSUMS_SHA256. If "
                               "you changed COSIGN_VERSION, check that value against the release and set it too.")
    want = next((line.split()[0] for line in checksums.decode("utf-8", "replace").splitlines()
                 if len(line.split()) == 2 and line.split()[1].lstrip("*") == asset), "")
    if not want:
        raise ModelhearthError(f"{asset} is not in cosign {version}'s checksums file")
    path = work / f"cosign-{version}" / asset
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == want:
        return path
    binary = _download(http, f"{base}/{asset}")
    if hashlib.sha256(binary).hexdigest() != want:
        raise ModelhearthError(f"the {asset} download doesn't match cosign {version}'s checksums file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(binary)
    path.chmod(0o755)
    return path


def verify(runner: Runner, cosign: Path, image: str, log: Path) -> str | None:
    """Which of LiteLLM's signing methods verifies the image, or None. What cosign said goes to log."""
    lines: list[str] = []
    try:
        for label, args in SIGNERS:
            done = runner.run([str(cosign), "verify", *args, image], check=False, timeout=300)
            lines.append(f"--- {label}\n{done.stderr.strip()}\n")
            if done.ok:
                return label
        return None
    finally:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(lines), encoding="utf-8")


def pin(http: Http, runner: Runner, defaults: Path, work: Path, images: Sequence[str] = (), *,
        write: bool = True) -> list[PinResult]:
    """Resolves the images' tags to digests (all of them when none is named), checks LiteLLM's signature,
    and with write puts them in the defaults file. Reads the file itself, so it works before the images are pinned,
    when the settings don't load yet."""
    wanted = list(images) or list(IMAGES)
    for name in wanted:
        if name not in IMAGES:
            raise SettingsError([f"'{name}' is not an image: use {', '.join(IMAGES)}"])
    values = read(defaults)
    results: list[PinResult] = []
    for name in IMAGES:
        if name not in wanted:
            continue
        if name == "litellm":
            results.append(_pin_litellm(http, runner, defaults, work, values, write))
        elif name == "vllm":
            # It publishes no signatures. Its tag is one its project names for a model (qwen4)
            tag = _text(values, "vllm.image_tag")
            repo = _text(values, "vllm.image").split("@")[0].strip() or VLLM_REPO
            if not tag:
                raise SettingsError([f"{defaults} needs vllm.image_tag"])
            digest = resolve_digest(http, repo, tag)
            if digest is None:
                raise ModelhearthError(f"{repo}:{tag} doesn't exist")
            results.append(_result(defaults, values, "vllm.image", repo, tag, digest, False, write))
        else:
            tag = _text(values, "postgres.version")
            if not tag:
                raise SettingsError([f"{defaults} needs postgres.version"])
            digest = resolve_digest(http, POSTGRES_REPO, tag)
            if digest is None:
                raise ModelhearthError(f"{POSTGRES_REPO}:{tag} doesn't exist")
            results.append(_result(defaults, values, "postgres.image", POSTGRES_REPO, tag, digest, False, write))
    return results


def _result(defaults: Path, values: Values, setting: str, repo: str, tag: str, digest: str, verified: bool,
            write: bool) -> PinResult:
    changed = _text(values, setting) != f"{repo}@{digest}"
    if write and changed:
        text = defaults.read_bytes().decode("utf-8")
        defaults.write_bytes(changed_text(text, setting, f"{repo}@{digest}").encode("utf-8"))
    return PinResult(repo, tag, digest, verified, changed)


def _pin_litellm(http: Http, runner: Runner, defaults: Path, work: Path, values: Values, write: bool) -> PinResult:
    version = _text(values, "litellm.version")
    repo = _text(values, "litellm.image_repo")
    if not version or not repo:
        raise SettingsError([f"{defaults} needs litellm.version and litellm.image_repo"])
    if version in BAD_VERSIONS:
        raise ModelhearthError(f"litellm.version {version} is a known-malicious release")
    found = next(((tag, d) for tag in (f"v{version}", version) if (d := resolve_digest(http, repo, tag))), None)
    if found is None:
        raise ModelhearthError(f"{repo} has no tag v{version} (or {version})")
    tag, digest = found
    if digest in BAD_DIGESTS:
        raise ModelhearthError(f"{repo}@{digest} is the known-malicious 1.107.0 image")
    cosign = ensure_cosign(http, work, COSIGN_VERSION, COSIGN_CHECKSUMS_SHA256)
    log = work / "cosign-verify.log"
    if verify(runner, cosign, f"{repo}@{digest}", log) is None:
        raise ModelhearthError(f"no LiteLLM signature verified for {repo}@{digest} (all three methods; details: "
                               f"{log}). Do not use this image.")
    return _result(defaults, values, "litellm.image", repo, tag, digest, True, write)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tools/pin.py", description="Resolve the stack's image tags to digests, check "
                                "LiteLLM's signature, and write them to the package's defaults/config.toml.")
    p.add_argument("images", nargs="*", metavar="IMAGE", help=f"{', '.join(IMAGES)} (default: all)")
    p.add_argument("--dry-run", action="store_true", help="print the digests, don't write them")
    args = p.parse_args(argv)
    write = not args.dry_run
    try:
        results = pin(UrllibHttp(), SubprocessRunner(), DEFAULTS, WORK, args.images, write=write)
    except ModelhearthError as e:
        print(f"FAIL {e}", file=sys.stderr)
        return 1
    for r in results:
        print(f"{r.image}:{r.tag} is {r.digest}" + (" (signature verified)" if r.verified else ""))
        if not r.changed:
            print("    ok the defaults already pin it")
        elif write:
            print("    ok written to the defaults: commit it")
        else:
            print("    !! the defaults pin another digest; run without --dry-run to write this one")
    return 0


if __name__ == "__main__":
    sys.exit(main())
