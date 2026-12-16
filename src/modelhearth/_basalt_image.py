"""Basalt's container image. Basalt publishes none, so modelhearth builds one where Docker runs, from
payload/basalt.Dockerfile and the pins in [basalt] (defaults/config.toml): the release by sha256, the images it is
built with by digest, Python by exact version. The image's tag names them all, so a changed pin is another image.
"""

from __future__ import annotations

import hashlib
from importlib.resources import files

from ._docker import Docker
from ._report import Report
from ._settings import Settings

REPO = "modelhearth-basalt"     # a local name: the image is never pushed or pulled


def dockerfile() -> str:
    return files("modelhearth").joinpath("payload/basalt.Dockerfile").read_text(encoding="utf-8")


def build_args(settings: Settings) -> dict[str, str]:
    """The Dockerfile's ARGs: every pin it takes."""
    b = settings.basalt
    return {"BASE_IMAGE": b.base.pinned, "UV_IMAGE": b.uv.pinned, "VERSION": b.version,
            "RELEASE_SHA256": b.release_sha256, "PYTHON_VERSION": b.python_version}


def image_name(settings: Settings) -> str:
    """modelhearth-basalt:<version>-<hash of the Dockerfile and its pins>."""
    made_from = "\n".join([*(f"{k}={v}" for k, v in build_args(settings).items()), dockerfile()])
    return f"{REPO}:{settings.basalt.version}-{hashlib.sha256(made_from.encode('utf-8')).hexdigest()[:12]}"


def ensure_image(settings: Settings, docker: Docker, r: Report) -> bool:
    """Builds the image unless it is here already. Returns whether it is here now; if not, the report has a
    failure line."""
    image = image_name(settings)
    r.section(f"Basalt {settings.basalt.version}'s image")
    if docker.inspect("image", image) is not None:
        r.good(f"{image} is here")
        return True
    if not docker.run(["buildx", "version"], check=False, timeout=60).ok:
        r.bad("Docker has no buildx here, which builds the image: install it (the package docker-buildx-plugin, or "
              "docker-buildx with a distro's own Docker), then run this again")
        return False
    r.say(f"building {image} (downloads ~2 GB the first time)")
    code = docker.build(image, dockerfile(), build_args(settings))
    if code != 0:
        r.bad(f"couldn't build {image} (docker build's exit code {code}): see its messages above")
        return False
    r.good(f"built {image}")
    return True
