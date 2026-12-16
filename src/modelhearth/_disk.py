"""How much Docker can still store. In WSL, Docker's disk is a file on a Windows drive that grows as it fills: it can
report more free space than that drive has, so both are looked at."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from ._docker import Docker
from ._errors import CommandFailed, NotRunning

# The disk Docker keeps its data on, then the system's: each one's device, used bytes and free bytes
SCRIPT = 'd=$(docker info --format "{{.DockerRootDir}}") && df -B1 --output=source,used,avail "$d" / | tail -n +2'
# A disk's file on Windows: (its size, the free bytes on its drive)
DiskFile = tuple[int, int]


def free_bytes(docker: Docker, disk_file: Callable[[str], DiskFile | None] | None = None) -> int | None:
    """What can still be stored where Docker keeps its data, or None when it can't be told. disk_file: finds a WSL
    distro's disk file ("" for Docker Desktop's)."""
    disk_file = disk_file or windows_disk_file
    if docker.platform == "win32" and docker.mode == "native":
        desktop = disk_file("")
        return desktop[1] if desktop else None
    try:
        done = docker.on_host(["sh", "-c", SCRIPT], check=False, timeout=60)
        disks = [(source, int(used), int(avail)) for source, used, avail in
                 (line.split() for line in done.stdout.splitlines())]
    except (OSError, ValueError, CommandFailed, NotRunning):
        return None
    if not done.ok or len(disks) != 2:
        return None
    (device, used, free), system = disks
    # Docker's data on another disk than the distro's own: which file that is can't be told
    found = disk_file(docker.distro) if docker.mode == "wsl" and device == system[0] else None
    if found is None:
        return free
    size, drive = found
    return min(free, drive + max(0, size - used))    # what the file has room for already doesn't need the drive


def windows_disk_file(distro: str) -> DiskFile | None:
    """The file that holds a WSL distro's disk, or Docker Desktop's for ""."""
    path = _distro_disk(distro) if distro else \
        Path(os.environ.get("LOCALAPPDATA", "")) / "Docker" / "wsl" / "disk" / "docker_data.vhdx"
    try:
        return (path.stat().st_size, shutil.disk_usage(path.parent).free) if path else None
    except OSError:
        return None


def _distro_disk(distro: str) -> Path | None:
    """Where Windows says the distro's disk file is."""
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Lxss") as all_:
                for i in range(winreg.QueryInfoKey(all_)[0]):
                    with winreg.OpenKey(all_, winreg.EnumKey(all_, i)) as key:
                        values = {name: value for name, value, _ in
                                  (winreg.EnumValue(key, n) for n in range(winreg.QueryInfoKey(key)[1]))}
                    if str(values.get("DistributionName", "")).lower() == distro.lower():
                        folder = str(values.get("BasePath", "")).removeprefix("\\\\?\\")
                        return Path(folder) / str(values.get("VhdFileName") or "ext4.vhdx") if folder else None
        except OSError:
            return None
    return None
