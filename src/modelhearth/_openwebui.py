"""Installs Open WebUI, a chat page in the browser, as an app of its own: its Compose project, volume and folder are not
modelhearth's, and after the install nothing here looks at them again. modelhearth setup offers it at the end."""

from __future__ import annotations

import os
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ._docker import Docker
from ._errors import NotRunning
from ._http import Http, answers
from ._local import MARGIN, Ask, gb
from ._paths import write_private
from ._project import APPS_PAGE, payload
from ._report import Report

COMMAND = "modelhearth setup --open-webui"
KEY = "openwebui"                  # its key's name in the user's config.toml
PROJECT = "open-webui"             # its compose project, and its folder in the user's home
URL = "http://localhost:3000"
COMPOSE_FILE, ENV_FILE = "compose.yaml", ".env"
DOWNLOAD, DISK = "1.5 GB", 6 * 10**9
HELP = f"{APPS_PAGE}#open-webui"
DECLINED = "open-webui-declined"   # in modelhearth's home folder: the user said no to the offer
# Any Open WebUI, however it was installed: by its container's name, image or project
_ANY = re.compile(r"open-?webui", re.IGNORECASE)


class Folder:
    """~/open-webui where Docker runs: in the WSL distro, or on this computer. Only the user can read what's in it."""

    def __init__(self, docker: Docker, home: Path) -> None:
        self._docker = docker
        self._here = home / PROJECT

    def look(self) -> tuple[str, list[str]]:
        """Its path there, and the names of what is in it: none when it isn't there."""
        if self._docker.mode == "wsl":
            out = self._docker.on_host(["sh", "-c", f'd="$HOME/{PROJECT}"; echo "$d"; ls -A "$d" 2>/dev/null; true'])
            path, *names = out.stdout.splitlines()
            return path, names
        if self._here.is_dir():
            return str(self._here), sorted(p.name for p in self._here.iterdir())
        return str(self._here), [self._here.name] if self._here.exists() else []

    def read(self, name: str) -> str:
        if self._docker.mode == "wsl":
            return self._docker.on_host(["sh", "-c", f'cat "$HOME/{PROJECT}/{name}"']).stdout
        return (self._here / name).read_text(encoding="utf-8")

    def write(self, name: str, text: str) -> None:
        """The text goes in on stdin: a command line can be seen by others."""
        if self._docker.mode == "wsl":
            self._docker.on_host(["sh", "-c", f'umask 077 && mkdir -p "$HOME/{PROJECT}" && cd "$HOME/{PROJECT}" && '
                                  f'cat > "{name}.tmp" && mv "{name}.tmp" "{name}"'], input=text)
        else:
            write_private(self._here / name, text)


@dataclass(frozen=True)
class Found:
    """What this computer has of it.

    installed: by setup, with a container. unfinished: setup's files, without one. another: one that setup didn't
    install. data: only the volume of an earlier one. folder: something else has its folder's name.
    """

    what: Literal["nothing", "installed", "unfinished", "another", "data", "folder"]
    container: str = ""
    running: bool = False


class OpenWebUI:
    """home: the user's home folder on this computer. data_dir: modelhearth's. free: how many bytes Docker can still
    store, None when it can't be told."""

    def __init__(self, docker: Docker, http: Http, *, home: Path, data_dir: Path, free: Callable[[], int | None],
                 sleep: Callable[[float], None]) -> None:
        self._docker = docker
        self._http = http
        self._folder = Folder(docker, home)
        self._declined = data_dir / DECLINED
        self._free = free
        self._sleep = sleep

    def find(self) -> Found:
        path, names = self._folder.look()
        ours = COMPOSE_FILE in names and "modelhearth" in self._folder.read(COMPOSE_FILE)
        form = "\t".join(["{{.Names}}", "{{.Image}}", "{{.State}}", '{{.Label "com.docker.compose.project"}}',
                          '{{.Label "com.docker.compose.project.working_dir"}}'])
        another = None
        for line in self._docker.run(["ps", "--all", "--format", form]).stdout.splitlines():
            name, image, state, project, folder = (line.split("\t") + [""] * 4)[:5]
            if ours and project == PROJECT and os.path.normcase(folder) == os.path.normcase(path):
                return Found("installed", name, state == "running")
            if another is None and any(_ANY.search(text) for text in (name, image, project)):
                another = Found("another", name, state == "running")
        if another is not None:
            return another
        if ours:
            return Found("unfinished")
        if names:
            return Found("folder")
        return Found("data" if self._docker.inspect("volume", f"{PROJECT}_data") else "nothing")

    def wanted(self, gateway_up: bool, ask: Ask, r: Report) -> bool:
        """The offer at the end of setup. Nobody is asked twice, or asked about one they have."""
        if self._declined.is_file() or self.find().what != "nothing":
            return False
        if not gateway_up:
            r.say(f"for a chat page in your browser (Open WebUI), after modelhearth start: {COMMAND}")
            return False
        answer = ask(f"Install Open WebUI, a chat page in your browser? It's an app of its own, which you update and "
                     f"back up yourself. The download is about {DOWNLOAD}, and takes {gb(DISK)} on the disk.")
        if answer is False:
            write_private(self._declined, "You said no to Open WebUI, so modelhearth setup doesn't offer it again. To "
                                          f"install it: {COMMAND}\n")
            r.say(f"to install it later: {COMMAND}")
        return bool(answer)

    def can_install(self, r: Report) -> bool:
        """Whether there is something to install, and room for it. One that is there is left alone."""
        r.section("Open WebUI")
        found = self.find()
        path, _ = self._folder.look()
        volume = f"{PROJECT}_data"
        match found.what:
            case "installed":
                r.good(f"installed already, in {path}: left as it is")
                if not found.running:
                    r.say(f"it isn't running. To start it, where Docker runs: docker start {found.container}")
                return False
            case "another":
                r.warn(f"this computer has an Open WebUI already (the container {found.container}), which setup leaves "
                       f"alone. To connect it to modelhearth: {HELP}")
                return False
            case "folder":
                r.bad(f"{path} is there already and isn't from modelhearth. Rename it, then run {COMMAND} again")
                return False
            case "data":
                r.bad(f"the volume {volume} has the accounts and chats of an earlier Open WebUI, and its folder is "
                      f"gone. To go on with those, install it by hand ({HELP}). To delete them and start over: docker "
                      f"volume rm {volume}, then {COMMAND}")
                return False
        if self._taken():
            r.bad(f"another program answers on {URL}, the address Open WebUI uses. Stop it, then run {COMMAND} again")
            return False
        free = self._free()
        if free is not None and free < DISK + MARGIN:
            r.bad(f"not enough disk space: this needs {gb(DISK)}, and {gb(free)} is free where Docker keeps its data")
            return False
        return True

    def _taken(self) -> bool:
        try:
            self._http.request("GET", URL, timeout=5)
        except NotRunning:
            return False
        return True

    def install(self, key: Callable[[], str], gateway_port: int, r: Report) -> None:
        """After can_install, with the gateway running. key: makes its key, or gives the one it has. An install that
        stopped halfway keeps the files it wrote."""
        path, names = self._folder.look()
        if COMPOSE_FILE not in names:
            self._folder.write(COMPOSE_FILE, payload("compose.open-webui.yaml").replace(
                "//litellm:4000/", f"//litellm:{gateway_port}/"))
        if ENV_FILE not in names:
            self._folder.write(ENV_FILE, f"OPENAI_API_KEY={key()}\nWEBUI_SECRET_KEY={secrets.token_hex(32)}\n")
        r.good(f"its files are in {path}" + (f" in {self._docker.distro}" if self._docker.mode == "wsl" else ""))
        if self._docker.interactive(["compose", "-f", f"{path}/{COMPOSE_FILE}", "up", "-d"]) != 0:
            r.bad("Docker couldn't start it: see its message above")
            return
        r.say("waiting until it answers (the first start takes a minute)")
        for _ in range(150):
            if answers(self._http, f"{URL}/health"):
                break
            self._sleep(2)
        else:
            r.bad(f"it doesn't answer on {URL} yet. Its log, where Docker runs: docker compose -f "
                  f"{path}/{COMPOSE_FILE} logs")
            return
        r.good(f"Open WebUI runs on {URL}")
        r.say("open it and create your account now: the first account is the administrator, whoever makes it")
        r.say(f"updating, backing up and removing it: {HELP}")
