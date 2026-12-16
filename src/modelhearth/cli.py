"""The modelhearth command. Only this module prints, reads the terminal or exits; the rest is a library."""

from __future__ import annotations

import argparse
import getpass
import io
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TextIO

from . import _config, _models, _pin, _starter, _userconfig
from ._errors import ModelhearthError, NotRunning, SettingsError
from ._http import UrllibHttp
from ._paths import home_dir
from ._report import Level, Line, Report
from ._runner import SubprocessRunner
from ._settings import APP_NAME, CONFIG_ENV_VAR, DEFAULTS, ENV_PREFIX, HOME_ENV_VAR, Part, Settings, load_settings
from ._stack import Stack
from ._types import PinResult

PROG = "modelhearth"
PARTS = [p.value for p in Part]


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(PROG)
    except PackageNotFoundError:
        return "0+unknown"


def _skip_list(text: str) -> list[str]:
    names = [n for n in text.replace(" ", ",").split(",") if n]
    for name in names:
        if name not in PARTS:
            raise argparse.ArgumentTypeError(f"'{name}' is not a part: use {', '.join(PARTS)}")
    return names


def _skip(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--skip", type=_skip_list, default=[], metavar="PARTS",
                        help=f"leave these out, comma-separated ({','.join(PARTS)})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG,
        description="A local AI stack in Docker: a local model on an NVIDIA GPU, and LiteLLM as the gateway to local "
                    "and cloud models. Optional: Open WebUI, a chat app, and sharing on your tailnet with Tailscale.",
        epilog="Parts: model (the local model), litellm (with its Postgres), openwebui (optional: setup --openwebui no "
               "turns it off, and the commands then leave it out).")
    p.add_argument("--config", type=Path, metavar="FILE",
                   help=f"your config.toml, read on top of the defaults (default: {CONFIG_ENV_VAR}, else "
                        f"~/.{APP_NAME}/config.toml when there is one)")
    # Another defaults file (the defaults and pins), for tests and maintainers; pin writes it
    p.add_argument("--defaults", type=Path, metavar="PATH", help=argparse.SUPPRESS)
    p.add_argument("--quiet", action="store_true", help="print only !! and FAIL lines")
    p.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    sub = p.add_subparsers(dest="command", metavar="<command>", required=True)

    def cmd(name: str, help: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help, description=help[0].upper() + help[1:] + ".")

    c = cmd("setup", "check and install what this computer needs, pull the images, download the model")
    c.add_argument("--skip-model", action="store_true", help="don't download the model")
    c.add_argument("--models", choices=["local", "cloud"],
                   help="local: the local model (an NVIDIA GPU); cloud: cloud models only, with a starter "
                        "config.toml and models.toml. Asked on a first setup in a terminal when left out")
    c.add_argument("--openwebui", choices=["yes", "no"],
                   help="whether to run Open WebUI, the optional chat app: written to your config.toml when it changes "
                        "the setting. Asked on a first setup in a terminal when left out")
    _skip(cmd("start", "start the parts and wait until they answer"))
    _skip(cmd("stop", "stop the parts (their data stays)"))
    c = cmd("status", "one line per part, and the tailnet shares")
    c.add_argument("--json", action="store_true", help="as JSON")
    _skip(cmd("test", "check each part, the cloud models and the client keys"))
    c = cmd("logs", "a part's log")
    c.add_argument("part", choices=PARTS)
    c.add_argument("--follow", action="store_true", help="keep printing new lines")
    c.add_argument("--tail", type=int, default=200, help="lines from the end to start with (default: 200)")
    c.add_argument("--activity", action="store_true", help="model: one line per request with its speed")
    c = cmd("restart", "recreate one part, e.g. after changing the model list")
    c.add_argument("part", choices=PARTS)
    c = cmd("use", "switch to another local model in the model list (no name: list them)")
    c.add_argument("name", nargs="?", metavar="MODEL", help="its name in the model list, like local/qwen4-35b-a3b; "
                   "downloads it if needed, sets [model] use in your config.toml, restarts the local model and LiteLLM")
    c = cmd("key", "print a client's LiteLLM key (several names: one name=key line each)")
    c.add_argument("names", nargs="+", metavar="name", help="a client, as in [litellm.keys.<name>]")
    cmd("sync-keys", "make the missing client keys and apply each key's models (start does it too)")
    cmd("openrouter-key", "store OpenRouter's API key for the cloud models (piped in, or typed without showing it)")
    c = cmd("share", "share LiteLLM's /v1, and Open WebUI when it's on, on the tailnet (optional: needs Tailscale)")
    which = c.add_mutually_exclusive_group()
    which.add_argument("--stop", action="store_true", help="stop sharing")
    which.add_argument("--status", action="store_true", help="list every share on this computer")
    c.add_argument("--no-openwebui", action="store_true", help="share LiteLLM only")
    c = cmd("backup", "save Open WebUI's data to a zip")
    c.add_argument("--to", type=Path, metavar="DIR", help="folder for the zip (default: ~/openwebui-backups)")
    c = cmd("restore", "replace Open WebUI's data with a backup (what it replaces is backed up first)")
    c.add_argument("zip", type=Path)
    c = cmd("pin", "for maintainers: resolve image tags to digests, check signatures, write them to the package's "
                   "defaults/config.toml")
    c.add_argument("images", nargs="*", metavar="IMAGE", help="vllm, litellm, postgres or openwebui "
                   "(default: all four)")
    c.add_argument("--dry-run", action="store_true", help="print the digests, don't write them")
    c = cmd("bench", "benchmark the running local model: writing speed with one, two and four requests at once, and "
            "prompt reading")
    c.add_argument("kind", nargs="?", choices=["all", "decode", "prefill"], default="all")
    c = cmd("config", "print the settings this tool reads, checked")
    c.add_argument("--json", action="store_true", help="as JSON")
    c = cmd("opencode", "OpenCode's config for the gateway, made from the model list (no key in it)")
    c.add_argument("--key", metavar="NAME", help="only the models this client key may use (default: all)")
    c.add_argument("--out", type=Path, metavar="FILE", help="write it there (UTF-8) instead of printing it")
    return p


class Printer:
    def __init__(self, out: TextIO, quiet: bool) -> None:
        self.out = out
        self.quiet = quiet

    def __call__(self, line: Line) -> None:
        if self.quiet and line.level not in (Level.WARN, Level.FAIL):
            return
        print(line.render(), file=self.out, flush=True)


def plain(value: Any) -> Any:
    """Settings and results as JSON-friendly values."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(plain(k)): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


# The commands that say first which settings they run with: on the user's PC, the defaults alone would be wrong
SAY_SETTINGS = ("setup", "start", "status", "test")


def _print_settings(settings: Settings, out: TextIO) -> None:
    if settings.config is None:
        home = home_dir(APP_NAME, HOME_ENV_VAR) / _config.CONFIG_NAME
        print(f"settings: the defaults in {settings.defaults} (no {home}, --config or {CONFIG_ENV_VAR})", file=out)
    else:
        print(f"settings: {settings.config} on top of the defaults in {settings.defaults}", file=out)


def _print_config(settings: Settings, as_json: bool, out: TextIO) -> None:
    data = plain(settings)
    if as_json:
        print(json.dumps(data, indent=2), file=out)
        return

    def walk(value: dict[str, Any], indent: str, first: str = "") -> None:
        for i, (key, item) in enumerate(value.items()):
            lead = first if i == 0 and first else indent
            if isinstance(item, dict):
                print(f"{lead}{key}:", file=out)
                walk(item, indent + "  ")
            elif isinstance(item, list) and item and isinstance(item[0], dict):
                print(f"{lead}{key}:", file=out)
                for entry in item:
                    walk(entry, indent + "    ", indent + "  - ")
            else:
                shown = " ".join(map(str, item)) if isinstance(item, list) else ("" if item is None else item)
                print(f"{lead}{key}: {shown}".rstrip(), file=out)
    walk(data, "")


def _print_local_models(settings: Settings, out: TextIO) -> None:
    """Every local model in the model list, the one in use marked."""
    local = [m for m in settings.litellm.models if not m.cloud]
    if not local:
        print(f"{settings.litellm.models_file} has no local model (cloud-only)", file=out)
    for m in local:
        print(f"{'*' if m == settings.local_model else ' '} {m.name:32} {m.title} on {m.engine}, context {m.context}",
              file=out)


def _opencode(settings: Settings, key: str | None, path: Path | None, out: TextIO) -> int:
    models = settings.offered
    if key is not None:
        client = settings.litellm.client(key)
        if client is None:
            names = " ".join(c.name for c in settings.litellm.clients)
            raise SettingsError([f"'{key}' is not a client key (litellm.keys has {names})"])
        models = tuple(m for m in models if m.name in settings.key_models(client))
    text = _models.opencode_config(models, f"http://localhost:{settings.litellm.port}/v1")
    if path is None:
        out.write(text)
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))   # no byte order mark, LF
    print(f"    ok wrote {path} ({len(models)} models); the key comes from LITELLM_API_KEY", file=out)
    return 0


def _print_pins(results: list[PinResult], write: bool, out: TextIO) -> None:
    for r in results:
        print(f"{r.image}:{r.tag} is {r.digest}" + (" (signature verified)" if r.verified else ""), file=out)
        if r.changed:
            print("    !! the defaults pin another digest; run without --dry-run to write this one" if not write
                  else "    ok written to the defaults: commit it", file=out)
        else:
            print("    ok the defaults already pin it", file=out)


def _interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def _on_a_mac() -> bool:
    return sys.platform == "darwin"


def _read_secret(prompt: str) -> str:
    """Piped in, or typed without showing it."""
    if _interactive():
        return getpass.getpass(f"{prompt}: ")
    # As bytes: Windows PowerShell pipes UTF-8 with a byte order mark, which the console's code page would mangle
    return sys.stdin.buffer.read().decode("utf-8-sig", errors="replace").strip()


def _defaults(args: argparse.Namespace) -> Path:
    return args.defaults.resolve() if args.defaults else DEFAULTS


def _ask(question: str, prompt: str, answers: dict[str, str], out: TextIO) -> str:
    """Asks until the reply is one of answers, and returns what that one stands for."""
    print(question, file=out)
    while True:
        reply = input(prompt).strip().lower()
        if reply in answers:
            return answers[reply]


def _setup_settings(args: argparse.Namespace, out: TextIO) -> tuple[Settings, bool]:
    """setup's questions, asked only on a first setup (no config.toml of the user's found) in a terminal:
    - the local model, or cloud models only with a starter config.toml and models.toml. --models answers it ahead. On a
      Mac, which can't run the local model (it needs an NVIDIA GPU), cloud is the answer without asking.
    - whether to run Open WebUI. --openwebui answers it ahead, and on a later setup changes it.
    Returns the settings to set up with, and whether to ask for OpenRouter's key."""
    # Where the user's config.toml is, or will be: the file named may not be there yet
    named = args.config or (Path(os.environ[CONFIG_ENV_VAR]) if os.environ.get(CONFIG_ENV_VAR) else None)
    config = named or home_dir(APP_NAME, HOME_ENV_VAR) / _config.CONFIG_NAME
    models, openwebui = args.models, args.openwebui
    settings = None if models == "cloud" else load_settings(args.config, defaults=_defaults(args))
    # Every question before anything is written, so stopping at one leaves a first setup to start over
    if _interactive() and not config.is_file():
        if models is None and _on_a_mac():
            print("A Mac can't run the local model (it needs an NVIDIA GPU): setting up cloud models only "
                  "(through OpenRouter)", file=out)
            models = "cloud"
        elif models is None:
            models = _ask("Run a local model on this computer's NVIDIA GPU, or cloud models only (through "
                          "OpenRouter)?", "local or cloud: ", {"local": "local", "cloud": "cloud"}, out)
        if openwebui is None:
            openwebui = _ask("Run Open WebUI too, a chat app in the browser? It's optional: other apps use the models "
                             "through LiteLLM without it.", "yes or no (Enter: yes): ",
                             {"": "yes", "y": "yes", "yes": "yes", "n": "no", "no": "no"}, out)
    ask_key = False
    if models == "cloud":
        written = _starter.write_starter(config)
        for path in written:
            print(f"    ok wrote {path}", file=out)
        if not written:
            print(f"    ok {config} and its model list are already there; kept them", file=out)
        if args.config is not None:
            print(f"    Your settings are in {config}: give --config {config} to every modelhearth command, or set "
                  f"{CONFIG_ENV_VAR} to it", file=out)
        settings = load_settings(config, defaults=_defaults(args))
        ask_key = bool(written) and _interactive()
    assert settings is not None
    if openwebui is not None:
        settings = _set_openwebui(settings, config, openwebui == "yes", _defaults(args), out)
    return settings, ask_key


def _set_openwebui(settings: Settings, config: Path, on: bool, defaults: Path, out: TextIO) -> Settings:
    """The settings with Open WebUI on or off: written to the user's config.toml when they say otherwise."""
    if settings.openwebui.enabled == on:
        return settings
    variable = _config.env_name(ENV_PREFIX, ("openwebui", "enabled"))
    if variable in os.environ:
        raise SettingsError([f"the environment variable {variable} is {os.environ[variable]}, which wins over "
                             "config.toml: unset it first"])
    _userconfig.check_list(config, settings.litellm.models_file, "modelhearth setup --openwebui")
    _userconfig.write(config, "openwebui", "enabled", on, "modelhearth setup")
    print(f"    ok {_userconfig.line('enabled', on)} under [openwebui] in {config}", file=out)
    return load_settings(config, defaults=defaults)


def _ask_openrouter_key(stack: Stack, out: TextIO) -> None:
    print("OpenRouter's API key, for the cloud models (make one at https://openrouter.ai/settings/keys). "
          "Press Enter to add it later with: modelhearth openrouter-key", file=out)
    key = getpass.getpass("OpenRouter API key: ").strip()
    if key:
        stack.set_openrouter_key(key)
        print("    ok stored it in LiteLLM's secrets", file=out)


def run(args: argparse.Namespace, stack_factory: Callable[[Settings], Stack], out: TextIO) -> int:
    if args.command == "pin":
        # Before the settings: they refuse an image that isn't pinned yet, which is what pin is for
        defaults = _defaults(args)
        if not defaults.is_file():
            raise SettingsError([f"{defaults} does not exist"])
        if not args.dry_run:
            _config.pin_target(defaults, APP_NAME)
        _print_pins(_pin.pin(UrllibHttp(), SubprocessRunner(), defaults, home_dir(APP_NAME, HOME_ENV_VAR), args.images,
                             write=not args.dry_run), not args.dry_run, out)
        return 0
    asked_key = False
    if args.command == "setup":
        settings, asked_key = _setup_settings(args, out)
    else:
        settings = load_settings(args.config, defaults=_defaults(args))
    if args.command == "config":
        _print_config(settings, args.json, out)
        return 0
    if args.command == "use" and args.name is None:
        _print_local_models(settings, out)
        return 0
    if args.command == "opencode":
        return _opencode(settings, args.key, args.out, out)
    if args.command in SAY_SETTINGS and not args.quiet and not getattr(args, "json", False):
        _print_settings(settings, out)
    stack = stack_factory(settings)
    show = Printer(out, args.quiet)
    report: Report | None = None
    match args.command:
        case "setup":
            if asked_key:
                _ask_openrouter_key(stack, out)
            report = stack.setup(skip_model=args.skip_model, on_line=show)
        case "openrouter-key":
            stack.set_openrouter_key(_read_secret("OpenRouter API key"))
            print("    ok stored OpenRouter's key in LiteLLM's secrets; if LiteLLM is running: "
                  "modelhearth restart litellm", file=out)
            return 0
        case "start":
            report = stack.start(skip=args.skip, on_line=show)
        case "stop":
            report = stack.stop(skip=args.skip, on_line=show)
        case "test":
            report = stack.test(skip=args.skip, on_line=show)
        case "status" if args.json:
            data: dict[str, Any] = {"parts": plain(stack.status())}
            try:
                data["shares"] = plain(stack.shares())
            except NotRunning as e:
                data["shares"], data["shares_error"] = [], str(e)
            print(json.dumps(data, indent=2), file=out)
            return 0
        case "status":
            for s in stack.status():
                print(f"{s.part.value:10} {s.state:9} {s.url or '':28} {s.detail}", file=out)
            try:
                for share in stack.shares():
                    print(f"tailnet    {share.url} -> {share.target}" + ("" if share.ours else " (not ours)"),
                          file=out)
            except NotRunning as e:
                print(f"tailnet    {e}", file=out)
            return 0
        case "logs":
            for line in stack.logs(args.part, follow=args.follow, tail=args.tail, activity=args.activity):
                print(line, file=out, flush=True)
            return 0
        case "use":
            report = stack.use(args.name, on_line=show)
        case "restart":
            report = stack.restart(args.part, on_line=show)
        case "key":
            # Every name checked, then every key read, before anything is printed: a mistake prints no key
            unknown = [name for name in args.names if settings.litellm.client(name) is None]
            if unknown:
                names = " ".join(c.name for c in settings.litellm.clients)
                raise SettingsError([f"'{name}' is not a client key (litellm.keys has {names})" for name in unknown])
            keys = [(name, stack.client_key(name)) for name in args.names]
            if len(keys) == 1:
                print(keys[0][1], file=out)
            else:
                for name, key in keys:
                    print(f"{name}={key}", file=out)
            return 0
        case "sync-keys":
            report = stack.ensure_keys(on_line=show)
        case "share":
            if args.stop:
                stack.unshare(openwebui=not args.no_openwebui)
                return 0
            shares = stack.shares() if args.status else stack.share(openwebui=not args.no_openwebui)
            for share in shares:
                print(f"{share.url} -> {share.target}" + ("" if share.ours else " (not ours)"), file=out)
            return 0
        case "backup":
            print(f"written: {stack.backup(args.to)} (it holds your accounts, chats and secret key: keep it private "
                  "and out of git)", file=out)
            return 0
        case "restore":
            before = stack.restore(args.zip)
            print(f"restored; the data it replaced is in {before}" if before else "restored", file=out)
            return 0
        case "bench":
            result = stack.bench(args.kind, on_line=show)
            print(f"report: {result.report_path}", file=out)
            return 0
    return 0 if report is None or report.ok else 1

def safe_stream(stream: TextIO) -> TextIO:
    """The stream, set to print a character its encoding lacks as ? instead of failing. Output that goes to a file or
    a pipe on Windows is cp1252, and what a tool passes on from a program's log (the model server's, say) can have
    others."""
    if isinstance(stream, io.TextIOWrapper) and stream.errors == "strict":
        stream.reconfigure(errors="replace")
    return stream


def main(argv: Sequence[str] | None = None, stack_factory: Callable[[Settings], Stack] = Stack,
         out: TextIO | None = None, err: TextIO | None = None) -> int:
    """Runs the command line. Returns the exit code: 0 ok, 1 something failed, 2 usage."""
    out = out or safe_stream(sys.stdout)
    err = err or safe_stream(sys.stderr)
    args = build_parser().parse_args(argv)
    try:
        return run(args, stack_factory, out)
    except ModelhearthError as e:
        for line in str(e).splitlines():
            print(f"FAIL {line}", file=err)
        return 1
    except KeyboardInterrupt:
        print("\nstopped watching; what was started keeps running (modelhearth status)", file=err)
        return 130
