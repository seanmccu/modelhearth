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

from . import _config, _starter
from ._errors import ModelhearthError, NoTailscale, SettingsError
from ._keys import DEFAULT_BUDGET
from ._keys import unknown as unknown_key
from ._local import Ask, nobody
from ._openwebui import DOWNLOAD
from ._paths import home_dir
from ._project import APPS_PAGE
from ._report import Level, Line, Report
from ._settings import APP_NAME, CONFIG_ENV_VAR, DEFAULTS, HOME_ENV_VAR, Part, Settings, as_tables, load_settings
from ._stack import Stack
from ._types import KeyStatus, ModelStatus, NewKey, Share

PROG = "modelhearth"
PARTS = [p.value for p in Part]
YES_NO = {"yes": "yes", "y": "yes", "no": "no", "n": "no"}


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(PROG)
    except PackageNotFoundError:
        return "0+unknown"


def _parts(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("parts", nargs="*", choices=PARTS, metavar="part",
                        help=f"{' or '.join(PARTS)} (default: both)")


def _dollars(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"'{text}' is not an amount above 0, like 10 or 2.5")
    return value


def _everywhere(parser: argparse.ArgumentParser, default: Any) -> None:
    """The switches that work before and after a command. default: what a parser sets when one isn't given; after a
    command that is nothing (argparse.SUPPRESS), so it doesn't undo the one before it."""
    def out_of(value: Any) -> Any:
        return default if default is argparse.SUPPRESS else value
    parser.add_argument("--config", type=Path, metavar="FILE", default=out_of(None),
                        help=f"your config.toml, read on top of the defaults (default: {CONFIG_ENV_VAR}, else "
                             f"~/.{APP_NAME}/config.toml when there is one)")
    # Another defaults file (the defaults and pins), for tests and maintainers
    parser.add_argument("--defaults", type=Path, metavar="PATH", default=out_of(None), help=argparse.SUPPRESS)
    parser.add_argument("--quiet", action="store_true", default=out_of(False), help="print only !! and FAIL lines")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG,
        description="A local AI stack in Docker: a local model on an NVIDIA GPU, and LiteLLM as the gateway to local "
                    "and cloud models. Optional: sharing on your tailnet with Tailscale.",
        epilog="Parts: model (the local model), litellm (with its Postgres).")
    _everywhere(p, None)
    p.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    sub = p.add_subparsers(dest="command", metavar="<command>", required=True)

    def cmd(name: str, help: str, group: Any = sub) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = group.add_parser(name, help=help,
                                                           description=help[0].upper() + help[1:] + ".")
        _everywhere(parser, argparse.SUPPRESS)
        return parser

    c = cmd("setup", "check and install what this computer needs, and download the local model after asking")
    c.add_argument("--models", choices=["local", "cloud"],
                   help="local: the local model (it needs an NVIDIA card); cloud: cloud models only, which switches "
                        "your settings to them. Asked on a first setup in a terminal when left out")
    either = c.add_mutually_exclusive_group()
    either.add_argument("--yes", action="store_true", help="for a script: don't ask before the downloads and "
                        "before WSL restarts")
    either.add_argument("--skip-model", action="store_true", help="leave the local model and its engine out")
    c.add_argument("--open-webui", action="store_true",
                   help="also install Open WebUI, a chat page in your browser, as an app of its own (about "
                        f"{DOWNLOAD}). Offered at the end of setup in a terminal when left out")
    _parts(cmd("start", "start the parts and wait until they answer"))
    _parts(cmd("stop", "stop the parts (their data stays)"))
    c = cmd("status", "one line per part, and the tailnet shares")
    c.add_argument("--json", action="store_true", help="as JSON")
    _parts(cmd("test", "check each part, the cloud models and the keys"))
    c = cmd("logs", "a part's log")
    c.add_argument("part", choices=PARTS)
    c.add_argument("--follow", action="store_true", help="keep printing new lines")
    c.add_argument("--tail", type=int, default=200, help="lines from the end to start with (default: 200)")
    c.add_argument("--activity", action="store_true", help="model: one line per request with its speed")
    c = cmd("restart", "recreate one part, e.g. after changing the model list")
    c.add_argument("part", choices=PARTS)
    model = cmd("model", "the local models in the model list: download one, switch to it, delete it, benchmark it")
    group = model.add_subparsers(dest="action", metavar="<action>", required=True)
    cmd("list", "the local models, which are on this computer and which one is in use (*)", group)
    c = cmd("download", "put a local model and its engine on this computer (it says how large they are and asks "
            "first). Run again, it goes on where it stopped", group)
    c.add_argument("name", metavar="MODEL", help="its name in the model list, like local/qwen4-35b-a3b")
    c.add_argument("--yes", action="store_true", help="download without asking, for a script")
    c = cmd("use", "switch to a local model that is on this computer: sets [model] use in your config.toml, restarts "
            "the local model and LiteLLM, and tests it", group)
    c.add_argument("name", metavar="MODEL")
    c = cmd("remove", "delete a local model's files (it asks first). Its entry in the model list stays", group)
    c.add_argument("name", metavar="MODEL")
    c.add_argument("--yes", action="store_true", help="delete without asking, for a script")
    c = cmd("bench", "benchmark the running local model: writing speed with one, two and four requests at once, and "
            "prompt reading", group)
    c.add_argument("kind", nargs="?", choices=["all", "decode", "prefill"], default="all")
    key = cmd("key", "keys for the apps, devices and people that use the models, each with its own models and budget")
    group = key.add_subparsers(dest="action", metavar="<action>", required=True)
    cmd("list", "every key with its models, its budget and what it spent this month", group)
    c = cmd("add", "make a key, save it in your config.toml and print it with the address an app needs", group)
    c.add_argument("name", metavar="NAME", help="a name of your choice, like the app's (a-z, 0-9, _ and -)")
    c.add_argument("--models", nargs="+", default=[], metavar="MODEL",
                   help="what it may use, by name in the model list (default: the local model, local/default, or every "
                        "cloud model on a stack without one)")
    c.add_argument("--budget", type=_dollars, default=DEFAULT_BUDGET, metavar="USD",
                   help=f"what it may spend on cloud models in a month (default: {DEFAULT_BUDGET:g}). Local models are "
                        "free")
    c = cmd("show", "print a key (several names: one name=key line each)", group)
    c.add_argument("names", nargs="+", metavar="NAME")
    c = cmd("rotate", "revoke a key, then make and print a new one", group)
    c.add_argument("name", metavar="NAME")
    c = cmd("remove", "revoke a key and take it out of your config.toml", group)
    c.add_argument("name", metavar="NAME")
    cmd("openrouter-key", "store your own OpenRouter API key, which pays for the cloud models (piped in, or typed "
                          "without showing it)")
    share = cmd("share", "let your other devices reach the models through Tailscale (optional)")
    group = share.add_subparsers(dest="action", metavar="<action>", required=True)
    cmd("start", "share LiteLLM's /v1 on your tailnet, until you stop it", group)
    cmd("stop", "stop sharing it", group)
    cmd("list", "every share on this computer, other projects' too", group)
    c = cmd("config", "print the settings this tool reads, checked")
    c.add_argument("--json", action="store_true", help="as JSON")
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
    data = as_tables(settings)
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


def _model_line(m: ModelStatus) -> str:
    if m.downloaded is None:
        here = "Docker isn't running, so this can't tell whether it's downloaded"
    elif m.downloaded:
        here = "downloaded" if m.engine_here else f"downloaded, but {m.engine} isn't"
    else:
        here = "not downloaded"
    return f"{'*' if m.in_use else ' '} {m.name:32} {m.title} on {m.engine}, context {m.context}: {here}"


def _key_line(key: KeyStatus) -> str:
    if key.budget is None:
        return f"not in config.toml any more, but it still works (to revoke it: modelhearth key remove {key.name})"
    spent = "" if key.spent is None else f" (${key.spent:.2f} spent)"
    return f"${key.budget:g} a month{spent}  {', '.join(key.models)}" \
           + ("" if key.made else "  (no key yet: modelhearth start makes it)")


def _print_new_key(new: NewKey, quiet: bool, out: TextIO) -> None:
    """What an app needs. quiet: the key alone, for a script."""
    if quiet:
        print(new.key, file=out)
        return
    label = "Models: " if len(new.models) > 1 else "Model:  "
    print(f"    Address: {new.url}   (some apps call it the base URL or the OpenAI-compatible endpoint)\n"
          f"    Key:     {new.key}\n"
          f"    {label} {', '.join(new.models)}\n"
          f"To print the key again: modelhearth key show {new.name}. For an app on another device, modelhearth share "
          "start gives the address.", file=out)


def _share(share: Share) -> str:
    return f"{share.url} -> {share.target}" + ("" if share.ours else " (not ours)")


def _interactive() -> bool:
    """Whether someone can answer a question."""
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if sys.platform == "win32":
        # isatty says yes for NUL too, which is what a script or a scheduled task may have as its input
        import ctypes
        import msvcrt
        console = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
        return bool(ctypes.windll.kernel32.GetConsoleMode(console, ctypes.byref(ctypes.c_ulong())))
    return True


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


def _yes_or_no(yes: bool, out: TextIO) -> Ask:
    """How a command asks before something large or final: --yes answers, else the terminal, else nobody."""
    def ask(question: str) -> bool | None:
        if yes:
            return True
        return _ask(question, "yes or no: ", YES_NO, out) == "yes" if _interactive() else None
    return ask


def _first_choice(stack: Stack, out: TextIO) -> str:
    """What a first setup sets up, local or cloud. The card is looked at first: a computer that can't run the default
    local model is offered cloud models only."""
    if _on_a_mac():
        print("A Mac can't run the local model (it needs an NVIDIA GPU): setting up cloud models only (through "
              "OpenRouter)", file=out)
        return "cloud"
    report = Report()
    can = stack.runs_local(report)
    for line in report.lines:
        # Not a failure: there is something else to set up
        print(f"    {'ok' if line.level is Level.OK else '!!'} {line.text}", file=out)
    if not _interactive():
        if not can:
            print("    Setting up cloud models only (through OpenRouter)", file=out)
        return "local" if can else "cloud"
    if can:
        return _ask("Run a local model on this card, or cloud models only (through OpenRouter)?", "local or cloud: ",
                    {"local": "local", "cloud": "cloud"}, out)
    if _ask("So this computer can't run the local model. Set up cloud models only (through OpenRouter)?",
            "yes or no: ", YES_NO, out) == "yes":
        return "cloud"
    raise SettingsError(["nothing was set up. When the card is ready, run modelhearth setup again"])


def _setup_settings(args: argparse.Namespace, stack_factory: Callable[[Settings], Stack],
                    out: TextIO) -> tuple[Settings, bool]:
    """Which models setup is for: the ones --models names, else the user's settings, else (a first setup, with no
    config.toml of the user's yet) the choice above. Cloud writes or changes the user's settings.
    Returns the settings to set up with, and whether they were just switched to cloud models."""
    # Where the user's config.toml is, or will be: the file named may not be there yet
    named = args.config or (Path(os.environ[CONFIG_ENV_VAR]) if os.environ.get(CONFIG_ENV_VAR) else None)
    config = named or home_dir(APP_NAME, HOME_ENV_VAR) / _config.CONFIG_NAME
    models = args.models
    if models != "cloud":
        # A file that is named and isn't there fails here, unless it's to be written
        settings = load_settings(args.config, defaults=_defaults(args))
        if models is None and not config.is_file():
            models = _first_choice(stack_factory(settings), out)
        if models == "local" and settings.local_model is None:
            raise SettingsError([f"{settings.litellm.models_file} has no local model: add one, or rename the file to "
                                 "use the default list, which has"])
        if models != "cloud":
            return settings, False
    done = _starter.switch_to_cloud(config, _defaults(args))
    for line in done:
        print(f"    ok {line}", file=out)
    if not done:
        print(f"    ok {config} and its model list are for cloud models already", file=out)
    if args.config is not None:
        print(f"    Your settings are in {config}: give --config {config} to every modelhearth command, or set "
              f"{CONFIG_ENV_VAR} to it", file=out)
    return load_settings(config, defaults=_defaults(args)), bool(done)


def _ask_openrouter_key(stack: Stack, out: TextIO) -> None:
    print("OpenRouter's API key, for the cloud models (make one at https://openrouter.ai/settings/keys). "
          "Press Enter to add it later with: modelhearth openrouter-key", file=out)
    key = getpass.getpass("OpenRouter API key: ").strip()
    if key:
        stack.set_openrouter_key(key)
        print("    ok stored it in LiteLLM's secrets", file=out)


def run(args: argparse.Namespace, stack_factory: Callable[[Settings], Stack], out: TextIO) -> int:
    to_cloud = False
    if args.command == "setup":
        settings, to_cloud = _setup_settings(args, stack_factory, out)
    else:
        settings = load_settings(args.config, defaults=_defaults(args))
    if args.command == "config":
        _print_config(settings, args.json, out)
        return 0
    if args.command in SAY_SETTINGS and not args.quiet and not getattr(args, "json", False):
        _print_settings(settings, out)
    stack = stack_factory(settings)
    show = Printer(out, args.quiet)
    report: Report | None = None
    match args.command:
        case "setup":
            if to_cloud and _interactive() and not stack.has_openrouter_key():
                _ask_openrouter_key(stack, out)
            # --yes is for the downloads and WSL's restart: a script starts the stack itself, and asks for Open WebUI
            # with its own switch
            report = stack.setup(skip_model=args.skip_model, open_webui=args.open_webui,
                                 ask=_yes_or_no(args.yes, out),
                                 ask_after=nobody if args.yes else _yes_or_no(False, out), on_line=show)
        case "openrouter-key":
            stack.set_openrouter_key(_read_secret("OpenRouter API key"))
            print("    ok stored OpenRouter's key in LiteLLM's secrets", file=out)
            if stack.litellm_running():
                if _interactive() and _ask("LiteLLM is running, and reads the key when it starts. Restart it now? The "
                                           "models don't answer for about half a minute.", "yes or no: ", YES_NO,
                                           out) == "yes":
                    report = stack.restart(Part.LITELLM, on_line=show)
                else:
                    print("    LiteLLM uses it after: modelhearth restart litellm", file=out)
        case "start":
            report = stack.start(*args.parts, on_line=show)
        case "stop":
            report = stack.stop(*args.parts, on_line=show)
        case "test":
            report = stack.test(*args.parts, on_line=show)
        case "status" if args.json:
            data: dict[str, Any] = {"parts": plain(stack.status())}
            try:
                data["shares"] = plain(stack.shares())
            except NoTailscale as e:
                data["shares"], data["shares_error"] = [], e.why
            print(json.dumps(data, indent=2), file=out)
            return 0
        case "status":
            for s in stack.status():
                print(f"{s.part.value:10} {s.state:9} {s.url or '':28} {s.detail}", file=out)
            try:
                shares = stack.shares()
                if not any(share.ours for share in shares):
                    print("tailnet    not shared", file=out)
                for share in shares:
                    print(f"tailnet    {_share(share)}", file=out)
            except NoTailscale as e:
                print(f"tailnet    not shared ({e.why})", file=out)
            return 0
        case "logs":
            for line in stack.logs(args.part, follow=args.follow, tail=args.tail, activity=args.activity):
                print(line, file=out, flush=True)
            return 0
        case "model" if args.action == "list":
            models = stack.models()
            for m in models:
                print(_model_line(m), file=out)
            if not models:
                print(f"{settings.litellm.models_file} has no local model (cloud-only)", file=out)
            return 0
        case "model" if args.action == "download":
            report = stack.download_model(args.name, ask=_yes_or_no(args.yes, out), on_line=show)
        case "model" if args.action == "use":
            report = stack.use_model(args.name, on_line=show)
        case "model" if args.action == "remove":
            report = stack.remove_model(args.name, ask=_yes_or_no(args.yes, out), on_line=show)
        case "model":
            result = stack.bench(args.kind, on_line=show)
            print(f"report: {result.report_path}", file=out)
            return 0
        case "restart":
            report = stack.restart(args.part, on_line=show)
        case "key" if args.action == "list":
            found = stack.keys()
            for key in found:
                print(f"{key.name:14} {_key_line(key)}", file=out)
            if not found:
                print("no keys yet: modelhearth key add NAME makes one", file=out)
            return 0
        case "key" if args.action == "add":
            _print_new_key(stack.add_key(args.name, models=args.models, budget=args.budget, on_line=show), args.quiet,
                           out)
            if not args.quiet:
                print(f"How to connect an app: {APPS_PAGE}", file=out)
            return 0
        case "key" if args.action == "rotate":
            _print_new_key(stack.rotate_key(args.name, on_line=show), args.quiet, out)
            return 0
        case "key" if args.action == "remove":
            stack.remove_key(args.name, on_line=show)
            return 0
        case "key":
            # Every name checked, then every key read, before anything is printed: a mistake prints no key
            unknown = [name for name in args.names if settings.key(name) is None]
            if unknown:
                raise SettingsError([unknown_key(settings, name) for name in unknown])
            keys = [(name, stack.client_key(name)) for name in args.names]
            if len(keys) == 1:
                print(keys[0][1], file=out)
            else:
                for name, text in keys:
                    print(f"{name}={text}", file=out)
            return 0
        case "share" if args.action == "start":
            report = stack.share(on_line=show)
        case "share" if args.action == "stop":
            report = stack.unshare(on_line=show)
        case "share":
            shares = stack.shares()
            for share in shares:
                print(_share(share), file=out)
            if not shares:
                print("nothing is shared", file=out)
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
    except EOFError:
        print("\nFAIL no answer, so it stopped there", file=err)
        return 1
    except KeyboardInterrupt:
        print("\nstopped watching; what was started keeps running (modelhearth status)", file=err)
        return 130
