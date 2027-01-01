# Working on modelhearth

This repo sets up and runs a local AI stack on one computer: a local model on an NVIDIA card (on Basalt, or on vLLM), a
LiteLLM gateway that gives each app its own key and adds cloud models through OpenRouter, and an optional Tailscale share.
It runs on Windows (in WSL 2) and Ubuntu, and for cloud models only on a Mac. Its whole point is that a fresh
computer can be rebuilt from it. These rules apply to any agent changing this repo.

Paths below are from this folder, the top of the repo; docs and messages name files the same way:
`src/modelhearth/_setup.py`.

## Keep it reproducible

- Any change to the local setup that a fresh PC would need must land in the repo in the same change: what a computer
  needs (WSL, `.wslconfig`, Docker, the NVIDIA toolkit, the volumes) in `modelhearth setup` (`src/modelhearth/_setup.py`,
  and `src/modelhearth/payload/host-setup.sh` for what runs as root), container and process flags in the package
  (`src/modelhearth/_compose.py`, `src/modelhearth/_vllm.py`, `src/modelhearth/_basalt.py`), a local model's engine and
  its own flags in its entry in `src/modelhearth/defaults/models.toml`, settings in `src/modelhearth/defaults/config.toml`.
  A manual fix on the machine that isn't captured here is lost on the next PC.
- `setup` and `start` are idempotent: safe to re-run after a failure, with checks before installs. Keep them that
  way.
- `src/modelhearth/defaults/config.toml` is the single source of truth for the settings. The package reads it in place
  (`load_settings`, through `_config.py`); don't hard-code ports, versions, paths or names that belong there. A new
  setting gets a comment above it saying what it does and what to run after changing it.
- The defaults work for anyone: never one user's own values (their keys and budgets, their folders and memory
  sizes). Those live in that user's `config.toml`, outside this repo, read on top (`~/.modelhearth/config.toml`, or
  `--config`, or `MODELHEARTH_CONFIG`). Pins stay in the defaults: that file can't change them. Test the
  defaults: CI renders the compose file from them, without a user's file.
- Pin everything: container images by sha256 digest, packages and CLIs by exact version, each at least 14 days old
  when chosen. Upgrades happen through `tools/pin.py` or a reviewed edit.
- If something is deliberately not captured (it lives in an admin console, or holds secrets), add it to "Not
  captured here (by design)" in `docs/design.md`.

## Keep the docs current

The README is for someone new: what it is and why, what it needs, install, first chat, daily commands, and a short section on
each subject that links to its page. It stays about 200 lines. Everything else is in `docs/`, a page for each subject. PyPI
shows the README too, and relative links are broken there, so its links are full GitHub addresses. Write for a stranger: no one person's computer, apps, prices or
other projects.

Update them when a change makes them wrong or incomplete, in the same change. Check at least:

- `docs/cli.md`, and the README, for any command or switch you touched (and its `--help`)
- `docs/configuration.md` and the comments in the defaults, for a setting
- `docs/setup.md` and `docs/troubleshooting.md`, when `setup` or `start` does something else or can stop on something new
- `docs/models.md`, `docs/gateway.md` and `docs/apps.md`, for the models, the keys and the cloud models, and the apps
- `docs/design.md`, when the change affects what can reach what, what is pinned, where something is kept, or a decision
  that page gives the reason for
- `docs/project-structure.md` for new or moved files, `docs/testing.md` for CI and the tests, `docs/releasing.md` for pins
  and releases, and `CONTRIBUTING.md` for what a contributor does
- `CHANGELOG.md`: a line under Unreleased for a change a user would notice. It goes in one of three groups, in this
  order: Features, Bugfixes, Dependency updates, and a group with nothing in it is left out. It is one short sub-bullet
  that ends with a link to the pull request: `([#N](https://github.com/seanmccu/modelhearth/pull/N))`. The pull
  request needs its number first, so the line goes in a commit after it's opened. What to run to apply a change goes
  in the pull request's description, not in the changelog. Tests, CI and refactors get no line.

Then search them and the commands' `--help` for the old name or value before calling it done. Users' pages say
`modelhearth`; only `CONTRIBUTING.md`, `docs/testing.md` and `docs/releasing.md` say `uv run modelhearth`.

## Never

- Commit secrets, keys, tokens or private data (LiteLLM keys). Secrets live in the package's home
  folder (`~\.modelhearth\`) and in Docker volumes, never in the repo. Check `.gitignore` covers any new generated file
  that could hold one.
- Push or commit to `main`, or merge a pull request. Work on a branch: when the checks pass, push it and open the pull
  request. The maintainer merges it.
- Loosen a security boundary without saying so in the commit and `docs/design.md`: the local model's port stays off the
  tailnet (clients go through LiteLLM keys).
- Add a cloud model or model provider that may keep or train on prompts, or that can route them to a China-based
  provider. `src/modelhearth/_models.py` makes every OpenRouter model's LiteLLM entry from the model list
  (`models.toml`) and gives each one `provider.data_collection: deny`, `provider.zdr: true` and
  `provider.ignore` with the China-based providers (by parent company; OpenRouter lists some as Singapore), and
  open-weight models also fp8-or-better `provider.quantizations`; a model list can't leave them out.
  `ci/check_repo.py` enforces this; when OpenRouter adds a China-based provider, add it to `CHINA_PROVIDERS` in both.
  A provider other than OpenRouter needs the same guarantees before it's added; say how it meets them in the commit
  and `docs/gateway.md`.

## File conventions

- No PowerShell: a new part of the stack goes in `modelhearth` (`src/modelhearth/`), run by its `start`, `stop`, `status`
  and `test`, and what a computer needs for it in `setup`. `ci/check_repo.py` fails on a `*.ps1` file.
- `*.sh`, `*.py`, `*.js`, `*.mjs`, `*.env`, `*.yaml`, `*.yml`, `*.toml`, `*.lock`, `*.Dockerfile`: LF (see
  `.gitattributes`).
  Markdown: `text` (git stores LF, a Windows checkout has CRLF); keep a file's line endings as they are.
- The Python package (`src/modelhearth/`): Python 3.12+, typed (mypy strict), standard library unless a dependency is
  agreed. The commands are the public interface: a change to a command, a switch or `--json` output is called out in
  the PR and `docs/cli.md`. The package exports no Python API. Only `cli.py` prints, reads the
  terminal or exits. Programs and HTTP go through the `Runner` and `Http` a class is given, so tests pass fakes.
  `src/modelhearth/payload/` holds the scripts that run outside the
  package (as root in WSL, in a container), which it copies in, never imports. Dependencies come through `uv add`,
  which pins them in `uv.lock`; `exclude-newer` keeps them at least 14 days old.
- Agent skills (steps for one task) go in `.agents/skills/<name>/SKILL.md`, and link to the docs instead of repeating them.
  Claude Code reads only `.claude/skills/`, which holds a pointer to each: write those with
  `python3 ci/check_repo.py --fix`, never by hand, except for settings that only Claude Code has.
- New files that render or hold config with secrets go under a git-ignored folder (`.build/` is the pattern).

## Other things worth knowing

- On Windows, `localhost:8000` is the local model (WSL forwards it), so nothing else may use port 8000 there.
- `SubprocessRunner` passes input as bytes: in text mode Windows turns each `\n` into `\r\n`, which breaks a
  script sent to bash in WSL or a container.
- The package keeps what it makes in its home folder, `~/.modelhearth`, not under `%LOCALAPPDATA%`: some apps that run
  agents keep their own copy of `%LOCALAPPDATA%` (the Claude desktop app does), and what a tool stored there from
  such an app was invisible to a real terminal. Keep new files there too. The one exception is Open WebUI, which `setup`
  can install as an app of its own: its files are in `~/open-webui` where Docker runs, and nothing else in the package
  may start, stop, change or delete it.
- A key's models and budget in `[keys.<name>]` win over what LiteLLM's admin UI has: every `start` applies them. Keys
  never go in a URL or a log: look one up by its sha256 (`LiteLLMAdmin.info`).

## Checking your work

CI (`docs/testing.md`) runs on every pull request, whatever branch it goes into, and on every push to
`main` and `feature/*`: the project's rules, shellcheck, actionlint, the compose file as `modelhearth` renders it, ruff, mypy and pytest on
Linux, Windows and macOS (on Linux with coverage, and again on the newest Python), a run of the tool installed from its
wheel, and a gitleaks scan. A change isn't done until CI passes. Run what you can before pushing, and say plainly what
you couldn't run:

| Changed | Check |
|---|---|
| anything | `python3 ci/check_repo.py` (the rules in this file that a script can check) |
| code, tests, payload, `ci/`, `tools/` | `uv run pytest`, `uv run ruff check`, `uv run mypy` (CI runs them on Linux, Windows and macOS, and `pytest --cov` on Linux against the coverage floor in `pyproject.toml`) |
| `*.sh` | `bash -n` and `shellcheck -S warning` |
| `.github/workflows/` | `actionlint` |
| the running stack | `modelhearth test` on the maintainer's PC (GPU and WSL aren't in CI); put the result in the PR |

New logic goes through the `Runner` and `Http` the package is given, so the tests can pass fakes. CI tool versions
live in the workflow's `env:` block (shellcheck and docker compose are the runner image's), actions are pinned by
commit.

## Feature branches

Work that takes several PRs and has to be tested as a whole goes into a `feature/<name>` branch off `main`. Each PR
targets that branch, and the last one takes it to `main` once the maintainer has tested it. Changes land in it through
PRs only, which an agent merges once their CI has passed, without waiting for the maintainer: GitHub requires CI only for `main`, so check that yourself.
The last PR is the maintainer's to review and merge. To keep the branch current, merge `main` into it (never rebase or
force-push it, open PRs build on it).

## Commits

One logical change per commit. Subject line says what changed; the body says why, what was verified, and what the
maintainer has to run to apply it (`modelhearth restart <part>`, `modelhearth setup`). Write docs and messages in plain,
direct language, without em dashes.
