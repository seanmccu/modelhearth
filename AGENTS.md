# Working on modelhearth

This repo sets up and runs a local AI stack on one Windows PC: vLLM in WSL2, a LiteLLM gateway that gives each
client its own key and adds cloud models through OpenRouter, Open WebUI and Tailscale shares. Its whole point is that
a fresh PC can be rebuilt from it. These rules apply to any agent changing this repo.

Paths below are from this folder, the top of the repo; docs and messages name files the same way:
`src/modelhearth/_setup.py`.

## Keep it reproducible

- Any change to the local setup that a fresh PC would need must land in the repo in the same change: what a computer
  needs (WSL, `.wslconfig`, Docker, the NVIDIA toolkit, the volumes) in `modelhearth setup` (`src/modelhearth/_setup.py`,
  and `src/modelhearth/payload/host-setup.sh` for what runs as root), container and process flags in the package
  (`src/modelhearth/_compose.py`, `src/modelhearth/_vllm.py`, `src/modelhearth/_openwebui.py`), a local model's engine and
  its own flags in its entry in `src/modelhearth/defaults/models.toml`, settings in `src/modelhearth/defaults/config.toml`.
  A manual fix on the machine that isn't captured here is lost on the next PC.
- `setup` and `start` are idempotent: safe to re-run after a failure, with checks before installs. Keep them that
  way.
- `src/modelhearth/defaults/config.toml` is the single source of truth for the settings. The package reads it in place
  (`load_settings`, through `_config.py`); don't hard-code ports, versions, paths or names that belong there. A new
  setting gets a comment above it saying what it does and what to run after changing it.
- The defaults work for anyone: never one user's own values (their keys and budgets, their folders and memory
  sizes). Those live in that user's `config.toml`, outside this repo, read on top (`~/.modelhearth/config.toml`, or
  `--config`, or `MODELHEARTH_CONFIG`), with environment variables (`MODELHEARTH_<TABLE>_<KEY>`) above both. Pins stay in
  the defaults: neither can change them. Test the defaults: CI renders the compose file from them, without a user's
  file.
- Pin everything: container images by sha256 digest, packages and CLIs by exact version, each at least 14 days old
  when chosen. Upgrades happen through `modelhearth pin` or a reviewed edit.
- If something is deliberately not captured (it lives in an admin console, or holds secrets), add it to "Not
  captured here (by design)" in the README.

## Keep the README current

Update `README.md` when a change makes it wrong or incomplete, in the same change. Check at least:

- the commands blocks and switch lists for any command you touched (and its `--help`)
- "What's captured" and "Layout" for new or moved files
- ports, URLs, versions and `config.toml` settings it quotes
- first-time steps, "After a reboot", "Moving to another PC" and troubleshooting
- security notes, when the change affects what can reach what

Then search the README and the commands' `--help` for the old name or value before calling it done.

## Never

- Commit secrets, keys, tokens or private data (Open WebUI backups, LiteLLM keys). Secrets live in the package's home
  folder (`~\.modelhearth\`) and in Docker volumes, never in the repo. Check `.gitignore` covers any new generated file
  that could hold one.
- Push, or commit to `main`. Commit on the working branch; the maintainer pushes after testing.
- Loosen a security boundary without saying so in the commit and the README: vLLM stays off the tailnet (clients go
  through LiteLLM keys).
- Add a cloud model or model provider that may keep or train on prompts, or that can route them to a China-based
  provider. `src/modelhearth/_models.py` makes every OpenRouter model's LiteLLM entry from the model list
  (`models.toml`) and gives each one `provider.data_collection: deny` and `provider.ignore` with the China-based
  providers (by parent company; OpenRouter lists some as Singapore), and open-weight models also fp8-or-better
  `provider.quantizations`; a model list can't leave them out. `ci/check_repo.py` enforces this; when OpenRouter adds
  a China-based provider, add it to `CHINA_PROVIDERS` in both. A provider other than OpenRouter needs the same
  guarantees before it's added; say how it meets them in the commit and the README.

## File conventions

- No PowerShell: a new part of the stack goes in `modelhearth` (`src/modelhearth/`), run by its `start`, `stop`, `status`
  and `test`, and what a computer needs for it in `setup`. `ci/check_repo.py` fails on a `*.ps1` file.
- `*.sh`, `*.py`, `*.js`, `*.mjs`, `*.env`, `*.yaml`, `*.yml`, `*.toml`, `*.lock`, `*.Dockerfile`: LF (see
  `.gitattributes`).
  Markdown: `text` (git stores LF, a Windows checkout has CRLF); keep a file's line endings as they are.
- The Python package (`src/modelhearth/`): Python 3.12+, typed (mypy strict), standard library unless a dependency is
  agreed. The commands are the public interface: a change to a command, a switch or `--json` output is called out in
  the PR and the README. The Python API that `__init__.py` exports is internal. Only `cli.py` prints, reads the
  terminal or exits. Programs and HTTP go through the `Runner` and `Http` a class is given, so tests pass fakes.
  `_config.py`, `_http.py`, `_paths.py`, `_report.py` and `_runner.py` are copies of modules another project keeps
  too; keep a change to one small and self-contained. `src/modelhearth/payload/` holds the scripts that run outside the
  package (as root in WSL, in a container), which it copies in, never imports. Dependencies come through `uv add`,
  which pins them in `uv.lock`; `exclude-newer` keeps them at least 14 days old.
- New files that render or hold config with secrets go under a git-ignored folder (`.build/` is the pattern).

## Other things worth knowing

- On Windows, `localhost:8000` is the local model (WSL forwards it), so nothing else may use port 8000 there.
- `SubprocessRunner` passes input as bytes: in text mode Windows turns each `\n` into `\r\n`, which breaks a
  script sent to bash in WSL or a container.
- The package keeps what it makes in its home folder, `~/.modelhearth`, not under `%LOCALAPPDATA%`: some apps that run
  agents keep their own copy of `%LOCALAPPDATA%` (the Claude desktop app does), and what a tool stored there from
  such an app was invisible to a real terminal. Keep new files there too.
- LiteLLM key budgets (`budget` in `[litellm.keys.<name>]`) apply only when the key is created; existing keys are
  changed in the LiteLLM admin UI.

## Checking your work

CI (the README, "Testing and CI") runs on every pull request, whatever branch it goes into, and on every push to
`main` and `feature/*`: the project's rules, shellcheck, the compose file as `modelhearth` renders it, ruff, mypy and
pytest on Linux, Windows and macOS (with coverage on Linux), a run of the tool installed from its wheel, and a
gitleaks scan. Every path in the workflow starts at its `PROJECT` folder. A change isn't done until CI passes. Run
what you can before pushing, and say plainly what you couldn't run:

| Changed | Check |
|---|---|
| anything | `python3 ci/check_repo.py` (the rules in this file that a script can check) |
| code, tests, payload, `ci/` | `uv run pytest`, `uv run ruff check`, `uv run mypy` (CI runs them on Linux, Windows and macOS, and `pytest --cov` on Linux against the coverage floor in `pyproject.toml`) |
| `*.sh` | `bash -n` and `shellcheck -S warning` |
| the running stack | `modelhearth test` on the maintainer's PC (GPU and WSL aren't in CI); put the result in the PR |

New logic goes through the `Runner` and `Http` the package is given, so the tests can pass fakes. CI tool versions
live in the workflow's `env:` block (shellcheck and docker compose are the runner image's), actions are pinned by
commit.

## Feature branches

Work that takes several PRs and has to be tested as a whole goes into a `feature/<name>` branch off `main`. Each PR
targets that branch, and the last one takes it to `main` once the maintainer has tested it. Changes land in it through
PRs only, which an agent may merge once their CI has passed: GitHub requires CI only for `main`, so check that yourself.
The last PR is the maintainer's to review and merge. To keep the branch current, merge `main` into it (never rebase or
force-push it, open PRs build on it).

## Commits

One logical change per commit. Subject line says what changed; the body says why, what was verified, and what the
maintainer has to run to apply it (`modelhearth restart <part>`, `modelhearth setup`). Write docs and messages in plain,
direct language, without em dashes.
