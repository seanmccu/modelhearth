# Testing

What CI checks, the same checks on your computer, and what only a computer with a graphics card can test. Paths start at
the top of the repo.

## CI

CI is one workflow (`ci.yml` in `.github/workflows/`), run on every pull request, into the default branch or any
other, and on every push to `main` and `feature/*` branches (which collect several pull requests to test together).
CI can't reach a GPU, WSL or Docker volumes with a model,
so it checks everything else:

| Job | What it checks |
|---|---|
| rules, shell scripts, workflows and compose file | the rules in `AGENTS.md` that a script can check (`ci/check_repo.py`, which lists them at its top), then `bash -n` and shellcheck on the scripts, actionlint on the workflows, and `docker compose config` on the compose file as `modelhearth` renders it (`ci/render_compose.py`) |
| Python (each system) | on Linux, Windows and macOS, with the tools `uv.lock` pins: ruff, mypy (strict), pytest (the settings, the shared modules, the command line, and each part against a fake Docker). On Linux, `pytest --cov` also fails below the coverage floor in `pyproject.toml`, and mypy and pytest run again on the newest Python. Then the package is built as a wheel: installed, outside the checkout, it must have every file it reads (`ci/check_installed.py`), and `config` runs |
| secret scan | gitleaks over the whole history (`.gitleaks.toml`) |
| all checks | passes when every other job passed: the one check to require |

**Where it runs:** the `pick` job sends each system's jobs to self-hosted runners
([runshed](https://github.com/seanmccu/runshed)) while their heartbeat (the repo variables
`RUNSHED_WINDOWS_SEEN`, `RUNSHED_LINUX_SEEN`, `RUNSHED_MACOS_SEEN`) is under 3 minutes old, else to
GitHub's `windows-latest`, `ubuntu-latest` or `macos-latest`. On a pull request whose jobs went to GitHub's runners,
`pick` says so in a comment; that comment is the only reason it has `pull-requests: write`.

To make CI a gate, protect the default branch with a ruleset that requires a pull request and the
`modelhearth: all checks` job. Requiring that one rather than each job means a job added, renamed or skipped needs no
change to the ruleset.

## On your computer

The same checks from a checkout:

```powershell
python3 ci/check_repo.py     # the rules; any Python 3.11+
uv sync --locked
uv run pytest                # in parallel (-n 0: one at a time); --cov for coverage
uv run ruff check
uv run mypy
```

## With a graphics card

CI can't start a model. `uv run modelhearth test` checks the stack that runs on your computer: a chat and a tool call, the
keys and their limits, and each cloud model that a key may use, which costs a little. It exits 1 if something fails. Run it
for a change to how the parts start or run, and put the result in the pull request.

For a change to a model's settings or an engine, also compare `uv run modelhearth model bench` before and after:
[models.md](models.md#benchmarks).

## On a fresh Linux

A change to `setup` or `payload/host-setup.sh` needs a Linux that has nothing yet. On Windows, a new WSL distro is one:
modelhearth runs in it as on any Linux computer, with Docker on the computer itself and none of its Windows code. `Debian`
isn't supported, but it has no `curl`, `gpg` or git, like some Ubuntu systems, so it tests that `setup` installs them.

1. All distros share one network, one graphics card and one memory limit, so stop the stack you have and its Docker. This
   stops every container in that distro:

   ```powershell
   uv run modelhearth stop
   wsl -d Ubuntu -u root systemctl stop docker.socket docker.service
   ```

2. Make the distro, and create a Linux user when it asks:

   ```powershell
   wsl --install Debian --name modelhearth-test
   ```

3. Build the package with `uv build --wheel`, copy the wheel into the distro, and install uv and then the wheel there
   (`uv tool install ./modelhearth-*.whl`).
4. Keep a terminal open in the distro: WSL shuts it down, with its Docker, soon after the last one closes. Go through the
   README: `modelhearth setup`, a new login (`wsl --terminate modelhearth-test`, then open it again), `setup`
   again, `start`, `key add`, `test`. A last `setup` must change nothing.
5. Delete the distro with everything in it, and start your own Docker and stack again:

   ```powershell
   wsl --unregister modelhearth-test
   wsl -d Ubuntu -u root systemctl start docker
   uv run modelhearth start
   ```

Last done on 2026-12-16, on Ubuntu 26.04 with the default local model on an RTX 5070 Ti, and on Debian 13 with cloud models
only and no OpenRouter key. WSL can't show how NVIDIA's own Linux driver installs, or how much memory a computer that runs
only Linux lets the engine pin: that isn't tested yet.
