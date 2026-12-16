# Development

How to work on modelhearth. The rules for a change are in [AGENTS.md](../AGENTS.md), for people and agents alike. Paths
start at the top of the repo.

## From a checkout

```powershell
git clone https://github.com/seanmccu/modelhearth
cd modelhearth
uv run modelhearth --help
```

uv installs Python and the pinned tools. `uv run modelhearth` runs the checkout's code, with the same home folder and the
same containers as an installed modelhearth. `uv tool install .` installs the checkout.

The package uses only the standard library. Its commands are the public interface, and its Python API is internal. It
carries its defaults and the files it copies into containers.

## Testing and CI

**CI** is one workflow (`ci.yml` in `.github/workflows/`), run on every pull request, into the default branch or any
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

**On your computer,** the same checks from a checkout. `uv run modelhearth test` checks a running stack, and exits 1 if
something fails. CI can't do that part.

```powershell
python3 ci/check_repo.py     # the rules; any Python 3.11+
uv sync --locked
uv run pytest                # in parallel (-n 0: one at a time); --cov for coverage
uv run ruff check
uv run mypy
```

### On a fresh Linux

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

## Layout

```
pyproject.toml, uv.lock            the Python package modelhearth and its pinned tools
src/modelhearth/                   its code: cli.py is the command line, Stack its one entry point (internal)
  defaults/config.toml             the stack's settings: defaults that work for anyone, and the pins
  defaults/models.toml             the default model list: the local model, on Basalt and on vLLM
  _config.py, _settings.py         reading the settings: the defaults and your config.toml on top, checked
  _setup.py                        modelhearth setup: the card, .wslconfig, the distro, Docker, images, the model
  _local.py                        modelhearth model: which local models are here, downloading and deleting them
  _card.py, _hub.py, _disk.py      this computer's card, what Hugging Face has of a model, how much Docker can still store
  _userconfig.py                   writes a setting or a key's table to your config.toml and keeps the rest
  _openwebui.py                    installs Open WebUI as an app of its own, at the end of setup
  _starter.py                      the starter config.toml and models.toml modelhearth setup --models cloud writes
  _docker.py, _compose.py          Docker natively or in WSL ([docker] mode); the compose project modelhearth, rendered
  _engine.py, _engines.py          what an engine (the program that runs the local model) tells the rest; which one is used
  _vllm.py                         the vLLM engine: its flags, what setup fetches for it, startup milestones, activity view
  _server.py                       the local model's container: start, wait, status, test, activity, for any engine
  _bench.py                        the benchmarks
  _project.py                      the compose project's names: its services, volumes and the model's address
  _basalt.py                       the Basalt engine: its flags, setup, startup milestones, activity view
  _basalt_image.py                 builds the image Basalt runs in, from payload/basalt.Dockerfile and the [basalt] pins
  _gateway.py                      LiteLLM's containers: start, recreate, status, test, and the keys in it
  _keys.py                         the key commands
  _litellm.py, _tailnet.py         LiteLLM's secrets, keys and smoke test; the tailnet share
  _models.py                       the model list (models.toml): LiteLLM's config, with every cloud model's provider
                                   filters
  payload/host-setup.sh            what setup installs as root on Linux or in WSL (Docker Engine, the NVIDIA toolkit)
  payload/basalt.Dockerfile        the image Basalt runs in: its release and Python on NVIDIA's CUDA runtime, all pinned
  payload/basalt_pack.py           checks and downloads a Basalt model file into its volume, run by setup in the image
  payload/compose.open-webui.yaml  Open WebUI's compose file, for setup and for installing it by hand (docs/apps.md)
  payload/ec_probe.py              WSL2 pinned-memory go/no-go (no downloads), run by setup
tests/                             its pytest tests (settings/: a user's config.toml and models.toml for them)
ci/check_installed.py              checks that the installed package has every file it reads
ci/render_compose.py               renders the compose file from the defaults for CI
ci/check_repo.py                   checks the project's rules (AGENTS.md): pins, Renovate comments, the provider filters, ...
tools/pin.py                       for maintainers: pins the images by digest and checks LiteLLM's signature
docs/                              what the README links to
CHANGELOG.md                       what changed in each release
SECURITY.md                        how to report a vulnerability privately
LICENSE                            MIT
renovate.json                      Renovate's rules for this project
.gitleaks.toml                     the secret scan's settings for this folder
.gitattributes, .gitignore         line endings, and what git leaves out (secrets, logs, uv's caches)
.github/                           CI (ci.yml), releases to PyPI (release.yml), the pull request checklist and
                                   CODEOWNERS (the maintainer's approval is the one that counts)
```

## Updates

[Renovate](https://github.com/apps/renovate) opens a pull request for each pinned dependency that has a newer
release. `renovate.json` holds the rules, and a `# renovate:` comment above a line of
`src/modelhearth/defaults/config.toml` tells it where that pin comes from.

- **When:** daily, before 4am America/Chicago, for releases that have just turned 14 days old. A newer release that
  turns 14 days old while a PR is open updates that PR. Docker digest updates are the exception: monthly (below).
  Security fixes that OSV knows about (PyPI and npm packages only) skip both the wait and the schedule; for
  LiteLLM, which the tailnet reaches, that's the point.
- **One dependency per PR**, except the vLLM image and the expert-cache extension, which break each other. They come
  as one PR, and only after you tick them on Renovate's Dependency Dashboard issue.
- **LiteLLM** stays on its 1.108 LTS line; its PR changes `[litellm] version` only, and you add the digest with
  `uv run python tools/pin.py litellm`.
- **Postgres** stays on major version 16 (`[postgres] version`); a major upgrade needs a data migration.
- **Docker digests** (Postgres, vLLM) carry no release date, so the 14-day minimum can't apply to them. Check the
  image's date on Docker Hub before merging. Postgres' come on the first day of the month; vLLM's waits for the
  Dependency Dashboard (above).
- **Basalt's base images** (`[basalt.base]` CUDA, `[basalt.uv]`): monthly, and CUDA stays on 13, which Basalt is
  built for.
- **Open WebUI** (`src/modelhearth/payload/compose.open-webui.yaml`): its version, like any other. Only new installs get
  it. Try it as `docs/apps.md` says before merging, and when the image's size changed much, correct `DOWNLOAD` and `DISK`
  in `src/modelhearth/_openwebui.py`. The file's name has to start with `compose`, or Renovate doesn't find it.
- **Not tracked:** the local model's `revision` (`src/modelhearth/defaults/models.toml`), cosign (`COSIGN_VERSION` and
  its checksum in `tools/pin.py`), Basalt's release, Python and Python packages (below), and the tool versions in CI's
  `env:` block. Bump those by hand.

Each PR's description says how to apply it:

| PR updates | Apply it where the stack runs (check out the PR's branch first) |
|---|---|
| `[litellm] version` | `uv run python tools/pin.py litellm` (resolves and cosign-verifies the digest), commit `src/modelhearth/defaults/config.toml` to the branch, `uv run modelhearth restart litellm` |
| `[postgres] image` | `uv run modelhearth start litellm` (recreates Postgres) |
| `[vllm] image`, `[vllm.extension] commit` | `uv run modelhearth model download local/qwen4-35b-a3b-vllm` (pulls the image, puts the extension in its volume), then `uv run modelhearth model use local/qwen4-35b-a3b-vllm` |
| the package's tools and libraries (`uv.lock`) | nothing: `uv run` installs the new lock on the next command |
| `[basalt.base]`, `[basalt.uv]` | `uv run modelhearth model download local/qwen4-35b-a3b` (builds the new image), then, with that model in use, `uv run modelhearth restart model` |
| CI actions | nothing: CI on the PR is the test |

Then run `modelhearth test` and merge. CI has already checked the PR: a bad pin or a moved `# renovate:` comment fails
`ci/check_repo.py`. **Rollback** is reverting the PR's commit and applying again.

**`tools/pin.py`** turns the versions and tags in `src/modelhearth/defaults/config.toml` into digests, for maintainers,
in a checkout: `uv run python tools/pin.py` for every image, or with the names of some (`vllm`, `litellm`, `postgres`);
`--dry-run` only prints. It reads the digests from the registries' API (no Docker needed) and checks LiteLLM's signature
with cosign, which it downloads into `.build/pin` and checks against the checksum pinned in the script.

**Basalt** publishes no image, so `modelhearth` builds one from its release
([jesdga95/basalt](https://github.com/jesdga95/basalt/releases)) and gives it a local tag,
`modelhearth-basalt:<version>-<hash>`. The hash covers the Dockerfile and every pin, so a change to either makes a new
image and an unchanged one is never built twice. Renovate doesn't propose new releases, because a version without its
checksum can't be built. To move to another release, at least 14 days old:

1. Set `version` and `release_sha256` in `[basalt]` (`src/modelhearth/defaults/config.toml`). The release page shows
   the sha256 of `basalt-v<version>-linux-x64.tar.gz`; check it against a download of your own.
2. Compare the release's `requirements.txt` with the packages in `src/modelhearth/payload/basalt.Dockerfile`. For one
   that changed, put in the new version and the sha256 of its wheel for Python 3.12 on x86-64 Linux, from its files on
   PyPI. The build stops on a package or version that isn't there, or a wheel that doesn't match. Another Python
   (`[basalt.python]`) needs its own wheels' hashes, and a `[basalt.uv]` new enough to know that version.
3. Compare the release's list of models and the version of its model files (`model_file.py` in its `tools` folder) with `ARCHITECTURES`
   and `PACK_VERSION` in `src/modelhearth/_basalt.py`, and its `serve --help` with the flags there.
4. `uv run modelhearth setup` builds the image, then `uv run modelhearth restart model` and `uv run modelhearth test`.

Old images stay on disk until you delete them (`docker image ls modelhearth-basalt`, then `docker image rm`). They share
the CUDA layers, so each one after the first takes about 0.45 GB.

## Releases

Releases go to PyPI from `release.yml` in `.github/workflows/`, through trusted publishing (PyPI trusts that
workflow in the repo's `pypi` environment, so no token is stored). Each file it uploads carries a
[PEP 740](https://peps.python.org/pep-0740/) attestation saying which repo, workflow and tag built it, which PyPI
shows and anyone can verify. Push a tag `vX.Y.Z` matching the version in
`pyproject.toml` to build and publish the package. Run it by hand with `placeholder` on to publish a `0.0.0` that only
holds the name, for while the repo is private; it refuses once the name has a release.
