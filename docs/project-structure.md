# Project structure

Where everything is in the repo. How the parts work together when they run: [design.md](design.md).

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
                                   --fix writes the pointers in .claude/skills/
tools/pin.py                       for maintainers: pins the images by digest and checks LiteLLM's signature
docs/                              what the README links to
.agents/skills/                    steps for coding agents, a folder with a SKILL.md for each task: update-pins
.claude/skills/                    a pointer to each of them for Claude Code, which reads only this folder
CONTRIBUTING.md                    what is welcome, and how to work from a checkout
CHANGELOG.md                       what changed in each release
SECURITY.md                        how to report a vulnerability privately
LICENSE                            MIT
renovate.json                      Renovate's rules for this project
.gitleaks.toml                     the secret scan's settings for this folder
.gitattributes, .gitignore         line endings, and what git leaves out (secrets, logs, uv's caches)
.github/                           CI (ci.yml), releases to PyPI (release.yml), the pull request checklist and
                                   CODEOWNERS (the maintainer's approval is the one that counts)
```
