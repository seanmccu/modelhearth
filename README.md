# modelhearth

Paths and commands below are from this project's folder, the top of its repo.

Reproducible setup for running **Qwen4-35B-A3B (NVFP4)** on a **16 GB RTX 5070 Ti** under
**Windows 11 + WSL2**, using [Basalt](https://github.com/jesdga95/basalt). The model and the program that runs it can be swapped: the model list
also has the same model on **vLLM** with the [vllm-expert-cache](https://github.com/nick-pape/vllm-expert-cache)
extension, and takes others ([Switching](#switching)). A pinned **LiteLLM** gateway in front of it gives each
client (Open WebUI, OpenCode, ZeroClaw, tailnet users) its own key and budget, and adds optional
cloud models through OpenRouter. Coding agents (such as the agent platform's sandboxes) are clients of LiteLLM
too, each with its own key.

The local model and LiteLLM are the core. Two extras are optional: **Open WebUI**, a chat app in the browser, which is
on unless you [turn it off](#open-webui-off), and **Tailscale**, which only `modelhearth share` needs, to reach the
stack from your other devices.

Linux runs the same stack without WSL. **A Mac can't run local models**: it runs
LiteLLM's cloud models, and Open WebUI, only (see [Requirements](#requirements)).

From a checkout, everything runs **in place**: `modelhearth` (`uv run modelhearth`) reads its defaults from
`src/modelhearth/defaults/`, and nothing is copied to your home folder (`uv tool install .` also works, without a
checkout: see [Python package](#python-package)). `src/modelhearth/defaults/config.toml` holds the defaults and
the pins; your own values go in your `config.toml` (`%USERPROFILE%\.modelhearth\config.toml`), read on top (see
[Your settings](#your-settings)). The model, the expert-cache extension, vLLM's compile
cache, Basalt's home folder, LiteLLM's database and Open WebUI's data are Docker volumes of the compose project `modelhearth` (in WSL's
Docker, on its own disk). LiteLLM's secrets and client keys, Open WebUI's secret key, benchmark reports and the model
server's optional API key are in `modelhearth`'s home folder on Windows (`~\.modelhearth`). `modelhearth setup` is
idempotent: it checks each piece and only changes what's missing, so you can re-run it at any point.

The local model, LiteLLM, and the optional Open WebUI and tailnet shares are run by `modelhearth`, the Python package in this folder. From a
checkout it runs as `uv run modelhearth <command>`; below, `modelhearth` stands for that.

## What's captured

| Piece | Where | Pinned |
|---|---|---|
| WSL VM memory | `.wslconfig`, written by `modelhearth setup` (`src/modelhearth/_setup.py`) | `wsl.memory`, `wsl.swap` |
| systemd, git, Docker Engine, NVIDIA Container Toolkit | `src/modelhearth/payload/host-setup.sh` (run by `modelhearth setup` with sudo) | installer versions are current at run time |
| WSL2 go/no-go for the extension's pinned memory | `src/modelhearth/payload/ec_probe.py` (run by `modelhearth setup`) | |
| Extension and model in their volumes | `modelhearth setup` | `vllm.extension.commit`, the local model's `revision` |
| vLLM image | `vllm.image` (from tag `vllm.image_tag`) | sha256 digest |
| Extension | `vllm.extension.repo`, `vllm.extension.commit` | git commit |
| Basalt's image, built on this computer | `src/modelhearth/payload/basalt.Dockerfile`, built by `src/modelhearth/_basalt_image.py` | `[basalt]`: the release's version and sha256, the CUDA and uv images (sha256 digests), Python's version; the server's Python packages by sha256 in the Dockerfile |
| Model | the local model's `repo` and `revision` in the model list, and for Basalt its `file` | Hugging Face revision, and the file's `sha256` |
| The engine's launch flags | the local model's entry in the model list, made into the engine's command in `src/modelhearth/_vllm.py` or `_basalt.py` (`args`), in the compose service `model` (`_compose.py`) | |
| Open WebUI container (optional: `openwebui.enabled`), web search and Native function calling defaults | `src/modelhearth/_openwebui.py`, its compose service in `_compose.py` | `openwebui.image` (from tag `openwebui.image_tag`, sha256 digest), `openwebui.function_calling` |
| Tailscale shares (optional: LiteLLM `/v1`, and Open WebUI when it's on) | `modelhearth share` (`src/modelhearth/_tailnet.py`) | `[tailnet]` ports |
| LiteLLM gateway + Postgres | `modelhearth` (`src/modelhearth/`: `_compose.py`, `_litellm.py`, `_models.py`) | `litellm.image`, `postgres.image` (sha256 digests), `cosign.checksums_sha256` |
| The model list (each model once, with its limits) | `src/modelhearth/defaults/models.toml`, or `models.toml` beside your `config.toml` | |
| The defaults and pins | `src/modelhearth/defaults/config.toml` | every pin |
| Open WebUI settings, users, chats | `modelhearth backup` / `modelhearth restore` | backup zip (never commit it) |

## Requirements

- An x86-64 PC with Windows 11, NVIDIA driver with WSL support, an RTX 5070 Ti (or another 16 GB Blackwell card)
- 48 GB+ RAM recommended (the experts that don't fit on the card are pinned in RAM, ~17 GiB; Windows caps pinned memory near 50% of RAM)
- ~60 GB free disk on an SSD (Basalt's image ~6 GB, its model ~34 GB, plus headroom). To run the model on vLLM too, ~110 GB
  more (its image ~20 GB, its model ~43 GB, plus headroom)
- The GPU on a CPU-attached PCIe x16 slot (experts that aren't on the card come over PCIe)
- [uv](https://docs.astral.sh/uv/) for `modelhearth`: `winget install --id=astral-sh.uv -e`, and git
- On Linux: the same, without WSL (`modelhearth setup` installs Docker Engine with get.docker.com and the NVIDIA
  Container Toolkit with apt). Without an NVIDIA GPU, only LiteLLM (cloud models) and Open WebUI run: start with
  `modelhearth start --skip model`
- **On a Mac: no local models.** Basalt and vLLM need an NVIDIA GPU, and a Mac has none, so a
  Mac runs cloud models only, through LiteLLM and Open WebUI. Install Docker Desktop and uv (`brew install uv`)
  first. A first `modelhearth setup` sets up cloud models without asking ([Cloud only](#cloud-only)), and `start`,
  `test` and `status` leave the local model out without `--skip model`. Local models on a Mac are
  [issue #15](https://github.com/seanmccu/modelhearth/issues/15)
- **Cloud models only** (no GPU, no model to download): put a `models.toml` without the local model, only cloud ones,
  beside your `config.toml`, and point the client keys' `models` at them (see [Cloud only](#cloud-only)). Then none of
  the GPU, RAM and disk needs above apply
- Optional: [Tailscale](https://tailscale.com/download/windows), only if you share over the tailnet

## Fresh machine

```powershell
winget install --id=astral-sh.uv -e
git clone <this repo> $HOME\git\modelhearth
cd $HOME\git\modelhearth
uv run modelhearth setup
```

On a Mac, in Terminal (cloud models only):

```sh
git clone <this repo> ~/git/modelhearth
cd ~/git/modelhearth
uv run modelhearth setup
```

On a first setup (no `config.toml` of yours found yet) in a terminal, `modelhearth setup` asks whether to run a local model on
this computer's NVIDIA GPU or cloud models only. `--models local` or `--models cloud` answers it ahead, for a
script. On a Mac it doesn't ask: a Mac can't run the local model, so it takes cloud. Then it asks whether to run
Open WebUI too (Enter: yes); `--openwebui yes` or `--openwebui no` answers that one. No goes into your `config.toml`
([Turning it off](#open-webui-off)).

- **local:** the steps below, with the defaults (local models only).
- **cloud:** it writes a starter `config.toml` and `models.toml` into `modelhearth`'s home folder,
  `%USERPROFILE%\.modelhearth` (or the `config.toml` that `--config` or `MODELHEARTH_CONFIG` names, with `models.toml`
  beside it): a model list of two OpenRouter models (DeepSeek V4.1 Flash, GLM 5.3), and Open WebUI's key
  (`[litellm.keys.openwebui]`) allowed to use them. It then asks for your OpenRouter API key without showing it
  (Enter skips it; `modelhearth openrouter-key` adds it later), and sets up without the GPU, WSL's NVIDIA tools, the
  engine's image or the model ([Cloud only](#cloud-only)). It never replaces a file that's already there. Every
  command finds the home folder's files by itself; a file named with `--config` needs `--config` on every command,
  or `MODELHEARTH_CONFIG` set to it (`setx MODELHEARTH_CONFIG "<file>"` and a new terminal), as it says.

With a local model, `modelhearth setup` checks the NVIDIA driver and RAM, says whether Tailscale is there (it's optional), writes `.wslconfig` (`wsl.memory`, `wsl.swap`), then
in WSL installs what's missing (systemd, git, Docker Engine, the NVIDIA Container Toolkit; sudo asks for your Linux
password), builds Basalt's image, checks the card and the GPU in containers, pulls the other pinned images, and puts the
model into the `modelhearth` project's volumes. For a model on vLLM it pulls vLLM's image instead, runs the pinned-memory
probe once per driver, and puts the extension at `vllm.extension.commit` into its volume too. It
restarts WSL itself when systemd or the docker group needs it, and stops with a clear message where you have to
act: when Ubuntu isn't installed, run `wsl --install -d Ubuntu`, create your Linux user, then run it again.

On first run it downloads about 36 GB (what Basalt's image is built from, and the model), or 63 GB for vLLM. `--skip-model` leaves the model out. Cloud only, it
installs Docker in WSL and pulls the LiteLLM and Postgres images, and Open WebUI's when it's on.

Then bring up the rest, in this order:

```powershell
uv run modelhearth start            # the local model (~1 min, with its milestones), LiteLLM + Postgres,
                                                 # secrets, client keys, Open WebUI on http://localhost:3000 (pointed at LiteLLM)
uv run modelhearth test
```

For cloud models with a local one, or to change the key, store OpenRouter's key (typed without showing it, or
piped in) and restart LiteLLM if it's running:

```powershell
uv run modelhearth openrouter-key
uv run modelhearth restart litellm
```

With Open WebUI on, open http://localhost:3000 and create Open WebUI's admin account (the first account made is the admin). To bring
your old accounts and chats instead, see [Moving to another PC](#moving-to-another-pc).

The secrets and keys `modelhearth` makes go in its home folder, `~\.modelhearth` (`MODELHEARTH_HOME` moves it), which the
Claude desktop app sees the same as a real terminal, so `modelhearth` works from either.

Then set up the clients (OpenCode, ZeroClaw, tailnet users) as
described under [LiteLLM gateway](#litellm-gateway). The image digests are already pinned in
`src/modelhearth/defaults/config.toml`, so a fresh machine does not need `modelhearth pin`; that is only for upgrades. From then on,
`modelhearth start` starts the stack (see Daily use); the top README's "Running both" adds the agent sandboxes.
To share it on your tailnet (optional, with Tailscale installed): `modelhearth share`.

## Daily use

From the checkout (`cd $HOME\git\modelhearth`), `modelhearth` starts, stops and checks the whole stack, or the parts
`--skip` leaves in: `model` (the local model), `litellm` (with its Postgres) and `openwebui` (optional: they leave it out
by themselves while it's [turned off](#open-webui-off)).

```powershell
modelhearth start                         # all three; waits for the local model, "ready" after ~1 min (on vLLM ~3, and 10+ on its very first boot)
modelhearth stop                          # all three; the data stays in the volumes
modelhearth status                        # one line per part, plus every tailnet share on this PC (--json for scripts)
modelhearth test                          # local model: health, models, a chat; LiteLLM: gateway, keys, local chat and tool call,
                                       # cloud calls; Open WebUI: health, image, its connection to LiteLLM
modelhearth logs model --activity          # live activity: prefill and decode speed per request (below)
modelhearth logs model --follow            # its whole log (or litellm, openwebui); --tail N for the last N lines (200)
modelhearth --quiet test                  # any command: print only the !! and FAIL lines
modelhearth use                           # the model list's local models, the one in use marked
modelhearth use local/<name>              # switch to another one (below)
modelhearth restart model                 # after changing the local model in the model list (or litellm, openwebui)
modelhearth share                         # once; persists across reboots; shares LiteLLM's /v1, and Open WebUI when it's on (--no-openwebui to skip)
modelhearth share --stop                  # stop sharing them (--status lists them)
modelhearth bench                         # writing and reading speed; report saved in ~\.modelhearth\benchmarks
modelhearth backup                        # Open WebUI's accounts, chats and settings as a zip in ~\openwebui-backups
```

No window has to stay open. WSL shuts down a while after its last session ends, which would stop Docker, so
`modelhearth start` keeps a hidden WSL session open until `modelhearth stop` stops all three parts (it does nothing when
Docker isn't in WSL). LiteLLM, Postgres and Open WebUI restart with Docker, so they come back on their own
whenever WSL does; the local model waits for `modelhearth start`. Open WebUI, OpenCode and ZeroClaw all go through LiteLLM.

While the local model loads, `modelhearth start` prints each milestone (weights loaded, slots ready; on vLLM also the
extension, compile and CUDA graph capture) and a status line every 15 s with the current phase, VRAM and RAM. If the container dies, it
shows the last log lines. Ctrl+C stops watching, not the model. Before it starts the model it waits (up to `model.start_wait_minutes`)
until other programs hold less than `model.start_max_used_mib` of the GPU's memory. It starts LiteLLM and Open WebUI
first, so the gateway and the cloud models are up even when the local model has to wait or can't start. If a container that
isn't this stack's holds the local model's port (for example the `vllm` container the PowerShell scripts before `modelhearth` made,
which Docker starts again after a reboot), `start` names it and the commands that stop it for good, and `status`
shows the local model as "not this stack's container".

`modelhearth logs model --activity` is a live activity view (here of vLLM, fed by its `/metrics`):

```
[23:48:46] request started  (running 1, waiting 0)
[23:48:50]   generating at 88 tok/s | running 1, waiting 0 | KV cache 7%
[23:48:56] done (1 req): prompt 3,200 tok, prefill 800 tok/s, first token 4.1s | output 440 tok, decode 88 tok/s | MTP accept 70%
[23:49:40] expert cache hit rate 84%
[23:50:02] !! POST /v1/chat/completions -> HTTP 404  (unknown model name or wrong URL path?)
```

The `done` line uses vLLM's per-request timings, so its prefill and decode speeds are exact for
that request. Prefill counts only tokens actually computed, not prefix-cache hits. On Basalt the view comes from its log:
the same `generating` and `done` lines, with the share of drafted tokens it accepted.

Changing a setting takes effect on the next start after a stop, or right away with `modelhearth restart
model` (or `litellm`, `openwebui`). A new model (`repo`, `revision`, `folder`, `file`) or `vllm.extension.commit` needs `modelhearth setup`
first, which downloads it. `modelhearth start` leaves a model server that is already running alone.

Clients on the tailnet use **`http://<pc>.<tailnet>.ts.net:4000/v1`** (LiteLLM, model `local/qwen4-35b-a3b`, their
own key from `modelhearth key <name>`). The model server's port 8000 is not published on the tailnet, so
nothing there can skip LiteLLM's keys and budgets. If an older setup still publishes it, remove that
share with `tailscale serve --http=8000 off` and move those clients from `:8000/v1` and `qwen4` to
`:4000/v1`, `local/qwen4-35b-a3b` and a key.
Use the hostname that `modelhearth share` prints. The bare `100.x` IP returns `404 page not found`, because
Tailscale routes HTTP shares by hostname. If a client runs Open WebUI in Docker and can't
resolve the name, add `--add-host <pc>.<tailnet>.ts.net:<100.x IP>` to that container.

Open WebUI on your other devices (shared by `modelhearth share` unless it's turned off or you pass `--no-openwebui`):
**`https://<pc>.<tailnet>.ts.net:8443/`** (`tailnet.openwebui_https_port`). It uses the tailnet's HTTPS
certificate (MagicDNS and HTTPS certificates must be on in the Tailscale admin console) and publishes
the whole site, so Open WebUI's own login is what protects it.

Which devices reach these ports is set with a grant in the Tailscale admin console (Access controls),
for example:

```json
{"src": ["autogroup:member"], "dst": ["tag:llm-pc"], "ip": ["tcp:4000", "tcp:8443"]}
```

(`tag:llm-pc` is whatever tag or host name your PC has.) The agent platform publishes its Canvases on
other ports, which need a tighter grant: see its README.

## Your settings

Settings are TOML, read in layers, each over the one before:

1. `src/modelhearth/defaults/config.toml`: defaults that work for anyone, and the pins. Its comments describe
   each setting and what to run after changing it.
2. Your `config.toml`, read on top a key at a time: what differs on your PC. `modelhearth` takes the file
   `--config <file>` names, else the one `MODELHEARTH_CONFIG` names, else `config.toml` in its home folder,
   `%USERPROFILE%\.modelhearth` (`~/.modelhearth` on Linux or a Mac; `MODELHEARTH_HOME` names another) when there is one,
   else none: the defaults alone. A file that `--config` or `MODELHEARTH_CONFIG` names must exist.
3. Environment variables, one per setting: `MODELHEARTH_<TABLE>_<KEY>`, like `MODELHEARTH_MODEL_PORT` for `[model] port`
   or `MODELHEARTH_LITELLM_KEYS_OPENCODE_MODELS` for `[litellm.keys.opencode] models` (a list's items separated by
   spaces; a client key's only when a file has its table). One that names no setting is an error.

`modelhearth status`, `start`, `setup` and `test` say on their first line which settings they use; `modelhearth config`
prints what they end up with (`--json` for scripts). For example:

```toml
# %USERPROFILE%\.modelhearth\config.toml
[wsl]
memory = "48GB"

[litellm.keys.opencode]
budget = 10
models = ["local/qwen4-35b-a3b", "cloud/deepseek-v4.1-flash"]
```

Only settings the defaults have (and a `[litellm.keys.<name>]` table for each of your keys) are accepted: a name
`modelhearth` doesn't read is an error. `""` leaves an optional setting empty, like `litellm_http_port = ""` under
`[tailnet]`.
Pins (a setting named `image`, `image_tag`, `tag`, `version`, `commit` or ending in `sha256`) can't be changed in
your `config.toml` or by a variable. Keys and secrets never go in it. You can keep the home folder in a private git
repo of your own, or keep your `config.toml` in one and point `MODELHEARTH_CONFIG` at it (`setx MODELHEARTH_CONFIG
"C:\Users\<you>\git\<your settings repo>\config.toml"`, then open a new terminal; `models.toml` is read from beside it).

A `models.toml` beside your `config.toml` replaces `src/modelhearth/defaults/models.toml`, the model list (see
[LiteLLM gateway](#litellm-gateway)): that's where your cloud models go.

## LiteLLM gateway

LiteLLM runs next to the model server in WSL's Docker (the compose project `modelhearth`, with Postgres for keys and spend; it
reaches both on the project's network) and serves the
local model as `local/qwen4-35b-a3b` at `http://localhost:4000/v1` (the model server itself calls it `qwen4`), and as
`local/default`, the local model in use, whichever that is.
Model names follow `<local|cloud>/<model name with version>`.
Each client gets its own key, limited to the `models` in its `[litellm.keys.<name>]` table, with a 30-day `budget`, so
nothing shares the master key. The model server still listens on `127.0.0.1:8000` for tools on this PC (the live
monitor, benchmarks), but only LiteLLM is published on the tailnet.

LiteLLM shipped malware twice in 2026 (1.82.7/1.82.8 in March, 1.107.0 in October), so both images
are pinned by digest in `src/modelhearth/defaults/config.toml`, never by tag. `modelhearth pin` also checks LiteLLM's cosign
signature, but a signature only proves the image came from their pipeline (October's malware was
signed too). The protection that matters is choosing a release that has been public for 14+
days and pinning its digest.

**Commands:**

```powershell
modelhearth start --skip model,openwebui   # first run: secrets, both containers, client keys; later: re-applies key model access
modelhearth test --skip model,openwebui    # auth, key limits, pinned digest, local chat, local tool call, cloud chat, refused models
modelhearth key openwebui                 # print one client key (a [litellm.keys.<name>] table)
modelhearth key sandbox review plan       # several names: one name=key line each (piped to sandcrew gateway-key --role all)
modelhearth sync-keys                     # make missing keys and apply each key's models, LiteLLM running
modelhearth openrouter-key                # store OpenRouter's API key (asked without showing it, or piped in)
modelhearth restart litellm               # after changing the model list (models.toml) or litellm.env
modelhearth opencode --key opencode --out $env:USERPROFILE\.config\opencode\opencode.json   # OpenCode's entries
modelhearth logs litellm                  # its log (--follow to keep watching)
modelhearth stop --skip model,openwebui    # stops both containers; the database volume stays
modelhearth pin litellm postgres          # maintainers, upgrades only, in a checkout: resolve litellm.version + postgres.version to digests, verify, write src/modelhearth/defaults/config.toml (no names: all four images; --dry-run only prints)
```

`modelhearth pin` reads the digests from the registries' API (no Docker needed) and downloads cosign
(`cosign.version`) for this computer into its home folder. `cosign.checksums_sha256` pins the release's
checksums file, which lists every system's binary, and each download must match it; after a cosign
upgrade, empty it and the next pin records the new one.

`modelhearth` picks the Docker it uses with `[docker] mode`: `auto` (the default) uses a `docker` on this
computer when one answers (Docker Desktop), else Docker Engine in WSL (`wsl.distro`). The compose file
names no host paths (named volumes, LiteLLM's config inline) and goes to Docker on stdin, so secrets
are never written next to it. LiteLLM reaches the local model (`http://model:8000/v1`) and Postgres (`db:5432`) by
service name on the compose project's network.

**Clients** (keys never go in the repo or in your `config.toml`). Each one gets a table in your `config.toml`
(see [Your settings](#your-settings)), then `modelhearth sync-keys` (or the next `modelhearth start`) makes its key and
`modelhearth key <name>` prints it:

```toml
[litellm.keys.zeroclaw]     # the client's name: a-z, 0-9, _ and -
budget = 5                  # USD per 30 days; applies when the key is made (change it later in the admin UI)
models = ["local/qwen4-35b-a3b", "cloud/deepseek-v4.1-flash"]   # applied to the key on every start and sync-keys
```

- OpenCode, after adding a `[litellm.keys.opencode]` table:
  `uv run modelhearth opencode --key opencode --out $env:USERPROFILE\.config\opencode\opencode.json`
  (its entries for the models that key may use), then `setx LITELLM_API_KEY (uv run modelhearth key opencode)`
  and restart OpenCode.
- Your other clients (the maintainer's ZeroClaw, say): a `[litellm.keys.<name>]` table each, as above; keep their own
  provider entries with your settings too.
- Open WebUI: a fresh install starts out pointed at the gateway with its own key. One restored from an older
  setup keeps its connection: run `modelhearth key openwebui`, then in Admin Panel > Settings > Connections edit the
  existing OpenAI connection: URL `http://litellm:4000/v1` (LiteLLM's name on the compose project's network;
  `localhost` is the container itself), Auth `Bearer`, key = that value. Edit it rather than adding a second
  connection. Through LiteLLM the model is named as in its key's `models` (the local model in use, by its own name, with the defaults), so check its web search settings again
  (see [Web search](#web-search-native-function-calling)). `modelhearth test` fails while a connection points at
  `localhost`.
- Agent sandboxes (`sandcrew`): a key each, added like the other clients. `modelhearth key` with several names
  prints a `name=key` line for each, which `sandcrew gateway-key --role all` reads, so the keys never land on a
  command line: `uv run modelhearth key sandbox review plan | sandcrew gateway-key --role all`.
- Tailnet clients: `modelhearth share` publishes the gateway on
  `tailnet.litellm_http_port`; give them their own key (a `[litellm.keys.<name>]` table, then
  `modelhearth sync-keys` and `modelhearth key <name>`).

**Daily use:** nothing extra. Both containers restart with Docker, so they come up whenever WSL
does, for example when `modelhearth start` runs. `modelhearth status`, `modelhearth restart litellm` (after changing
the model list) and `modelhearth stop` (keeps the database) cover the rest.

**Admin UI:** open `http://localhost:4000/ui` on this PC (the tailnet share publishes only `/v1`, so
the UI isn't reachable from other machines). Log in as `admin` with the master key as the password.
To print it from PowerShell:

```powershell
Select-String '^LITELLM_MASTER_KEY=(.*)' $env:USERPROFILE\.modelhearth\litellm\litellm.env | ForEach-Object { $_.Matches.Groups[1].Value }
```

The master key is full admin access, so keep it to yourself. Use the UI for keys, budgets, spend and
logs. Keep models in the model list (`models.toml`) and leave "store model in DB" off, so the model setup stays in
git.

**Upgrading:** change `litellm.version` to a release that's 14+ days old with no advisory, run
`modelhearth pin litellm`, then `modelhearth restart litellm` and `modelhearth test`, and commit `src/modelhearth/defaults/config.toml`.

**The model list:** `modelhearth` makes LiteLLM's config from `models.toml`: the one beside your `config.toml`, else
`src/modelhearth/defaults/models.toml`, which has the same local model on each engine (no cloud models by default). Each model is there once, with
its context and output limits; LiteLLM reports those to every key that may use the model
(`GET /v1/model/info`), which is where the agent platform takes them from. A model list without the local model
gives a cloud-only stack (below). A local model's entry also says which engine runs it and how
([Tuning](#tuning-the-local-models-entry-in-the-model-list-then-modelhearth-restart-model-and-modelhearth-restart-litellm)). `src/modelhearth/defaults/models.toml` describes each field. `modelhearth opencode` prints OpenCode's
provider entries for it (`--key <name>`: only that key's models; `--out <file>`: write them there).

**Several local models:** the list can have more than one, each with its `engine` and settings, and, when it needs
another version than the pinned one, its own engine `image` (with its digest). The card runs one at a time: the one
`[model] use` names in your `config.toml`, or the list's first. `modelhearth setup` downloads that one, LiteLLM offers
it and the cloud models, and a client key may name the others too, for when they run.

<a id="switching"></a>**Switching between them:** `modelhearth use local/<name>` downloads the model if it isn't here
(the running one goes on meanwhile), writes `[model] use` to your `config.toml` (making the file if there is none),
stops the old one, starts the new one, recreates LiteLLM and checks it with a chat and a tool call. The local model is
away while the new one loads; the cloud models only for the seconds LiteLLM takes to restart. If the new one doesn't
start, it says the command that goes back.

Clients that name `local/default` go on working across a switch; a client that names one model gets an error while
another runs. So for a client whose settings name one model, put `local/default` in its key's `models` and in those
settings. For one that lists the models to pick from, put `local/*` in its key's `models`: the model in use, by its own
name. Open WebUI's key has that in the defaults; after a switch, pick the new name in the chats you go on with.

<a id="basalt"></a>**Basalt** is the engine the default local model runs on: `engine = "basalt"` in its entry. vLLM is the other.
[Basalt](https://github.com/jesdga95/basalt) is one program with hand-made kernels for NVIDIA Blackwell cards (RTX 50
series, driver 580 or newer). It runs only the models it has kernels for, from model files of its own (`.basalt`):
[its list](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/models/index.md) has Qwen4 35B-A3B, Qwen3.8 27B, Gemma 4
and others, with their files on Hugging Face. The default model is one of them. An entry for another:

```
[[model]]
name = "local/gemma-4-26b-a4b"
title = "Gemma 4 26B-A4B"
engine = "basalt"
repo = "jesdga/Gemma-4-Basalt"
revision = "cb6c5e5d400c0a0640bc64974449ac3cb367bb8e"
file = "Gemma-4-26B-A4B-it-NVFP4-F8.basalt"
sha256 = "47b5c5a4fcabee663544a4a6b1f7551bfe780b4925b02b6f1cd0ff5ae8e2db9d"
served_names = ["gemma4"]
context = 131072
output = 32768
kv = "fp8"
max_running = 4
```

Some need a larger card than 16 GB: each model's page there says what it takes. Basalt can keep the experts of some in RAM
(Qwen4 35B-A3B and Gemma 4 26B-A4B, for example). Others, like Qwen3.6 35B-A3B, must fit on the card whole.

`modelhearth setup` (or `use`) builds Basalt's image, reads the start of the model's file over the network and stops if
this Basalt can't run the model, before it downloads the rest. A download that stopped goes on where it was, and the
whole file's sha256 is checked. Each file has a folder of its own in the models volume, `basalt/<the first 12 digits of its
sha256>`, so a newer version never replaces the one in use; delete the folders you no longer need. Keep the model on an SSD: Basalt reads part of it while it answers. Its API is like
vLLM's, reached the same way and no further: on this PC's loopback, and by LiteLLM and Open WebUI on the project's
network. It refuses requests for any other host name.

<a id="cloud-only"></a>**Cloud only:** a model list with no model that has an `engine` has no local model.
`modelhearth setup --models cloud` writes such a list for you (above). `modelhearth setup` then skips the GPU check, the NVIDIA tools, the engine's image and the model download, on any
computer, and `modelhearth start`, `test` and `status` leave the local model out without `--skip model` (`status` shows it as
`off`; `stop` still stops a model server left from before). A Mac leaves the local model out the same way, whatever its model list
says. Each client key's `models` in your `config.toml` has to name
models from your list, Open WebUI's too unless it's off, since the defaults name the local one. For example, side by side:

```
# models.toml
[[model]]
name = "cloud/deepseek-v4.1-flash"
title = "DeepSeek V4.1 Flash"
openrouter = "deepseek/deepseek-v4.1-flash"
open_weights = true
context = 1000000
output = 32000

# config.toml
[litellm.keys.openwebui]
models = ["cloud/deepseek-v4.1-flash"]
```

The provider filters apply to every cloud model all the same. Add OpenRouter's key as described below.

**Cloud models (OpenRouter):** for example the maintainer's:

| Model | Role | Price with the filters below (per 1M tokens, in / out) |
|---|---|---|
| `cloud/deepseek-v4.1-flash` | cheap everyday model and coder | about $0.10 / $0.30 |
| `cloud/deepseek-v4-pro-0813` | planner | about $1.30 / $4.00 |
| `cloud/glm-5.3` | reviewer (a different model family) | about $0.60 / $2.50 |

Clients use them only when you pick them by name. Which keys may call which models is set by each key's
`models` (`[litellm.keys.<name>]`: Open WebUI's in `src/modelhearth/defaults/config.toml`, yours in your `config.toml`) and re-applied on every
`modelhearth start` and `modelhearth sync-keys`. Every cloud model sends the same OpenRouter provider filters, which
`modelhearth` adds to each one itself (`src/modelhearth/_models.py`; `ci/check_repo.py` enforces them):

- `data_collection: deny`: only hosts that don't keep or train on prompts.
- `quantizations` fp8 or better, for models marked `open_weights = true`: the cheapest hosts often run fp4
  builds that score below the published benchmarks. Don't mark a closed model (OpenAI, Anthropic): OpenRouter
  lists their hosts' quantization as unknown, so the filter would leave no host.
- `ignore`: China-based providers, by parent company (OpenRouter lists some of them as Singapore):
  Baidu, Alibaba, DeepSeek, Z.AI, StreamLake, StepFun, SiliconFlow, Moonshot, MiniMax, Tencent,
  Xiaomi, Novita and Nex AGI. It's a blocklist, so a China-based host that joins OpenRouter later
  gets through until it's added. The models themselves are Chinese open-weight models, run by
  hosts outside China.

`modelhearth test` calls each cloud model a client key may use (once OpenRouter's key is stored), so a filter that
leaves a model with no host fails there.

**Always, when adding a cloud model or provider:** never send prompts to a host that keeps or
trains on them, or to a China-based provider.

- A new OpenRouter model: add a `[[model]]` to your `models.toml` with its `openrouter` id and limits
  (`open_weights = true` unless it's a closed model), name it `cloud/<model name with version>`, add it
  to the `models` of the client keys that should use it, then `modelhearth restart litellm`, `modelhearth sync-keys` and
  `modelhearth test`. The agent sandboxes take it from their keys on their next `sandcrew configure`.
- A China-based provider new to OpenRouter: add its slug to `CHINA_PROVIDERS` in
  `src/modelhearth/_models.py` and in `ci/check_repo.py`. OpenRouter's
  [providers list](https://openrouter.ai/api/v1/providers) gives the slugs; judge by parent
  company, since it lists some Chinese companies as Singapore.
- A provider other than OpenRouter: only if it offers the same guarantees (no retention or training
  on prompts, not China-based). Write down how it meets them in this section.

Setup:

1. Run `modelhearth openrouter-key`: it asks for the key without showing it (or reads it from a pipe) and stores it
   as `OPENROUTER_API_KEY` in `litellm.env` in `~\.modelhearth\litellm` (never the repo). In your
   OpenRouter account, set a credit limit. Turning off providers that may train on your prompts
   there too is a good backstop; the config already asks for it on every request.
2. `modelhearth restart litellm`, then `modelhearth test`.
3. Open WebUI lists the new models automatically. They get the global web search defaults (see
   [Web search](#web-search-native-function-calling)); a model's own settings in Admin Panel >
   Settings > Models win over them.

Automatic fallback from the local model to a cloud one is not enabled yet: it needs `litellm.version` 1.108.22 or
later (fallbacks are broken from 1.108.6) and a field for it in the model list.

Secrets live in `modelhearth`'s home folder, `~\.modelhearth\litellm` (`db.env`, `litellm.env`,
`keys/`), which only you, administrators and SYSTEM can read. Don't change `LITELLM_SALT_KEY` after the
first start: it encrypts credentials stored in Postgres.

## Open WebUI

Open WebUI is optional, and on by default. It runs as the official image (`openwebui.image`, pinned by digest) in the compose project, on
http://localhost:3000 (`openwebui.port`). Its accounts, chats, settings and uploads are in the volume
`modelhearth_openwebui`, and its secret key (which keeps logins valid) in `~\.modelhearth\openwebui\secret_key`.
It is published on this PC's loopback only (the PowerShell version's uvx listened on every address); other
devices reach it through the tailnet share, behind its login. It reaches LiteLLM as `http://litellm:4000/v1`.

```powershell
modelhearth backup                        # a zip in ~\openwebui-backups (or --to <folder>); Open WebUI stops for it
modelhearth restore <zip>                 # replaces the data; what it replaces is backed up first
modelhearth logs openwebui --follow
```

Both take the PowerShell version's backup zips too. A backup holds private data and the secret key: keep it out of
git. Before an upgrade (`openwebui.image_tag`, then `modelhearth pin openwebui` and `modelhearth restart openwebui`), make a
backup: Open WebUI migrates its database on start, and an older version can't read it afterwards.

<a id="open-webui-off"></a>**Turning it off:** every other client works without it, through LiteLLM. A first
`modelhearth setup` asks; later, this writes `enabled = false` under `[openwebui]` to your `config.toml`, then stops the
one that runs:

```powershell
modelhearth setup --openwebui no
modelhearth stop --skip model,litellm
```

From then on `setup` doesn't download its image, `start`, `test` and `share` leave it out, and `status` shows it as `off`
(or as `running`, until you stop one from before). `modelhearth stop` still stops one that runs. No LiteLLM key is made
for it; one it already has is kept, and so are its accounts and chats, in their volume (`backup` and `restore` still
work). If you shared it on the tailnet, run `modelhearth share --stop`, then `modelhearth share` again: Tailscale keeps
a share until it's told to stop. Without Open WebUI the defaults have no client key, so add one for each of your clients
([LiteLLM gateway](#litellm-gateway)).

**Turning it on again** brings back its accounts and chats:

```powershell
modelhearth setup --openwebui yes
modelhearth start
```

## Web search (Native function calling)

Open WebUI's web search runs in Native mode: the model gets `search_web` and `fetch_url` as tools,
decides when to call them, and can search, then open a result page, then answer. (Legacy mode
searched once up front and pasted the results into the prompt.) Three pieces make it work:

- **The local model's engine** parses its tool calls. Basalt does by itself, for every model it runs; vLLM needs
  `--enable-auto-tool-choice --tool-call-parser qwen4` in the
  model's `args` (`src/modelhearth/defaults/models.toml`), matching `--reasoning-parser qwen4`. (`--enable-prompt-tokens-details`,
  which modelhearth always adds, puts the prefix-cache hits into each response's usage, so OpenCode's token counts
  show them.)
- **LiteLLM** passes `tools` and `tool_choice` through to it unchanged. `modelhearth test` checks
  it with a real tool call to the local model.
- **Open WebUI**: `modelhearth` passes the global model defaults from its settings to its container: Function
  Calling `openwebui.function_calling` (`native`), plus the Web Search capability and Web Search on under
  Default Features, for every model. Web search is on, and searches use `openwebui.web_search_engine`.

Open WebUI reads those defaults on its first run only; after that its database wins. On an
existing install, set them in Admin Panel > Settings > Models (Default Model Params, or per model
under Advanced Params > Function Calling). A model set to Legacy there stays Legacy.

To check it: start a chat with web search on and ask something that needs two steps (for example,
"find the latest vLLM release notes and summarize the first item"). The reply should show
`search_web` and then `fetch_url` tool calls rather than a block of injected sources. A chat with
web search off should answer normally.

## Moving to another PC

1. On the old PC: run `modelhearth backup`. The zip goes to `~\openwebui-backups`.
2. On the new PC: clone this repo, bring your `config.toml` and `models.toml` (copy those two files from
   `%USERPROFILE%\.modelhearth`, not the rest of the folder, which the next paragraph covers; or clone the repo you keep them in and point `MODELHEARTH_CONFIG` at the file; see [Your settings](#your-settings)),
   adjust them if anything differs, and run `modelhearth setup`
   (with Open WebUI on) and the steps after it under [Fresh machine](#fresh-machine), without making an account in Open WebUI.
3. Run `modelhearth restore <path to zip>`. Open WebUI starts again with your accounts and chats.

LiteLLM's secrets and keys (`~\.modelhearth\litellm`) and its Postgres data (spend history) are not in
the backup. The new PC generates new keys, so give each client its new one (`modelhearth key <name>`, piped to
`sandcrew gateway-key` for the agent sandboxes): OpenCode's
`LITELLM_API_KEY`, ZeroClaw's api_key, Open WebUI's connection, and your tailnet users. Store OpenRouter's key
again with `modelhearth openrouter-key`. To keep the old keys instead, move LiteLLM's database too (the volume
`modelhearth_litellm-db`, for example with pg_dump and restore) along with that folder: the keys live in the database,
so the folder alone leaves keys the new one doesn't know.

The backup carries Open WebUI's connections, per-model settings (web search capability,
default features, Native function calling), users and chats, plus its secret key, so
existing logins stay valid. It contains private data: keep it out of git.

## Not captured here (by design)

- **Your own settings** (your client keys, budgets and models, WSL's memory): your `config.toml` and the
  `models.toml` beside it, in `%USERPROFILE%\.modelhearth` or wherever `MODELHEARTH_CONFIG` points, ideally in a private
  git repo of their own (see [Your settings](#your-settings)). This repo holds only the defaults.

- **Tailscale access** (who can reach this machine, node sharing) is managed in the Tailscale
  admin console. To manage it as code too, use Tailscale's Terraform provider or keep the tailnet
  policy file in git with their GitOps workflow.
- **Open WebUI's first-run admin account** on a brand-new install with no backup to restore. Its
  web search and function calling defaults are captured (see
  [Web search](#web-search-native-function-calling)); anything else set per model is not.
- **The local model server's API key:** off by default (it listens on this PC's loopback only, and the tailnet reaches it
  through LiteLLM's keys). To require one, put a random string in `~\.modelhearth\model\api_key`,
  then `modelhearth restart model` and `modelhearth restart litellm` (LiteLLM sends it). It stays out of the repo on
  purpose.

## Tuning (the local model's entry in the model list, then `modelhearth restart model` and `modelhearth restart litellm`)

The local model's entry in the model list describes it whole: where it comes from, how its engine
serves it and what it needs from your card; `src/modelhearth/defaults/models.toml` describes each field. Its defaults are for
Qwen4 35B-A3B NVFP4 on a 16 GB NVIDIA Blackwell card (an RTX 5070 Ti) with 48 GB+ of RAM. Basalt fits itself to the card:
it keeps as many of the model's experts there as fit and the rest in RAM. The vLLM entry's numbers are set by hand, following
[Nick Pape's onboarding guide](https://github.com/nick-pape/vllm-expert-cache/blob/5ea32b9490524517bf4b0f3fbc9941d49f39028b/docs/ONBOARDING-RTX-5070-TI.md) for that card ("the guide"). On another card, start from the guide's
"How to: change the suggested config".

A `models.toml` beside your `config.toml` replaces `src/modelhearth/defaults/models.toml` whole, so copy the local model's entry from it
and change what you need there. Another model (`repo`, `revision`, `folder`) needs `modelhearth setup`, which downloads
it, before `modelhearth restart model`; another engine version (`vllm.image`, `[basalt]`) is a reviewed edit of `src/modelhearth/defaults/config.toml`,
since it's a pin.

| In the entry | Effect |
|---|---|
| `context` | Context length, for Basalt and vLLM alike. A longer one takes room on the card from the model's experts, which makes it slower. |
| `context`, `kv_cache_bytes` | On vLLM, the context (`--max-model-len`) and the KV pool behind it; change them together. 64k = `65536` / `920000000`; 128k = `131072` / `1400000000` and lower the expert cache's `active` by ~7 slots. The pool is shared, so one very long session leaves less room for a second request. |
| `max_batched_tokens` | vLLM only: prefill chunk size. 2048 (default here) takes long-prompt prefill from ~1.2k to ~3k t/s in the guide's emulation for ~0.7 GB of GPU memory; 512 is the guide's base config. |
| `vision` | `false` (default here) is text only. On Basalt, `true` takes room on the card only while it reads an image. On vLLM, `false` passes `--language-model-only`, which frees ~850 MiB to pay for the 2048 chunks. If you need image input: `vision = true` with `max_batched_tokens = 1024`. |
| `served_names` | Model IDs clients may ask the engine for: the first is the one LiteLLM uses, the rest are aliases (Basalt takes one name). After changing the first, also `modelhearth restart litellm`. |
| `image` | The engine's image for this model only, with its digest (`repo/name@sha256:...`), for a model that needs another version than the one `config.toml` pins. |
| `args` | Its engine's other flags. The default vLLM entry's: Qwen4's reasoning and tool parsers, the NVFP4 KV cache, 20 GB of experts offloaded to RAM, one speculative token, two requests at once. |
| `kv`, `max_running` | Basalt only: the KV cache's format (for Qwen `int8` or the smaller `nvfp4`, for Gemma 4 `fp8`), and how many requests run at once. They share one KV pool, which always holds one conversation of the whole `context`. |
| `[model.expert_cache]` | vLLM only: runs the vllm-expert-cache extension (`[vllm.extension]` in the defaults), for the mixture-of-experts models it supports. Without it, the extension, its volume and `modelhearth setup`'s pinned-memory probe stay out. |
| its `active` | Expert bank slots per layer. 56 (default here) pays for 128k context; 64 leaves room for a monitor on the card; 72 is the guide's default. Each 8 slots costs ~0.53 GiB. |
| its `slots` | Slots reserved, so the bank can grow live with `ec_resize` (default 96). |
| its `host_rows` | Host pool: system RAM holds only experts not in the bank. `"auto"` = `256 - active + 6`, ~4.4 GB less RAM once warm for ~1.5% speed; `256` = off. Boot peak RAM is unchanged. |

`model.start_max_used_mib` (`[model] start_max_used_mib` in your `config.toml`) is the start-up guard: how much VRAM other
apps may hold before the local model waits.

On vLLM, the 2048-chunk and vision-off defaults follow the guide (addendum, 2026-12-06), which marks them as estimates until
validated on a real 16 GB card. After a few requests the bank must still hold `active` slots: `modelhearth logs model
--activity` shows `bank N slots` with the hit rate and warns if the bank is empty, in which case lower `active` by 8.
With vision off, image uploads (for example in Open WebUI) fail with an error.

You can resize vLLM's bank live: `curl -s -X POST localhost:8000/collective_rpc -d '{"method":"ec_resize","args":["72"]}'` (in WSL, or
`curl.exe` on Windows).

## Benchmarks

```powershell
modelhearth bench                 # writing speed x2 (cold, warm), prompt reading, vLLM's counters, VRAM
modelhearth bench decode          # writing only; or prefill, reading only
```

Each run is saved to `~\.modelhearth\benchmarks\<timestamp>.txt` (the PowerShell version's are in
`~/vllm/benchmarks` in WSL), with the engine, its settings and VRAM recorded alongside, so you can
compare before and after a change. Each section ends with a `SUMMARY` line. Pause other clients (Open WebUI,
tailnet users, the agents) first; they skew the numbers.

It is the same benchmark on either engine: four prompts one at a time, then with two and with four requests at once (an
engine set to fewer makes the rest wait), then prompts of up to 16,000 words. Measured on an RTX 5070 Ti (PCIe Gen4 x16, 64 GB
RAM, a desktop running on the card) on 2026-12-15, with Qwen4 35B-A3B at 128k context, in tokens a second:

| | Basalt 0.7.3 (the default) | vLLM (`local/qwen4-35b-a3b-vllm`) |
|---|---|---|
| One request | 201 to 215 | 65 |
| Two at once, together | 247 to 268 | 81 |
| Four at once, together | 297 to 325 | 80 (at most two run) |
| Reading a 16,000-word prompt | 3,520 to 3,760 | 1,570 |

## Python package

The stack is the `modelhearth` command, a Python package in this folder. Its commands are its public interface; its
Python API is internal and may change in any release, so scripts run the commands (`status --json`
and `config --json` for what they need to read). It replaced the PowerShell and bash scripts; `uv tool install .` makes
`modelhearth` a command on your PATH. The package carries its defaults (`src/modelhearth/defaults/`: `config.toml` and
`models.toml`), so an installed `modelhearth` needs no checkout; `modelhearth config` shows which files it read
(`defaults`, and your `config`). Only `modelhearth pin`
needs a checkout, since it writes the defaults that git tracks.

```powershell
uv run modelhearth --help
uv run modelhearth config               # the settings it reads (the defaults and your config.toml), checked
uv run pytest; uv run ruff check; uv run mypy
```

**Releases** go to PyPI from `release.yml` in `.github/workflows/`, through trusted publishing (PyPI trusts that
workflow in the repo's `pypi` environment, so no token is stored). Each file it uploads carries a
[PEP 740](https://peps.python.org/pep-0740/) attestation saying which repo, workflow and tag built it, which PyPI
shows and anyone can verify. Push a tag `vX.Y.Z` matching the version in
`pyproject.toml` to build and publish the package. Run it by hand with `placeholder` on to publish a `0.0.0` that only
holds the name, for while the repo is private; it refuses once the name has a release.

## Updates

[Renovate](https://github.com/apps/renovate) opens a pull request for each pinned dependency that has a newer
release. `renovate.json` holds the rules, and a `# renovate:` comment above a line of
`src/modelhearth/defaults/config.toml` tells it where that pin comes from.

- **When:** daily, before 4am America/Chicago, for releases that have just turned 14 days old. A newer release that
  turns 14 days old while a PR is open updates that PR. Docker digest updates are the exception: monthly (below).
  Security fixes that OSV knows about (PyPI and npm packages only) skip both the wait and the schedule; for
  LiteLLM, which the tailnet reaches, that's the point. Open WebUI is tracked as a Docker image, which OSV doesn't
  cover: watch its releases for security fixes.
- **One dependency per PR**, except the vLLM image and the expert-cache extension, which break each other. They come
  as one PR, and only after you tick them on Renovate's Dependency Dashboard issue.
- **LiteLLM** stays on its 1.108 LTS line; its PR changes `[litellm] version` only, and you add the digest with
  `modelhearth pin litellm`.
- **Postgres** stays on major version 16 (`[postgres] version`); a major upgrade needs a data migration.
- **Docker digests** (Postgres, vLLM) carry no release date, so the 14-day minimum can't apply to them. Check the
  image's date on Docker Hub before merging. Postgres' come on the first day of the month; vLLM's waits for the
  Dependency Dashboard (above).
- **Basalt's base images** (`[basalt.base]` CUDA, `[basalt.uv]`): monthly, and CUDA stays on 13, which Basalt is
  built for.
- **Not tracked:** the local model's `revision` (`src/modelhearth/defaults/models.toml`), `[cosign] version` (empty
  `checksums_sha256` with it), Basalt's release, Python and Python packages (below), and the tool versions in CI's
  `env:` block. Bump those by hand.

Each PR's description says how to apply it:

| PR updates | Apply on the PC (check out the PR branch first) |
|---|---|
| `[litellm] version` | `uv run modelhearth pin litellm` (resolves and cosign-verifies the digest), commit `src/modelhearth/defaults/config.toml` to the branch, `uv run modelhearth restart litellm` |
| `[postgres] image` | `uv run modelhearth start --skip model,openwebui` (recreates Postgres) |
| `[openwebui] image_tag`, `image` | `uv run modelhearth backup` first, then `uv run modelhearth restart openwebui` |
| `[vllm] image`, `[vllm.extension] commit` | with a model on vLLM in use (`uv run modelhearth use local/qwen4-35b-a3b-vllm`): `uv run modelhearth setup` (pulls the image, puts the extension in its volume), then `uv run modelhearth restart model` |
| the package's tools and libraries (`uv.lock`) | nothing: `uv run` installs the new lock on the next command |
| `[basalt.base]`, `[basalt.uv]` | with a model on Basalt in use: `uv run modelhearth setup` (builds the new image), then `uv run modelhearth restart model` |
| CI actions | nothing: CI on the PR is the test |

Then run `modelhearth test` and merge. CI has already checked the PR: a bad pin or a moved `# renovate:` comment fails
`ci/check_repo.py`. **Rollback** is reverting the PR's commit and applying again. Open WebUI is the exception: it
migrates its database on start, so restore the backup with `uv run modelhearth restore <zip>` too.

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
3. Compare the release's list of models and the version of its model files (`tools/model_file.py`) with `ARCHITECTURES`
   and `PACK_VERSION` in `src/modelhearth/_basalt.py`, and its `serve --help` with the flags there.
4. `uv run modelhearth setup` builds the image, then `uv run modelhearth restart model` and `uv run modelhearth test`.

Old images stay on disk until you delete them (`docker image ls modelhearth-basalt`, then `docker image rm`). They share
the CUDA layers, so each one after the first takes about 0.45 GB.

## Testing and CI

**CI** is one workflow (`ci.yml` in `.github/workflows/`), run on every pull request, into the default branch or any
other, and on every push to `main` and `feature/*` branches (which collect several pull requests to test together).
Every path in it starts at its `PROJECT` folder, `.` here. CI can't reach a GPU, WSL or Docker volumes with a model,
so it checks everything else:

| Job | What it checks |
|---|---|
| what changed | on a pull request, whether it changes the project; the other jobs skip if not |
| rules, shell scripts and compose file | the rules in AGENTS.md that a script can check (`ci/check_repo.py`: pins by digest and exact version, the local model's revision a full commit hash, each `# renovate:` comment matched by `renovate.json`, LF in git, no PowerShell, the paths the README and AGENTS.md name exist, every cloud model gets the privacy and provider filters, model names are `<local\|cloud>/<name>` and each client key's are in the model list, `exclude-newer` of 14 days and a `uv.lock`), then `bash -n` and shellcheck on the scripts, and `docker compose config` on the compose file as `modelhearth` renders it (`ci/render_compose.py`) |
| Python (each system) | on Linux, Windows and macOS, with the tools `uv.lock` pins: ruff, mypy (strict), pytest (the settings, the shared modules, the command line, each part against a fake Docker, and the scripts Open WebUI's image runs). On Linux, `pytest --cov` also fails below the coverage floor in `pyproject.toml`. Then the package is built as a wheel and its `config` runs installed, outside the checkout |
| secret scan | gitleaks over the whole history (`.gitleaks.toml`) |
| all checks | passes when every other job passed or skipped: the one check to require |

**Where it runs:** the `pick` job sends each system's jobs to self-hosted runners
([runshed](https://github.com/seanmccu/runshed)) while their heartbeat (the repo variables
`RUNSHED_WINDOWS_SEEN`, `RUNSHED_LINUX_SEEN`, `RUNSHED_MACOS_SEEN`) is under 3 minutes old, else to
GitHub's `windows-latest`, `ubuntu-latest` or `macos-latest`. On a pull request whose jobs went to GitHub's runners,
`pick` says so in a comment; that comment is the only reason it has `pull-requests: write`.

To make CI a gate, protect the default branch with a ruleset that requires a pull request and the
`modelhearth: all checks` job. Requiring that one rather than each job means a job added, renamed or skipped needs no
change to the ruleset.

**On this PC**, with the stack running: `modelhearth test` checks the local model's health, models and a chat, LiteLLM, and Open
WebUI's health and its connection to LiteLLM when it's on (`--skip openwebui` leaves a part out), and exits with code 1 if one
fails. The checks CI runs, from a checkout (uv installs Python and the pinned tools):

```powershell
python3 ci/check_repo.py     # the rules; any Python 3.11+
uv sync --locked
uv run pytest                # in parallel (-n 0: one at a time); --cov for coverage
uv run ruff check
uv run mypy
```

## Layout

Paths from this project's folder, the top of its repo.

```
pyproject.toml, uv.lock            the Python package modelhearth and its pinned tools
src/modelhearth/                   its code: cli.py is the command line, Stack its one entry point (internal)
  defaults/config.toml             the stack's settings: defaults that work for anyone, and the pins
  defaults/models.toml             the default model list: the local model, on Basalt and on vLLM
  _config.py, _settings.py         reading the settings: the defaults, your config.toml, MODELHEARTH_* variables; checked
  _setup.py                        modelhearth setup: .wslconfig, the distro, Docker, the GPU, the probe, images, extension, model
  _use.py                          modelhearth use: which local model is in use
  _userconfig.py                   writes one setting to your config.toml and keeps the rest (use, setup --openwebui)
  _starter.py                      the starter config.toml and models.toml modelhearth setup --models cloud writes
  _docker.py, _compose.py          Docker natively or in WSL ([docker] mode); the compose project modelhearth, rendered
  _engine.py, _engines.py          what an engine (the program that runs the local model) tells the rest; which one is used
  _vllm.py                         the vLLM engine: its flags, what setup fetches for it, startup milestones, activity view
  _server.py                       the local model's container: start, wait, status, test, activity, for any engine
  _bench.py                        the benchmarks
  _project.py                      the compose project's names: its services, volumes and the model's address
  _basalt.py                       the Basalt engine: its flags, setup, startup milestones, activity view
  _basalt_image.py                 builds the image Basalt runs in, from payload/basalt.Dockerfile and the [basalt] pins
  _openwebui.py                    Open WebUI's environment, and the scripts its image runs (backup, restore, migration)
  _litellm.py, _pin.py, _tailnet.py  LiteLLM's secrets, keys and smoke test; pinning and cosign; the tailnet shares
  _models.py                       the model list (models.toml): LiteLLM's config, with every cloud model's provider
                                   filters, and OpenCode's entries
  payload/host-setup.sh            what setup installs as root on Linux or in WSL (Docker Engine, the NVIDIA toolkit)
  payload/basalt.Dockerfile        the image Basalt runs in: its release and Python on NVIDIA's CUDA runtime, all pinned
  payload/basalt_pack.py           checks and downloads a Basalt model file into its volume, run by setup in the image
  payload/ec_probe.py              WSL2 pinned-memory go/no-go (no downloads), run by setup
tests/                             its pytest tests (settings/: a user's config.toml and models.toml for them)
ci/render_compose.py               renders the compose file from the defaults for CI
ci/check_repo.py                   checks the project's rules (AGENTS.md): pins, Renovate comments, the provider filters, ...
renovate.json                      Renovate's rules for this project, written for its own repo (the top renovate.json is built from it)
.gitleaks.toml                     the secret scan's settings for this folder
.gitattributes, .gitignore         line endings, and what git leaves out (backups, secrets, logs, uv's caches)
.github/                           CI (ci.yml), releases to PyPI (release.yml), the pull request checklist and
                                   CODEOWNERS (the maintainer's approval is the one that counts)
```
