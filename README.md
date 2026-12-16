# modelhearth

**Run a fast AI model on your own RTX 50 series graphics card, use cloud models next to it, and give every app its own key.**

Engines like Basalt and vLLM get the most out of a graphics card, but setting one up by hand takes Docker, WSL, drivers, a
model that fits, and a page of flags. Cloud models are a second setup in each app, with another address and key, and
it is hard to see which app spends what.

modelhearth sets all of that up with one command, and runs it:

- **Fast on your graphics card,** thanks to [Basalt](https://github.com/jesdga95/basalt), the open-source engine that runs the
  default model. On an RTX 5070 Ti with 16 GB, Qwen4 35B-A3B writes over 200 tokens a second: about three times as fast as our vLLM
  setup for the same model ([benchmarks](https://github.com/seanmccu/modelhearth/blob/main/docs/models.md#benchmarks)).
- **Mixture-of-experts models that exceed your graphics card's VRAM.** The experts that don't fit stay in RAM. Basalt does
  that by itself. vLLM does it with [vllm-expert-cache](https://github.com/nick-pape/vllm-expert-cache), an open-source
  extension by [Nick Pape](https://github.com/nick-pape), who also helped with the tuning.
- **Little to set up.** `modelhearth setup` checks your graphics card, installs what is missing, and downloads an engine and a
  model with settings that were tested together.
- **Local and cloud models at one address,** through [LiteLLM](https://github.com/BerriAI/litellm), the open-source gateway
  in front of them. Any app that can use an OpenAI-compatible API works. Optional cloud models come from
  [OpenRouter](https://openrouter.ai), and switching to another local model changes nothing in your apps.
- **A key for each app.** Each app, device or person gets its own, with the models it may use and a monthly budget for cloud
  models. You see who spends what.
- **Your prompts stay yours.** The local model runs on your computer. Cloud models go only to providers that don't keep your
  prompts or train on them.
- **On your other devices too,** if you want that: one command shares it on your own [Tailscale](https://tailscale.com)
  network.
- **The same every time.** Every image, package and model is pinned to an exact version, so you can rebuild the whole setup
  on another computer.

| Your computer | Local models | Cloud models |
|---|---|---|
| Windows 11 or Ubuntu, with an NVIDIA RTX 50 series graphics card | yes | yes |
| Windows 11 or Ubuntu, with an older NVIDIA graphics card | [planned](https://github.com/seanmccu/modelhearth/issues/34) | yes |
| Windows 11 or Ubuntu, with an AMD graphics card | [planned](https://github.com/seanmccu/modelhearth/issues/35) | yes |
| Mac | [planned](https://github.com/seanmccu/modelhearth/issues/15) | yes |

**What it's not:** a chat app. It serves the apps you already use. If you don't have one, `modelhearth setup` can install
[Open WebUI](https://github.com/seanmccu/modelhearth/blob/main/docs/apps.md#open-webui), a chat page in your browser.

[Getting started](#getting-started) · [How it works](#how-it-works) · [Commands](#commands) · [Settings](#settings) ·
[Security](#security) · [All the docs](#docs) · [What changed](https://github.com/seanmccu/modelhearth/blob/main/CHANGELOG.md)

## Getting started

**You need:**

| | Local and cloud models | Cloud models only |
|---|---|---|
| Computer | x86-64, with Windows 11 or Ubuntu 24.04 or 26.04 | the same, or a Mac |
| Graphics card | NVIDIA RTX 50 series, driver 580 or newer | none |
| RAM | 48 GB or more | no special need |
| Free disk space | about 60 GB, on an SSD | about 5 GB |

- **The graphics card:** the defaults are made for an RTX 5070 Ti with 16 GB, the one graphics card this was tested on. It
  should work on any RTX 50 series graphics card, since the engine fits the model to the memory it finds: a smaller one
  keeps more of the model in RAM, which is slower.
  [Tell us how yours does](https://github.com/seanmccu/modelhearth/blob/main/CONTRIBUTING.md#what-is-welcome).
- **On Windows** it runs in WSL 2. When you don't have that yet, run `wsl --install -d Ubuntu`, restart, and create your
  Linux user when it asks.
- **On a Mac,** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) first.
- **For cloud models,** an OpenRouter account with some credit, and an API key from it.

**Then:**

1. **Install [uv](https://docs.astral.sh/uv/) and git.** On Windows, in PowerShell:

   ```powershell
   winget install --id=astral-sh.uv -e
   winget install --id=Git.Git -e
   ```

   On Ubuntu:

   ```sh
   sudo apt update && sudo apt install -y curl git
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On a Mac, see [uv's page](https://docs.astral.sh/uv/getting-started/installation/).

2. **Install modelhearth,** in a new terminal:

   ```powershell
   uv tool install git+https://github.com/seanmccu/modelhearth
   uv tool update-shell
   ```

3. **Set it up,** in another new terminal:

   ```powershell
   modelhearth setup
   ```

   It asks whether you want the local model or cloud models only, and asks before each download (about 36 GB for the local
   model). On Windows and Linux it asks for your Linux password to install Docker. When it stops, it says what to do: do
   that, then run it again. At the end it offers to start everything, and to install
   [Open WebUI](https://github.com/open-webui/open-webui), a chat page in your browser. Say yes to both.

4. **Chat.** Open `http://localhost:3000` in your browser and create your account right away: the first account is the
   administrator. Then pick the model at the top and say hello.

If you said no to Open WebUI, `modelhearth setup --open-webui` installs it later.

**Connect your own apps.** Each one gets a key:

```powershell
modelhearth key add myapp
```

It prints the key, the address and the model's name, which is all that an app with an OpenAI-compatible API needs. Recipes
for some apps, and for a script: [docs/apps.md](https://github.com/seanmccu/modelhearth/blob/main/docs/apps.md). To check that everything answers, run `modelhearth test`.

After you restart the computer, run `modelhearth start`. No window has to stay open. To update:
[docs/setup.md](https://github.com/seanmccu/modelhearth/blob/main/docs/setup.md#updating). Something doesn't work: [docs/troubleshooting.md](https://github.com/seanmccu/modelhearth/blob/main/docs/troubleshooting.md).

## How it works

```
apps on this computer ──────────────┐
                                    ▼
your other devices ── Tailscale ──► the gateway ──► the local model, on your graphics card
                                    │
                                    └────────────► OpenRouter ──► cloud models
```

- **The local model** runs on [Basalt](https://github.com/jesdga95/basalt), or on
  [vLLM](https://github.com/vllm-project/vllm) for models that Basalt doesn't have. Qwen4 35B-A3B is a mixture-of-experts
  model: the experts that don't fit on the graphics card stay in RAM.
- **The gateway** is [LiteLLM](https://github.com/BerriAI/litellm). It checks each key, counts what it spends, and passes the
  request on.
- **Everything runs in Docker,** on Windows inside WSL 2. Why it's built this way: [docs/design.md](https://github.com/seanmccu/modelhearth/blob/main/docs/design.md#decisions).

## Commands

```powershell
modelhearth start                    # start everything and wait until it answers
modelhearth stop                     # stop it; your data stays
modelhearth status                   # what runs, and what is shared
modelhearth key add NAME             # a key for another app, device or person
modelhearth key list                 # every key, its models, and what it spent this month
modelhearth model list               # the local models, and which one is in use
modelhearth logs model --activity    # what the local model is doing, and how fast
modelhearth share start              # let your other devices use it, through Tailscale
```

Every command and switch: [docs/cli.md](https://github.com/seanmccu/modelhearth/blob/main/docs/cli.md).

## Settings

It works without any. Yours go in `config.toml` in `~/.modelhearth`, read on top of the defaults, so it needs only what you
change. `key add` and `model use` write to it for you. A `models.toml` beside it holds your own list of models.

```toml
[keys.notes]
budget = 5
models = ["local/default", "cloud/deepseek-v4.1-flash"]
```

More: [docs/configuration.md](https://github.com/seanmccu/modelhearth/blob/main/docs/configuration.md), and [docs/gateway.md](https://github.com/seanmccu/modelhearth/blob/main/docs/gateway.md) for keys and cloud models.

## Security

- **Everything listens on this computer only.** Your tailnet reaches the gateway after `modelhearth share start`, and nothing
  else: not the local model's port, and not the admin page.
- **Every request to the gateway needs a key.** Keys stay in files that only you can read, never in your settings.
- **Cloud models skip providers that keep or train on prompts,** and those based in China. No setting turns that off.
- **Programs on this computer can use the local model without a key,** through its own port, unless you set one.

What can reach what: [docs/design.md](https://github.com/seanmccu/modelhearth/blob/main/docs/design.md#what-can-reach-what). To report a vulnerability:
[SECURITY.md](https://github.com/seanmccu/modelhearth/blob/main/SECURITY.md).

## Docs

| Page | What's in it |
|---|---|
| [apps.md](https://github.com/seanmccu/modelhearth/blob/main/docs/apps.md) | connect an app, a script, another device or another person |
| [models.md](https://github.com/seanmccu/modelhearth/blob/main/docs/models.md) | local models: download, switch, delete, add one, tune it, benchmarks |
| [gateway.md](https://github.com/seanmccu/modelhearth/blob/main/docs/gateway.md) | keys and budgets, cloud models and the providers they may use, the admin UI |
| [configuration.md](https://github.com/seanmccu/modelhearth/blob/main/docs/configuration.md) | your `config.toml` and `models.toml` |
| [setup.md](https://github.com/seanmccu/modelhearth/blob/main/docs/setup.md) | what `setup` does, in a script, updating, moving to another computer, removing everything |
| [cli.md](https://github.com/seanmccu/modelhearth/blob/main/docs/cli.md) | every command, exit codes, `--json` |
| [troubleshooting.md](https://github.com/seanmccu/modelhearth/blob/main/docs/troubleshooting.md) | what `setup` and `start` can stop on, and what to do |
| [design.md](https://github.com/seanmccu/modelhearth/blob/main/docs/design.md) | what can reach what, what is pinned, where everything is kept, and why |
| [CONTRIBUTING.md](https://github.com/seanmccu/modelhearth/blob/main/CONTRIBUTING.md) | report a problem, or work on modelhearth |

modelhearth is under the [MIT license](https://github.com/seanmccu/modelhearth/blob/main/LICENSE). The engines, the models and LiteLLM have their own.
