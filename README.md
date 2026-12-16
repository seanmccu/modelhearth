# modelhearth

Run a local AI model on your own graphics card, use cloud models next to it, and give every app its own key.

**It supports Windows 11, Ubuntu and Debian.** A Mac runs cloud models only, for now.

modelhearth sets up and runs three things on one computer:

- **A local model** on an NVIDIA card. The default is Qwen4 35B-A3B, a mixture-of-experts model that runs on a 16 GB card
  with the rest of it in RAM, on [Basalt](https://github.com/jesdga95/basalt). Models on
  [vLLM](https://github.com/vllm-project/vllm) work too.
- **A gateway,** [LiteLLM](https://github.com/BerriAI/litellm): one OpenAI-compatible address for the local model and for
  cloud models through [OpenRouter](https://openrouter.ai). Each app, device or person gets a key of its own, with the
  models it may use and a monthly budget.
- **A share on your tailnet,** if you want it: your other devices reach the models through
  [Tailscale](https://tailscale.com), each with its own key.

It's for you if you want to use the same models from several apps or devices, know which app spends what, and be able to
rebuild the whole setup with one command. Every image, package and model is pinned to an exact version, and cloud models
only go to providers that don't keep your prompts or train on them.

It is not a chat app. You connect the apps you already use: [docs/apps.md](docs/apps.md). If you don't have one,
`modelhearth setup` can install [Open WebUI](docs/apps.md#open-webui), a chat page in your browser, as an app of its own.

## What you need

| | A local model and cloud models | Cloud models only |
|---|---|---|
| Computer | x86-64, with Windows 11, Ubuntu or Debian | Windows 11, Ubuntu, Debian, or a Mac |
| Graphics card | NVIDIA RTX 50 series with 16 GB or more, driver 580 or newer | none |
| RAM | 48 GB or more | no special need |
| Free disk space | about 60 GB, on an SSD | about 5 GB |

- **On Windows** it runs in WSL 2. When you don't have that yet, run `wsl --install -d Ubuntu`, restart, and create your
  Linux user when it asks.
- **On Linux,** Ubuntu 24.04 and 26.04 and Debian 13 are supported. What was tested:
  [docs/setup.md](docs/setup.md#linux-distributions).
- **On a Mac,** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) first. A Mac has no NVIDIA card,
  so it runs cloud models only ([#15](https://github.com/seanmccu/modelhearth/issues/15)).
- **For cloud models** you need an [OpenRouter](https://openrouter.ai) account with some credit, and an API key from it.
- An older NVIDIA card can run a model on vLLM, with a model list entry you write for it:
  [docs/models.md](docs/models.md#another-model-or-another-card).

`modelhearth setup` installs the rest, such as Docker.

## Install

You need [uv](https://docs.astral.sh/uv/) and git. On Windows, in PowerShell:

```powershell
winget install --id=astral-sh.uv -e
winget install --id=Git.Git -e
```

On Ubuntu or Debian:

```sh
sudo apt update && sudo apt install -y curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On a Mac, [install uv](https://docs.astral.sh/uv/getting-started/installation/). Open a new terminal, then on every
system:

```powershell
uv tool install git+https://github.com/seanmccu/modelhearth
uv tool update-shell
```

Open a new terminal again, so it finds `modelhearth`, and set it up:

```powershell
modelhearth setup
```

It looks at your graphics card and asks whether you want the local model or cloud models only. It says how large each
download is and asks before it starts (about 36 GB for the default local model). On Windows and Linux it asks for your
Linux password to install Docker. When it stops, it says what to do. Then run it again: it only does what's still
missing. On Linux it stops once after it installed Docker: log out and back in, then run it again. At the end it offers
to start everything, and to install Open WebUI if you want a chat page in your browser.

## First chat

```powershell
modelhearth start                # both parts: the local model takes about a minute
modelhearth key add myapp        # makes a key, and prints it with the address and the model's name
modelhearth test                 # checks that everything answers
```

Put the key, the address and the model's name in your app, or try them here. In PowerShell:

```powershell
$body = '{"model": "local/default", "messages": [{"role": "user", "content": "Say hello in five words."}]}'
$headers = @{Authorization = "Bearer $(modelhearth key show myapp)"}
$answer = Invoke-RestMethod http://localhost:4000/v1/chat/completions -Method Post -ContentType application/json -Headers $headers -Body $body
$answer.choices[0].message.content
```

On Linux or a Mac:

```sh
curl http://localhost:4000/v1/chat/completions -H "Authorization: Bearer $(modelhearth key show myapp)" \
  -H "Content-Type: application/json" \
  -d '{"model": "local/default", "messages": [{"role": "user", "content": "Say hello in five words."}]}'
```

With cloud models only, use a name like `cloud/deepseek-v4.1-flash` as the model.

## Every day

```powershell
modelhearth start                # start both parts and wait until they answer
modelhearth stop                 # stop them; your data stays
modelhearth status               # one line per part, and what is shared
modelhearth key list             # every key, its models, and what it spent this month
modelhearth logs model --activity    # what the local model is doing, and how fast
modelhearth share start          # let your other devices use it, through Tailscale
```

After you restart the computer, run `modelhearth start`. No window has to stay open.

To update modelhearth: [docs/setup.md](docs/setup.md#updating).

## More

| Page | What's in it |
|---|---|
| [docs/apps.md](docs/apps.md) | connect an app, a script, another device or another person |
| [docs/models.md](docs/models.md) | local models: download, switch, delete, add one, tune it, benchmarks |
| [docs/gateway.md](docs/gateway.md) | keys and budgets, cloud models and the providers they may use, the admin UI |
| [docs/configuration.md](docs/configuration.md) | your `config.toml` and `models.toml` |
| [docs/setup.md](docs/setup.md) | what `setup` does, in a script, moving to another computer, removing everything |
| [docs/cli.md](docs/cli.md) | every command, exit codes, `--json` |
| [docs/troubleshooting.md](docs/troubleshooting.md) | what `setup` and `start` can stop on, and what to do |
| [docs/design.md](docs/design.md) | what can reach what, what is pinned, where everything is kept |
| [docs/development.md](docs/development.md) | work on modelhearth: layout, tests, CI, updates, releases |
