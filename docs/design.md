# Design

How the parts fit together, what can reach what, where everything is kept, and [why it is built this way](#decisions).

```
apps on this computer ──────────────┐
                                    ▼
your other devices ── Tailscale ──► LiteLLM :4000 ──► the local model :8000
                                    │   │
                                    │   └──────────► OpenRouter ──► cloud models
                                    ▼
                                 Postgres (keys, spend)
```

The parts are containers of one Docker Compose project, `modelhearth`. On Windows, Docker runs in WSL 2. The same version of
modelhearth makes the same stack on every computer.

## What can reach what

- **Every port listens on this computer only** (`127.0.0.1`): 4000 for the gateway, 8000 for the local model, 5433 for
  Postgres.
- **The tailnet reaches the gateway's `/v1`,** and only after `modelhearth share start`. Each request needs a key. The admin
  UI and the local model's port are never shared, so nobody can go around the keys and budgets.
- **Programs on this computer can use port 8000 without a key.** To ask for one, put a random string in `model/api_key` in
  the home folder, then run `modelhearth restart model` and `modelhearth restart litellm`.
- **Cloud models go to providers that don't keep or train on prompts,** and not to China-based ones:
  [gateway.md](gateway.md#which-providers-may-serve-them).

## What is pinned

| What | How |
|---|---|
| the images of LiteLLM, Postgres, vLLM, and what Basalt's is built from | by digest, so a tag that is moved changes nothing |
| Basalt and its Python packages | by version and sha256 |
| the default models | by their commit on Hugging Face, and Basalt's file also by sha256 |
| the vLLM extension | by git commit |
| Docker Engine and the NVIDIA Container Toolkit | not pinned: `setup` installs the current version from their makers |

Versions are at least 14 days old when they are chosen, because a bad release is usually found in its first days: two
releases of LiteLLM contained malware in 2026. The exceptions are Basalt 0.7.3, which was 4 days old, and NVIDIA's Qwen4
for vLLM, which was 2 days old. A new version of modelhearth brings new pins, each one tested together with the rest.

## Where everything is

**In modelhearth's home folder,** `~/.modelhearth` (on Windows `%USERPROFILE%\.modelhearth`), which only you can read:

| | |
|---|---|
| `config.toml`, `models.toml` | your settings |
| `litellm/` | LiteLLM's master key, the database's password, your OpenRouter key, and the keys you made |
| `benchmarks/` | reports of `modelhearth model bench` |
| `open-webui-declined` | there when you said no to Open WebUI, so `setup` doesn't offer it again |

**In Docker volumes,** each with `modelhearth_` before its name: `models` (the models), `litellm-db` (keys and what was
spent), `basalt`, `vllm-cache` and `vllm-ext` (what the engines keep).

Don't change `LITELLM_SALT_KEY` in `litellm/litellm.env`: the database is encrypted with it.

**Back up** `config.toml` and `models.toml`. modelhearth can make or download everything else again, with new keys.

## Not captured here (by design)

- **Your settings.** The repository holds only the defaults.
- **Who can reach the share.** Your tailnet's access rules are in the Tailscale admin console.
- **The apps that use the models,** with their settings, accounts and chats. That includes Open WebUI, also when `setup`
  installed it. Its files are in `open-webui` in your own home folder where Docker runs, and not in modelhearth's, so
  that `docker compose` works there and removing modelhearth doesn't delete them. Its port, 3000, listens on this computer
  only, and modelhearth never shares it.
- **The local model's API key,** which is off by default (above).

## Decisions

Why modelhearth works the way it does. A change to one of these updates it here, in the same pull request.

### What belongs in modelhearth

**The local model, the gateway with its keys, and the share on your tailnet.** Anything else is an app that connects with a
key of its own (decided 2026-12-15).

- **LiteLLM is a core part.** It provides the keys, the budgets, the cloud models and the rules for their providers. A
  computer without a local model has no models without it. And because every app talks to LiteLLM, the local model can
  change without changing the apps.
- **Tailscale is optional.** Only `modelhearth share` needs it.
- **Open WebUI isn't a part, though it was at first.** Accounts, backups and a large image were a lot to keep up for an app
  that people may already have. Without it, the first success after `setup` was a `curl` command, so since 2026-12-16 `setup`
  offers to install it as an app of its own, and is then done with it. Other apps get a recipe in [apps.md](apps.md): an
  installer for each would have to be tested again whenever that app changes.

### Two engines, and Basalt as the default

Decided 2026-12-15, after both ran the same model on an RTX 5070 Ti with 16 GB.

- **Basalt is about three times as fast there,** and reads long prompts about twice as fast
  ([benchmarks](models.md#benchmarks)). In tests of tool calls, math, long documents and coding, the two were level. Those
  tests were small: they would have shown a large difference, not a small one.
- **vLLM stays,** because Basalt runs only the models on its list, and only on RTX 50 series cards.
- **One model runs at a time.** One of this size takes the whole card.
- **An app can ask for `local/default`,** whichever model that is, so a switch doesn't change its key or its settings.
- **Downloading and switching are two commands.** A download is long and changes nothing that runs. A switch is short and
  interrupts the apps, so it never downloads.

### Everything runs in Docker

The engines are built for Linux, and their parts have to match each other exactly. An image pinned by digest is the same on
every computer. On Windows, Docker Engine runs in WSL 2, so Docker Desktop isn't needed there. Docker can't give a container
the graphics of a Mac, so a local model on a Mac needs an engine that runs outside Docker
([#15](https://github.com/seanmccu/modelhearth/issues/15)).

Basalt publishes no image, so modelhearth builds one, from its release, checked against a pinned sha256, and base images
pinned by digest.

### Your settings win, and a typing mistake is an error

- **Keys and budgets in `config.toml` win over LiteLLM's admin UI.** Every `start` applies them, so the files are enough to
  rebuild the setup on another computer.
- **A name that modelhearth doesn't know is an error,** not a warning. A misspelled budget would otherwise go unnoticed.
- **No environment variable changes a single setting.** It would win over the file that the commands write to, and is easy to
  forget.
- **Pins can't be changed in your settings,** since versions are tested together.

### The home folder is `~/.modelhearth`

Not `%LOCALAPPDATA%`, the usual place on Windows: some apps that run coding agents give them a copy of that folder of their
own, and what modelhearth stored there from such an app was invisible in a normal terminal.

### Cloud models through OpenRouter only

One account reaches every provider, and OpenRouter lets a request say which providers may serve it. modelhearth uses that to
leave out those that keep prompts or train on them, and those based in China
([gateway.md](gateway.md#which-providers-may-serve-them)). No setting turns this off, so an app can't end up with such a
provider by mistake. Another way to reach cloud models would have to give the same guarantees.

### The commands are the only public interface

The Python package exports nothing, so it can change in any release. The commands and their switches, the settings,
`--json` output and the exit codes are what a release keeps stable or announces in the
[changelog](../CHANGELOG.md).
