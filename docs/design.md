# Design

How the parts fit together, what can reach what, and where everything is kept.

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
