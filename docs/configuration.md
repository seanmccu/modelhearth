# Configuration

modelhearth works without any settings of yours. To change something, put it in your own `config.toml`. Keys
(`modelhearth key add`) and the choice of model (`modelhearth model use`) write to that file for you.

## Your files

Both are in modelhearth's home folder, `~/.modelhearth` (on Windows `%USERPROFILE%\.modelhearth`):

| File | What it holds |
|---|---|
| `config.toml` | what differs from the defaults, and what each key may use |
| `models.toml` | your list of models, in place of the default one |

Neither has to exist. `modelhearth config` shows which files it read and the settings that result, and reports any
mistake in them.

**The defaults** are two files in the package, with a comment for each setting that says what it does and what to run after
a change: [config.toml](../src/modelhearth/defaults/config.toml) and
[models.toml](../src/modelhearth/defaults/models.toml).

## config.toml

It is read on top of the defaults, one setting at a time, so it only needs what you change:

```toml
[wsl]
memory = "48GB"

[keys.notes]
budget = 5
models = ["local/default", "cloud/deepseek-v4.1-flash"]
```

- A name that modelhearth doesn't know is an error, so a typing mistake can't go unnoticed.
- `""` leaves an optional setting empty.
- **Pins can't be changed there:** the images, versions and checksums (`image`, `version`, `commit`, `sha256` and so on).
  They change with a new version of modelhearth.
- Secrets never go in it. modelhearth keeps those in other files: [design.md](design.md#where-everything-is).

The settings people change most:

| Setting | What it does |
|---|---|
| `[wsl] memory`, `swap` | on Windows, how much RAM and swap WSL may use. Without it, WSL takes half of your RAM |
| `[model] use` | the local model that runs. `modelhearth model use` sets it |
| `[model] start_max_used_mib`, `start_wait_minutes` | vLLM: `start` waits until other programs use at most this much of the card's memory, and for how long. Basalt starts with what is free, and `start` only says when they use more |
| `[keys.NAME]` | what a key may use, and its monthly budget: [gateway.md](gateway.md#keys) |
| `[litellm] port` | the gateway's port on this computer, 4000 |
| `[tailnet] litellm_http_port` | its port on your tailnet, 4000 |
| `[docker] mode` | which Docker to use: `auto`, `native` (this computer's) or `wsl` |

A change takes effect with `modelhearth restart model` or `modelhearth restart litellm`. The comment above the setting in
the defaults says which.

## models.toml

The list of models: the local ones with what each needs from your card, and the cloud ones you want. Yours **replaces** the
default list. To keep the default local model, copy its entry from
[the default list](../src/modelhearth/defaults/models.toml), which also describes every field.

```toml
[[model]]
name = "cloud/deepseek-v4.1-flash"      # cloud/ or local/, then a name of your choice
title = "DeepSeek V4.1 Flash"
openrouter = "deepseek/deepseek-v4.1-flash"
open_weights = true
context = 1000000
output = 32000
```

- Cloud models: [gateway.md](gateway.md#cloud-models).
- Local models: [models.md](models.md#another-model-or-another-card).

After a change, run `modelhearth restart litellm`. For the local model, also `modelhearth restart model`.

## Keeping the files elsewhere

Your two files are worth keeping, for example in a private git repository. Both are read from the same folder, and
modelhearth looks for `config.toml` in this order:

1. the file that `--config` names
2. the file that the environment variable `MODELHEARTH_CONFIG` names
3. `config.toml` in the home folder, if there is one

A file named in one of the first two ways must exist. To set the variable on Windows, then open a new terminal:

```powershell
setx MODELHEARTH_CONFIG "C:\path\to\config.toml"
```

`MODELHEARTH_HOME` moves the whole home folder, with the secrets in it.
