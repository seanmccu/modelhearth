# Commands

`modelhearth --help` lists the commands, and `modelhearth <command> --help` describes one with its switches. The commands
are the only public interface: the Python package behind them may change in any release.

## The stack

```powershell
modelhearth setup                  # check this computer, install what's missing, download the local model after asking
modelhearth start                  # start both parts and wait until they answer
modelhearth stop                   # stop both; their data stays
modelhearth restart model          # recreate one part, after changing its settings
modelhearth status                 # one line per part, and every tailnet share on this computer
modelhearth test                   # a chat and a tool call, the keys and their limits, and each cloud model a key may use
modelhearth logs model             # the last 200 lines of a part's log
modelhearth config                 # the settings modelhearth ends up with, checked
```

There are two parts: `model` (the local model) and `litellm` (the gateway, with its Postgres). `start`, `stop` and `test`
take one or both, and do both when you name none. `restart` and `logs` need one.

- **`setup`** has `--models local` or `--models cloud`, and `--yes` or `--skip-model` for scripts: [setup.md](setup.md).
  `setup --open-webui` also installs [Open WebUI](apps.md#open-webui), a chat page in your browser. It is an app of its
  own, so no other command starts, stops or shows it.
- **`start`** starts the gateway first, so the cloud models are up while the local model loads. It prints each step the
  local model takes, and a line every 15 seconds. Ctrl+C stops watching, not the model. A part that already runs is left
  alone.
- **`test`** costs a little: it sends a short chat to each cloud model that a key may use.
- **`logs`** has `--follow` to keep printing, and `--tail N` for the number of lines. `logs model --activity` prints a
  line for each request with its speed: [models.md](models.md#what-its-doing).

## Keys

```powershell
modelhearth key add NAME           # make a key, save its table in your config.toml, print it with what an app needs
modelhearth key list               # every key: its models, its budget, what it spent this month (never the key itself)
modelhearth key show NAME          # print a key; with several names, one name=key line each
modelhearth key rotate NAME        # revoke a key, then make and print a new one
modelhearth key remove NAME        # revoke a key and take its table out of your config.toml
modelhearth openrouter-key         # store your OpenRouter API key, typed without showing it, or piped in
```

`key add` takes `--models` (names from the model list) and `--budget` (USD a month): [gateway.md](gateway.md#keys).

## Local models

```powershell
modelhearth model list             # the local models, which are on this computer, and which one is in use (*)
modelhearth model download MODEL   # put one on this computer with its engine, after asking
modelhearth model use MODEL        # switch to one that is on this computer
modelhearth model remove MODEL     # delete one's files, after asking
modelhearth model bench            # how fast the running one writes and reads
```

`download` and `remove` take `--yes`, for a script. More: [models.md](models.md).

## Sharing

```powershell
modelhearth share start            # let your other devices reach the gateway, through Tailscale; stays on after a restart
modelhearth share stop             # stop sharing it
modelhearth share list             # every share on this computer, other programs' too
```

Without Tailscale these say how to get it. Everything else works without it. More: [gateway.md](gateway.md#sharing).

## For scripts

Every command takes these, before or after its name:

- `--quiet` prints only the `!!` (warning) and `FAIL` lines.
- `--config FILE` uses this `config.toml`: [configuration.md](configuration.md).

`status` and `config` take `--json`. Read those in a script, not the text, which may change.

| Exit code | Meaning |
|---|---|
| 0 | it worked |
| 1 | something failed: a part, a setting that is wrong, or a question with nobody to answer it |
| 2 | a command or a switch that modelhearth doesn't have |
| 130 | stopped with Ctrl+C |

`status` exits 0 also when a part is stopped, since it did its own job. To check in a script whether everything works, run
`test`, or read `state` in `status --json`.

Nothing is ever asked without a terminal. Where a command would ask, it stops and names the switch that answers.
