# Troubleshooting

Every command marks what is wrong with `FAIL`, and what may become a problem with `!!`. Fix the first one, then run the
same command again: it goes on from there.

These show what is going on:

```powershell
modelhearth status
modelhearth test
modelhearth logs model
modelhearth logs litellm
modelhearth config
```

## Setup

**`modelhearth` isn't recognized.** Open a new terminal after `uv tool update-shell`.

**"no NVIDIA card found".** The computer has no NVIDIA card, or its driver is missing. Check with `nvidia-smi`. On Windows,
install the driver from NVIDIA in Windows itself, not in WSL. On Ubuntu, run `sudo ubuntu-drivers install` and restart. On
Debian, the packaged driver can be older than 580, which the default model needs: get it from
[NVIDIA](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/). Without a card, run
`modelhearth setup --models cloud`.

**"needs a Blackwell card".** The default model's engine only runs on the RTX 50 series. For another NVIDIA card, add a
model that runs on vLLM: [models.md](models.md#another-model-or-another-card). Or use cloud models.

**"update the NVIDIA driver".** Install a newer driver, restart, and run `setup` again.

**WSL or Ubuntu isn't installed.** Run `wsl --install -d Ubuntu`, restart Windows if it asks, create your Linux user, then
run `setup` again.

**"WSL has to restart".** Save what you have open in WSL, run the `wsl` command it names, then `setup` again.

**"was just added to the docker group" (Linux).** Log out and back in, then run `setup` again.

**"stopped while installing ..." (Linux, or in WSL).** The messages above it, from `apt-get` or the download, say why. Often
it's the network, or a package source that doesn't answer. Run `setup` again once that works.

**Not enough disk space.** The local model needs about 40 GB where Docker keeps its data. On Windows that is the drive with
WSL's disk, usually `C:`. Space that you free inside WSL doesn't come back to Windows by itself.

**"Hugging Face doesn't offer" the model at this version.** Its maker deleted or replaced it there. If you have it already,
it goes on working. Otherwise use another model, or update modelhearth.

**A download was cut off.** Run the command again. It goes on where it stopped.

**"this computer has an Open WebUI already".** `setup` only installs a first one. To use the one you have with
modelhearth: [apps.md](apps.md#one-you-have-already).

**"another program answers on http://localhost:3000".** Open WebUI needs that port. Stop the other program, then run
`modelhearth setup --open-webui` again. To use another port, install it [by hand](apps.md#by-hand).

**Open WebUI "doesn't answer".** `setup` prints the command that shows its log. A slow computer may only need more time:
open `http://localhost:3000` after a few minutes.

## Start

**"other programs use ... of the card's memory".** The local model starts with less of it on the card, and writes
slower. With 4.5 GB in use instead of 1.7 GB, the default model went from 236 to 149 tokens a second on a 16 GB card. Close
some programs, such as a game or a browser, and run `modelhearth restart model`.

**"no VRAM is left", then "the container stopped".** Other programs use nearly all of the card's memory. Close them, then run
`modelhearth start`. If nothing else uses it, lower the model's `context`: [models.md](models.md#tuning).

**"waiting" for VRAM, then "giving up".** A model on vLLM needs a fixed share of the card. Close other programs that use
it, or raise `[model] start_max_used_mib` in your `config.toml`.

**"holds port 8000".** Another container has the local model's port. `start` names it, and the commands that stop it. If
"something else answers", close that program, or set another `[model] port`.

**Port 4000 is taken.** Set another `[litellm] port`, run `modelhearth restart litellm`, and use the new port in your apps.

**The local model stops while it loads.** `start` prints its last log lines. The most common cause is too little memory:

- On Windows, WSL gets half of your RAM unless you say otherwise, and the default model needs about 24 GB there. Set
  `[wsl] memory`, like `"48GB"` on a computer with 64 GB, and run `modelhearth setup`. When there's a
  `.wslconfig` already, `setup` tells you which line to add to it.
- The card is full. Close other programs, or lower the model's `context`: [models.md](models.md#tuning).

**The gateway doesn't become ready.** `modelhearth logs litellm` shows why. After a mistake in `models.toml`,
`modelhearth config` names it.

## Apps

**401, or an invalid key.** The app's key is wrong or was revoked. `modelhearth key show NAME` prints the right one. With no key
yet, make one: `modelhearth key add NAME`.

**The key isn't allowed to use the model.** Add the model to the key's `models` in your `config.toml`, then run
`modelhearth start litellm`.

**The local model isn't found.** Ask for `local/default`. A model's own name only works while that model runs.

**The budget is used up.** `modelhearth key list` shows what each key spent. Raise its `budget` in your `config.toml` and run
`modelhearth start litellm`, or wait for the 1st.

**An app in a container can't connect.** Inside a container, `localhost` is that container: [apps.md](apps.md#address).

**"you may not change what this computer shares" (Linux).** Run `sudo tailscale set --operator=$USER` once, then the
command again.

**Another device can't connect.** Run `modelhearth share list` on this computer. Use the address with the computer's name
in it, not the `100.x` one, and check that your tailnet's access rules let the device reach port 4000.

**Cloud models fail and the local one works.** Store an OpenRouter key with `modelhearth openrouter-key`, and check that the
account has credit. "No endpoints found" means that no provider of that model passes
[the rules](gateway.md#which-providers-may-serve-them).

## Still stuck

[Open an issue](https://github.com/seanmccu/modelhearth/issues) with the output of the command that failed and of
`modelhearth --version`. Neither prints a key, but read them before you post: they can hold names of your computer and your
folders.
