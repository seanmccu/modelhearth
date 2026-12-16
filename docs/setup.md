# Setup

How to install it is in the [README](../README.md#install). This page says what `modelhearth setup` does, and covers the
less common cases.

`setup` checks each thing first and only changes what is missing, so you can run it again at any time.

## What it does

1. **Reads your graphics card** and its driver. If the card can't run the local model, it says why and offers cloud
   models only, before it installs anything.
2. **Asks which models you want,** on a first setup: local, or cloud only. For cloud only it writes a `config.toml` and a
   `models.toml` with two models to start with, and asks for your OpenRouter API key.
3. **On Windows,** sets WSL's memory limit in `.wslconfig` when your settings have one (`[wsl] memory`) and that file has
   none yet.
4. **Installs Docker Engine** in WSL or on Linux, and the NVIDIA Container Toolkit for a local model, with git, `curl` and
   `gpg` when they are missing. `sudo` asks for your Linux password. On Linux, `setup` then stops once, because being in
   Docker's group needs a new login: log out and back in, and run it again. On a Mac it uses the Docker Desktop you
   installed.
5. **Downloads the gateway's images,** LiteLLM and Postgres.
6. **Asks, then downloads the engine and the model.** It shows how large each is and how much space is free: about 2 GB and
   34 GB for the default model, which take about 40 GB on the disk. A download that was cut off goes on where it stopped.
7. **Offers to start everything.**
8. **Offers [Open WebUI](apps.md#open-webui),** a chat page in your browser, when the gateway runs and this computer has
   none. It is an app of its own. After a no, `setup` doesn't ask again: `modelhearth setup --open-webui` installs it
   whenever you want.

WSL has to restart for a new memory limit and for systemd. That ends everything that runs in WSL, so `setup` asks first
when something does.

After a no to a download, `setup` finishes the rest. `modelhearth model download` gets the model later.

## Linux distributions

These are supported:

| | What was tested |
|---|---|
| Ubuntu 26.04 | everything from nothing, with the local model |
| Ubuntu 24.04 | what `setup` installs, and the whole stack as the distribution in WSL on Windows |
| Debian 13 | everything from nothing, with cloud models only |

All of it ran in WSL 2 or a container, and not yet on a computer that runs only Linux.

Other versions and distributions may work, but aren't tested or supported. `setup` installs packages with `apt-get`, and
where that is missing it stops and says what to install by hand.

## In a script

| | |
|---|---|
| `--models local` or `--models cloud` | answers the first question |
| `--yes` | agrees to the downloads and to a restart of WSL |
| `--skip-model` | leaves the local model and its engine out |
| `--open-webui` | also installs Open WebUI, without asking. It starts the gateway when that doesn't run |

Without a terminal and without `--yes` or `--skip-model`, `setup` does everything else, says what is missing and exits 1.
It never starts the local model by itself, and the gateway only for `--open-webui`. For cloud models, pipe the OpenRouter
key in from wherever you keep your secrets:

```sh
modelhearth setup --models cloud --yes
your-secret-tool read openrouter | modelhearth openrouter-key
modelhearth start
```

## From a local model to cloud only

```powershell
modelhearth stop model
modelhearth setup --models cloud
modelhearth restart litellm
```

It adds a list of cloud models to your settings and takes the local model out of use. Nothing else in your files changes.
When something would have to, like a key that names the local model, it writes nothing and says what to change.

The model's files stay on the disk. To delete them too, where Docker runs (on Windows, in a WSL terminal):

```sh
docker rm -f modelhearth-model-1
docker volume rm modelhearth_models
```

## Updating

```powershell
modelhearth stop
uv tool upgrade modelhearth
modelhearth setup
modelhearth start
```

`setup` downloads what the new version needs, and `start` uses it. Your settings, keys and models stay. `stop` is needed
because `start` leaves a local model that already runs alone, also an older one.

## Moving to another computer

Copy `config.toml` and `models.toml` from the home folder, if you have them, and nothing else from it. Install modelhearth
there, put the two files in `~/.modelhearth`, and run `modelhearth setup` and `modelhearth start`.

Keys don't move: the new computer makes new ones with the same names, models and budgets. `modelhearth key show NAME`
prints them, to put in your apps. What was spent isn't moved either. Store your OpenRouter key again with
`modelhearth openrouter-key`.

## Removing everything

This deletes the models, the keys and what was spent, and can't be undone. If you want to keep them, copy your
`config.toml` and `models.toml` first. If you installed Open WebUI, [remove it](apps.md#open-webui) first, or keep it for
other models: it stays in the network `modelhearth_default`, which the last command then can't delete.

```powershell
modelhearth share stop
modelhearth stop
```

Then, where Docker runs (on Windows, in a WSL terminal), delete what modelhearth made. The first two commands list it:

```sh
docker ps -a --filter label=com.docker.compose.project=modelhearth
docker volume ls --filter label=com.docker.compose.project=modelhearth
docker rm -f $(docker ps -aq --filter label=com.docker.compose.project=modelhearth)
docker volume rm $(docker volume ls -q --filter label=com.docker.compose.project=modelhearth)
docker network rm modelhearth_default
```

Last, delete the folder `~/.modelhearth` (on Windows `%USERPROFILE%\.modelhearth`) and run
`uv tool uninstall modelhearth`. Docker, the NVIDIA toolkit, WSL and the downloaded images stay, since other programs may
use them. `docker image ls` lists the images, and `docker image rm` deletes one.
