# Connect an app

Any app that can use an OpenAI-compatible API works. It needs three things, which `modelhearth key add NAME` prints:

| The app asks for | Give it |
|---|---|
| Base URL, or API endpoint | `http://localhost:4000/v1` |
| API key | a key of its own |
| Model | `local/default`, or a cloud model like `cloud/deepseek-v4.1-flash` |

Make a key for each app, with `--models` and `--budget` when it should use more than the local model:
[gateway.md](gateway.md#keys). The recipes below were tested with the version they name, in December 2026.

## Address

| The app runs | Base URL |
|---|---|
| on this computer | `http://localhost:4000/v1` |
| in a container, on the same Docker | `http://litellm:4000/v1`, with the container in the network `modelhearth_default` |
| on another device in your tailnet | the one `modelhearth share start` prints |

## Model

- **An app with one model in its settings:** `local/default`. It goes on working when you switch to another local model.
- **An app that shows a list to pick from:** give its key `local/*`. The list then has the local model in use under its own
  name, and any cloud models the key may use. After a switch, pick the new one.

The local model reads and writes up to 131072 tokens in one conversation, and writes up to 32768 in one answer. Apps that
ask for a context size or limit take these. For other models, the numbers are in the model list.

## A script

With Python and the `openai` package (3.62.2), and the key in the environment variable `MODELHEARTH_KEY`:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:4000/v1", api_key=os.environ["MODELHEARTH_KEY"])
answer = client.chat.completions.create(
    model="local/default",
    messages=[{"role": "user", "content": "Say hello in five words."}],
)
print(answer.choices[0].message.content)
```

In PowerShell, for an app with a key named `myapp`:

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

## Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) (0.14.0) is a chat app in the browser, with accounts, files and web
search. `modelhearth setup` offers to install it at the end. Later, or after a no:

```powershell
modelhearth setup --open-webui
```

It downloads about 1.5 GB, which takes about 6 GB on the disk. Then open `http://localhost:3000` and **create your account
at once:** the first account is the administrator, whoever makes it.

It is an app of its own, next to modelhearth. It has a key like any other app, `openwebui`, for the local model, or for
every cloud model on a stack without one. `modelhearth start`, `stop` and `status` don't know about it, and updating it
and backing it up are up to you. When Docker runs in WSL, `modelhearth stop` lets WSL shut down, and Open WebUI with it.
It comes back with `modelhearth start`.

Its files are in the folder `open-webui` in your home folder, where Docker runs (on Windows, in WSL). Open a terminal
there (on Windows, a WSL terminal) and run `cd ~/open-webui` for these:

| | |
|---|---|
| Stop or start it | `docker compose stop`, `docker compose up -d` |
| Update it | put the new version and its digest after `image:` in `compose.yaml`, then `docker compose up -d` |
| Remove it, **with its accounts and chats** | `docker compose down --volumes`, then delete the folder and run `modelhearth key remove openwebui` |

Its accounts and chats are in the volume `open-webui_data`.

Open WebUI reads the address and the key on its first start only. Change them later in its Admin Panel, under Settings >
Connections.

**To use it from your other devices,** share it with Tailscale, after you made your account. Its own login protects it:

```powershell
tailscale serve --bg --https=8443 http://127.0.0.1:3000
```

### One you have already

`setup` leaves an Open WebUI that is on this computer alone. To use it with modelhearth, make a key with
`modelhearth key add openwebui --models "local/*"`, and add a connection in its Admin Panel, under Settings > Connections.
When it runs in a container, it has to be in modelhearth's network to reach the [address](#address) for containers:
`docker network connect modelhearth_default` with the container's name does that, until the container is made again.

### By hand

For another port or folder, do what `setup` does yourself:

1. Make a key that lists the models: `modelhearth key add openwebui --models "local/*"` (without `--models` on a
   stack without a local model).
2. Where Docker runs (on Windows, in a WSL terminal), make a folder for it, and save
   [compose.open-webui.yaml](../src/modelhearth/payload/compose.open-webui.yaml) there as `compose.yaml`. The port is the
   `3000` in it.
3. In that folder, make a file `.env` with the key and a random text. Keep it to yourself:

   ```sh
   (umask 077; printf 'OPENAI_API_KEY=%s\nWEBUI_SECRET_KEY=%s\n' "sk-your-key" "$(openssl rand -hex 32)" > .env)
   ```

4. Run `docker compose up -d`, wait a minute, and open the page.

## OpenCode

[OpenCode](https://opencode.ai) (2.4.5) is a coding agent in the terminal.

```powershell
modelhearth key add opencode
setx LITELLM_API_KEY (modelhearth key show opencode)
```

Put this in `~/.config/opencode/opencode.json` (on Windows `%USERPROFILE%\.config\opencode\opencode.json`), with an entry
under `models` for each model the key may use. Then start OpenCode in a new terminal:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "litellm/local/default",
  "providers": {"litellm": {
    "name": "LiteLLM (local gateway)",
    "env": ["LITELLM_API_KEY"],
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {"baseURL": "http://localhost:4000/v1", "apiKey": "{env:LITELLM_API_KEY}"},
    "models": {"local/default": {"name": "Local model", "limit": {"context": 131072, "output": 32768}}}
  }}
}
```

On Linux or a Mac, set the variable in your shell's profile instead of with `setx`.

## ZeroClaw

[ZeroClaw](https://github.com/zeroclaw-labs/zeroclaw) (0.9.0) is a personal assistant that runs on your computer. Make a
key with `modelhearth key add zeroclaw`, then add the gateway as a provider. The last command asks for the key without
showing it:

```powershell
zeroclaw config set providers.models.litellm.default.uri http://localhost:4000/v1
zeroclaw config set providers.models.litellm.default.model local/default
zeroclaw config set providers.models.litellm.default.api_key
```

Let an agent use it. For one you have, only the last command, with its name in place of `local`:

```powershell
zeroclaw agents create local
zeroclaw config init risk_profiles.default
zeroclaw config set agents.local.risk_profile default
zeroclaw config set agents.local.model_provider litellm.default
```

Then talk to it with `zeroclaw agent -a local`. Its risk profile says what the agent may do on your computer without
asking, so read it first: `zeroclaw config list --filter risk_profiles.default`.

## Another device

1. On this computer, run `modelhearth share start`. It needs [Tailscale](https://tailscale.com/download) here and on the
   other device.
2. Make a key for it: `modelhearth key add laptop`.
3. In the app on the other device, use the address that `share start` printed, with the key.

## Another person

Give them a key of their own, with a budget you are fine with, and send it in a way that only they can read:

```powershell
modelhearth key add friend --models local/default --budget 1
```

They need to be in your tailnet, or have this computer shared with them in the Tailscale admin console. Your tailnet's
access rules should let them reach port 4000 and nothing else. `modelhearth key list` shows what they spent, and
`modelhearth key remove friend` ends it.
