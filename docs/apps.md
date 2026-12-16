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

With PowerShell or `curl`: [README](../README.md#first-chat).

## Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) (0.14.0) is a chat app in the browser, with accounts, files and web
search. It runs in a container next to modelhearth's.

1. Make a key that lists the models:

   ```powershell
   modelhearth key add openwebui --models "local/*"
   ```

2. Where Docker runs (on Windows, in a WSL terminal), make a folder with this `compose.yaml`:

   ```yaml
   services:
     open-webui:
       image: ghcr.io/open-webui/open-webui:v0.14.0@sha256:91698f9fdb11b70a07db780f95a1d4dd06ffdfa36a0830424bb0ff4312e12c10
       restart: unless-stopped
       ports: ["127.0.0.1:3000:8080"]
       environment:
         OPENAI_API_BASE_URL: http://litellm:4000/v1
         OPENAI_API_KEY: ${OPENAI_API_KEY}
         WEBUI_SECRET_KEY: ${WEBUI_SECRET_KEY}
         ENABLE_OLLAMA_API: "False"
       volumes: ["data:/app/backend/data"]
       networks: [modelhearth_default]
   volumes:
     data:
   networks:
     modelhearth_default:
       external: true
   ```

3. Beside it, make a file `.env` with the key and a long random text of your own, and keep it to yourself:

   ```
   OPENAI_API_KEY=sk-...
   WEBUI_SECRET_KEY=...
   ```

4. Run `docker compose up -d`, wait a minute, and open `http://localhost:3000`.
5. **Create your account at once.** The first account is the administrator, whoever makes it.

Open WebUI reads the address and the key on its first start only. Change them later in its Admin Panel, under Settings >
Connections.

**To use it from your other devices,** share it with Tailscale, after you made your account. Its own login protects it:

```powershell
tailscale serve --bg --https=8443 http://127.0.0.1:3000
```

Its chats are in the volume `data`, which modelhearth doesn't know about: back it up yourself.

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
