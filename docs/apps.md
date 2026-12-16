# Connect an app

Any app that can use an OpenAI-compatible API works. It needs three things, which `modelhearth key add NAME` prints:

| | |
|---|---|
| Address (base URL) | `http://localhost:4000/v1` |
| API key | a key of its own |
| Model | `local/default`, or a cloud model's name |

## Address

| The app runs | Address |
|---|---|
| on this computer | `http://localhost:4000/v1` |
| in a container, on the same Docker | `http://litellm:4000/v1`, after joining the container to the network `modelhearth_default` |
| on another device in your tailnet | what `modelhearth share start` prints |

## OpenCode

Make a key with the models it should use, and store it for OpenCode:

```powershell
modelhearth key add opencode
setx LITELLM_API_KEY (modelhearth key show opencode)
```

Put a provider in `%USERPROFILE%\.config\opencode\opencode.json`, with an entry under `models` for each model the key may
use, then start OpenCode in a new terminal:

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
