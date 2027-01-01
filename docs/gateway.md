# The gateway: keys, cloud models, sharing

Every app reaches the models through LiteLLM, at one OpenAI-compatible address: `http://localhost:4000/v1` on this
computer. How to connect an app: [apps.md](apps.md).

## Model names

| Name | Model |
|---|---|
| `local/default` | the local model in use, whichever that is. It goes on working when you switch |
| `local/qwen4-35b-a3b` | one local model, by its name. It answers only while that one runs |
| `cloud/...` | a cloud model in your `models.toml` |

## Keys

Each app, device, person or script gets a key of its own. With the gateway running:

```powershell
modelhearth key add notes
modelhearth key add coder --models local/default cloud/deepseek-v4.1-flash --budget 20
```

The first may use the local model, or on a stack without one every cloud model. `--models` names others. The budget is in
USD a month, 10 unless you say otherwise, and starts again on the 1st. It counts cloud models only: the local model is
free. At its limit, a key is refused until the next month.

`key add` prints the key with the address and the model's name, and saves what the key may use in your `config.toml`:

```toml
[keys.coder]
budget = 20
models = ["local/default", "cloud/deepseek-v4.1-flash"]
```

The key itself is never in that file. `modelhearth key show coder` prints it again.

- **To change models or budget,** edit the table and run `modelhearth start litellm`. The key stays the same.
- **`local/*`** in `models` stands for the local model in use under its own name, for an app that lists the models to pick
  from.
- **Your `config.toml` wins.** A budget or model list changed in LiteLLM's admin UI is set back on the next start.
- **Deleting a table by hand doesn't revoke the key.** `modelhearth key remove coder` does both, and `key list` shows a key
  that was left behind.

## Cloud models

They run through [OpenRouter](https://openrouter.ai), on your own account.

1. Create an API key in your OpenRouter account, and set a credit limit on it there. In its
   [privacy settings](https://openrouter.ai/settings/privacy), choose **ZDR only**
   ([why](#which-providers-may-serve-them)).
2. Run `modelhearth openrouter-key`. It asks for the key without showing it.
3. Add each model to your [models.toml](configuration.md#modelstoml), with its id from OpenRouter's website and its
   limits. `modelhearth setup --models cloud` starts that file for you, for a computer without a local model.
4. Name the models in the `models` of the keys that should use them.
5. Run `modelhearth restart litellm`, then `modelhearth test`, which sends a short chat to each.

An app gets a cloud model only when it asks for it by name. There is no automatic switch from the local model to a cloud
one.

### Which providers may serve them

OpenRouter passes a request on to one of many providers. modelhearth adds these rules to every cloud model, and no setting
turns them off:

- **Providers that train on prompts are left out** (`data_collection: deny`).
- **Providers that keep prompts are left out** (`zdr: true`, zero data retention). OpenRouter makes one exception, which only
  your account can close: providers that keep prompts to look for abuse, and for nothing else. A personal account allows
  them until you choose **ZDR only** in its [privacy settings](https://openrouter.ai/settings/privacy). More in
  [OpenRouter's docs](https://openrouter.ai/docs/guides/features/zdr).
- **China-based providers are left out,** by parent company: Baidu, Alibaba, DeepSeek, Z.AI, StreamLake, StepFun,
  SiliconFlow, Moonshot, MiniMax, Tencent, Xiaomi, Novita and Nex AGI. Models made in China are fine: others run them.
  This is a list of names, so a provider that is new to OpenRouter gets through until a new version of modelhearth lists
  it.
- **Open-weight models run at full quality only:** fp8 or better. Some providers run smaller versions that give worse
  answers. Set `open_weights = true` for such a model, and `false` for a closed one, like OpenAI's: OpenRouter doesn't know
  how those run, so the rule would leave no provider.

When the rules leave a model without any provider, `modelhearth test` fails for it.

## Sharing

With [Tailscale](https://tailscale.com/download) on this computer, your other devices can use the models:

```powershell
modelhearth share start
```

On Linux, Tailscale lets only root change what is shared, until you allow your own user once:
`sudo tailscale set --operator=$USER`.

It prints the address, like `http://<computer>.<tailnet>.ts.net:4000/v1`. The share stays on after a restart, until
`modelhearth share stop`. It publishes only the gateway's `/v1`, so every request needs a key. The admin UI and the local
model's own port stay on this computer.

- **Use the name, not the `100.x` address,** which answers `404 page not found`.
- **Who can reach it** is up to your tailnet's access rules, in the Tailscale admin console. This one allows your own
  devices (`tag:models` is the tag you gave this computer):

  ```json
  {"src": ["autogroup:member"], "dst": ["tag:models"], "ip": ["tcp:4000"]}
  ```
- **Another person** gets a key of their own, with its own budget: [apps.md](apps.md).

## The admin UI

LiteLLM has a web page for spend and logs: `http://localhost:4000/ui`, on this computer only. Log in as `admin`, with the
master key as the password. The master key is `LITELLM_MASTER_KEY` in `litellm/litellm.env` in modelhearth's home folder. It
can do everything, so keep it to yourself and never give it to an app.

Change models, keys and budgets in your files and not there: the next start would undo it.
