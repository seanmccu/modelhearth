# Local models

One local model runs at a time. The default is Qwen4 35B-A3B on Basalt. The default list also has the same model on vLLM,
and you can [add others](#another-model-or-another-card).

## Which cards

The defaults are made for an RTX 5070 Ti with 16 GB, the one card modelhearth was tested on. The default model should work
on any RTX 50 series card, because Basalt fits it to the memory that is free: what doesn't fit on the card stays in RAM.

- **A smaller card** is slower, since more of the model is in RAM. With other programs using 10.4 GB of the 16 GB, the
  default model still answered correctly. With 13 GB in use, it didn't start, and said why.
- **A larger card** holds more of the model, and is faster.
- **Other people's results** with this model on Basalt, on cards from 8 to 32 GB, are in
  [Basalt's list of runs](https://github.com/jesdga95/basalt/tree/main/docs/community/runs/qwen4-35b-a3b). Their settings
  differ from modelhearth's, so your speed will too.

The same model on vLLM is tuned for a 16 GB card and doesn't fit itself to another one ([below](#a-model-on-vllm)). Tell us
how your card does: [CONTRIBUTING.md](../CONTRIBUTING.md#what-is-welcome).

## Download, switch, delete

```powershell
modelhearth model list
modelhearth model download local/qwen4-35b-a3b-vllm
modelhearth model use local/qwen4-35b-a3b-vllm
modelhearth model remove local/qwen4-35b-a3b
```

- **`list`** shows the local models in the model list, which are on this computer, and which one is in use.
- **`download`** first checks that your card can run the model, that the model is still offered at its pinned version, and
  that there is room. Then it says how large the engine and the model are, and asks before each. What runs goes on
  meanwhile. A download that was cut off goes on where it stopped when you run it again.
- **`use`** never downloads. It sets `[model] use` in your `config.toml`, stops the old model, starts the new one, and
  checks it with a chat and a tool call. The local model is away while the new one loads. If the new one doesn't start, it
  prints the command that goes back.
- **`remove`** deletes a model's files, not its entry in the list, and never those of the model in use.

An app that asks for `local/default` goes on working after a switch. One that asks for a model by its own name gets an
error until that model runs again.

## Engines

The engine is the program that runs the model. A model's entry names it.

| | Basalt | vLLM |
|---|---|---|
| Cards | NVIDIA RTX 50 series (Blackwell), driver 580 or newer | most NVIDIA cards |
| Models | the ones on [its list](https://github.com/jesdga95/basalt/blob/v0.7.3/docs/models/index.md), from files of its own (`.basalt`) | most models on Hugging Face |
| Download | about 2 GB, 6 GB on the disk | about 20 GB, 35 GB on the disk |
| A model larger than the card | it keeps what fits on the card and the rest in RAM, by itself, for some models | by hand, or with the [vllm-expert-cache](https://github.com/nick-pape/vllm-expert-cache) extension for some mixture-of-experts models |

Basalt is the faster one for the default model ([benchmarks](#benchmarks)). vLLM runs many more models.

## Another model or another card

The model list ([models.toml](configuration.md#modelstoml)) can hold several local models. Copy the default list to a
`models.toml` beside your `config.toml`, add an entry, then download and use it. For example, another one that Basalt runs:

```toml
[[model]]
name = "local/gemma-4-26b-a4b"
title = "Gemma 4 26B-A4B"
engine = "basalt"
repo = "jesdga/Gemma-4-Basalt"
revision = "cb6c5e5d400c0a0640bc64974449ac3cb367bb8e"
file = "Gemma-4-26B-A4B-it-NVFP4-F8.basalt"
sha256 = "47b5c5a4fcabee663544a4a6b1f7551bfe780b4925b02b6f1cd0ff5ae8e2db9d"
served_names = ["gemma4"]
context = 131072
output = 32768
kv = "fp8"
max_running = 4
```

- `revision` is the model's commit on Hugging Face, and `sha256` is the file's, which its page there shows. They make sure
  you get the same model every time.
- **How much a model needs from your card** is on its page in Basalt's list. Some need more than 16 GB.
- **For an older card, or a model that Basalt doesn't run,** write an entry for vLLM.

### A model on vLLM

The default list has one model on vLLM, `local/qwen4-35b-a3b-vllm`. It is made for a 16 GB RTX 50 card with 48 GB of RAM,
and downloads 47 GB besides vLLM itself. For another card or model, write an entry of your own. Start from this, with your
own values:

```toml
[[model]]
name = "local/my-model"
title = "My model"
engine = "vllm"
repo = "organization/model"
revision = "the 40 characters of its commit on Hugging Face"
served_names = ["my-model"]
context = 32768
output = 8192
args = ["--gpu-memory-utilization", "0.9"]
```

Agents need tool calls, which vLLM turns on for each model with flags in `args`: `"--enable-auto-tool-choice"`, and
`"--tool-call-parser"` with the parser for that model
([vLLM's list](https://docs.vllm.ai/en/latest/features/tool_calling/)). `modelhearth model use` checks a chat and a tool
call after it starts the model.

The [default list](../src/modelhearth/defaults/models.toml) describes every field.

## Tuning

Change the model's entry in your `models.toml`, then run `modelhearth restart model`, and `modelhearth restart litellm` after
a change to `context`, `output` or `served_names`.

| Field | Effect |
|---|---|
| `context` | the longest conversation, in tokens. A longer one takes room on the card from the model, which makes it slower |
| `vision` | `true` lets the model read images. On Basalt it takes room only while it reads one. On vLLM it takes room all the time, about 0.85 GB for the default entry |
| `max_running` | Basalt: how many requests run at once. They share the room for one full conversation |
| `kv` | Basalt: how the conversation is stored. `int8` is closer to full precision for Qwen, and `nvfp4` leaves more room for the model. Gemma uses `fp8` |
| `kv_cache_bytes` | vLLM: the room for conversations, in bytes. Change it together with `context`. Without it, vLLM uses what is left of the card |
| `max_batched_tokens` | vLLM: how much of a prompt is read at once. More reads long prompts faster, and takes more of the card's memory |
| `args` | the engine's other flags |
| `image` | another version of the engine for this model only, with its digest |

vLLM keeps a whole model on the card. For some mixture-of-experts models larger than that, add `[model.expert_cache]` to the
entry, which runs the vllm-expert-cache extension.
[This guide for the RTX 5070 Ti](https://github.com/nick-pape/vllm-expert-cache/blob/5ea32b9490524517bf4b0f3fbc9941d49f39028b/docs/ONBOARDING-RTX-5070-TI.md),
has the numbers and the `args` that go
with them for Qwen4 35B-A3B on a 16 GB card, and says how to change them for another card:

| Field | Effect |
|---|---|
| `active` | how many of each layer's experts stay on the card. 56 leaves room for a context of 131072 tokens, 64 for a monitor on the card. Each 8 take about 0.53 GB |
| `slots` | how far `active` can grow while the model runs |
| `host_rows` | `"auto"` keeps only the other experts in RAM, which saves about 4.4 GB. `256` keeps them all |

After a few requests, `modelhearth logs model --activity` must show a bank with `active` slots. It warns when the bank is
empty: then lower `active` by 8.

## What it's doing

`modelhearth logs model --activity` prints a line for each request. On vLLM it looks like this, and on Basalt much the same:

```
[23:48:46] request started  (running 1, waiting 0)
[23:48:50]   generating at 88 tok/s | running 1, waiting 0 | KV cache 7%
[23:48:56] done (1 req): prompt 3,200 tok, prefill 800 tok/s, first token 4.1s | output 440 tok, decode 88 tok/s | MTP accept 70%
```

Prefill is how fast it reads your prompt, and decode is how fast it writes. Prefill leaves out what it remembered from
an earlier request.

## Benchmarks

```powershell
modelhearth model bench             # writing and reading
modelhearth model bench decode      # writing only
modelhearth model bench prefill     # reading only
```

It measures four prompts one at a time, then with two and four requests at once, then prompts of up to 16,000 words. On
vLLM it also prints the engine's own counters. Stop other apps that use the model first. Each report is saved in
`benchmarks` in modelhearth's home folder, with the settings, so you can compare before and after a change.

Measured on an RTX 5070 Ti (PCIe 4.0 x16, 64 GB RAM, a desktop running on the card) on 2026-12-15, with Qwen4 35B-A3B and a
context of 131072 tokens, in tokens a second. Both are the entries in the default list, vLLM's measured on 2026-12-16:

| | Basalt 0.7.3 | vLLM |
|---|---|---|
| One request | 201 to 215 | 62 to 63 |
| Two at once, together | 247 to 268 | 75 to 79 |
| Four at once, together | 297 to 325 | 78 to 79 (it runs two at a time) |
| Reading a 16,000-word prompt | 3,520 to 3,760 | 1,370 to 1,970 |
