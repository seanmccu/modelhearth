# Security

modelhearth runs a local model and a gateway on your computer, and shares the gateway on your tailnet if you turn that on.
[docs/design.md](docs/design.md#what-can-reach-what) says what can reach what, and
[docs/gateway.md](docs/gateway.md#which-providers-may-serve-them) which cloud providers may see your prompts.

## Reporting a vulnerability

Report it privately: on this repo's Security tab, choose "Report a vulnerability". Please don't open a public issue or
pull request for it.

Worth reporting, for example:

- Something outside this computer that reaches the local model's port, Postgres or LiteLLM's admin UI.
- A request that gets an answer through the gateway without a key, or beyond its key's models or budget.
- A key, the master key or the OpenRouter key in a log, a URL, an error message, or a file that other users of the
  computer can read.
- A cloud model's request that goes out without the rules for providers.
- An image, program or model that is used although it doesn't match its pinned digest, sha256 or commit.

A vulnerability in LiteLLM, vLLM, Basalt or Open WebUI itself belongs with that project. Tell us too when the version that
modelhearth pins has it.

Limits that [docs/design.md](docs/design.md) already names aren't vulnerabilities on their own, such as programs on this
computer using the local model's port without a key.

## Supported versions

Only the latest release gets fixes.
