# Changelog

What changed for users in each release, with a link to each pull request.

## Unreleased

- Features
  - Cloud models go only to providers with zero data retention. A model without one, like Claude Opus 5.6 today, stops working ([#98](https://github.com/seanmccu/modelhearth/pull/98))

## 0.1.1 - 2026-12-29

- Dependency updates
  - Basalt's image has Pillow 13.0.0 and pypdf 7.4.0, which fix known vulnerabilities in reading images and PDFs ([#94](https://github.com/seanmccu/modelhearth/pull/94))

## 0.1.0 - 2026-12-16

The first release. Install it with `uv tool install modelhearth`. modelhearth sets up and runs, with one command each:

- a local model on an NVIDIA RTX 50 series card, on Windows 11 and Ubuntu: Qwen4 35B-A3B on Basalt, or a model of your
  choice on Basalt or vLLM;
- a LiteLLM gateway with a key, a list of models and a monthly budget for each app, for the local model and for cloud
  models through OpenRouter. Cloud models alone also run on a Mac;
- a share of the gateway on your tailnet, if you want it.
