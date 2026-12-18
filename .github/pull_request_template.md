## What and why

<!-- What changed, and why. Link the issue: Closes #n -->

## How it was tested

<!-- CI runs the static checks and unit tests. Paste the result of anything run on the PC,
     e.g. modelhearth test, or say what couldn't be run. -->

## Checklist (AGENTS.md)

- [ ] Any local-setup change is captured in the package or its `defaults/config.toml` (defaults only; your own values go in your own `config.toml`)
- [ ] README and `docs/` are current (commands, switches, layout, ports, versions, security notes)
- [ ] A change a user would notice has a line in `CHANGELOG.md`, under Unreleased, with a link to this pull request
- [ ] New pins are by digest or exact version, at least 14 days old
- [ ] No secrets, keys or private data
- [ ] A change to a command, a switch or `--json` output is called out here and in `docs/cli.md`
- [ ] What the maintainer has to run to apply it is noted (`modelhearth restart <part>`, `modelhearth setup`)
