# Contributing

## What is welcome

- **Bug reports and questions,** as an issue. Say which system and graphics card you have, and paste what the command
  printed. `modelhearth status` and `modelhearth config` help too. They print no keys, but `status` shows your tailnet's name
  when you share something, so take that out.
- **Results from other cards.** modelhearth was tested on one card, an RTX 5070 Ti with 16 GB. If you have another one, open
  an issue with the card, your RAM, whether `modelhearth setup`, `start` and `test` passed, and the report that
  `modelhearth model bench` saved.
- **Small fixes,** as a pull request right away.
- **Anything larger,** as an issue first, so you don't write something that doesn't fit. What is planned is in the
  [open issues](https://github.com/seanmccu/modelhearth/issues).

One person maintains this, so an answer can take a while. Report a vulnerability privately:
[SECURITY.md](SECURITY.md).

## Working from a checkout

```powershell
git clone https://github.com/seanmccu/modelhearth
cd modelhearth
uv run modelhearth --help
```

uv installs Python and the pinned tools. `uv run modelhearth` runs the checkout's code, with the same home folder and the
same containers as an installed modelhearth. `uv tool install .` installs the checkout.

The package uses only the standard library. Its commands are the public interface, and its Python API is internal. It
carries its defaults and the files it copies into containers.

## Before you open a pull request

Run the checks from the top folder:

```powershell
uv sync --locked
uv run python ci/check_repo.py
uv run ruff check
uv run mypy
uv run pytest
```

[AGENTS.md](AGENTS.md) has the rules for a change, for people and agents alike: one change per pull request, the docs
updated with it, every version pinned, and no secrets or values of your own in the defaults. The pull request says what you
tested and what you couldn't.

## What CI runs

Every pull request gets the same checks on GitHub's runners, on Linux, Windows and macOS, and a scan for secrets:
[docs/testing.md](docs/testing.md#ci). All of them have to pass before it can be merged.

When you aren't a collaborator on this repo, CI waits until the maintainer has looked at your change and approved the run,
and again after each push. So checks that say they are waiting for approval are normal, and you don't have to do anything. The
checks run without secrets and can't change the repo. CI has no graphics card, so say in the pull request what you tested on
yours.

## More

| Page | What's in it |
|---|---|
| [docs/project-structure.md](docs/project-structure.md) | what each file is for |
| [docs/testing.md](docs/testing.md) | what CI checks, and how to test what it can't |
| [docs/design.md](docs/design.md) | how the parts fit together, and what can reach what |
| [docs/releasing.md](docs/releasing.md) | how the pinned versions are updated, and how a release is made |
