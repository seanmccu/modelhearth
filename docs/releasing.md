# Updates and releases

For the maintainer: how the pinned versions move, how a release is made, and what the project needs that isn't in the repo.

## Updating the pins

[Renovate](https://github.com/apps/renovate) opens a pull request for each pinned dependency that has a newer
release. `renovate.json` holds the rules, and a `# renovate:` comment above a line of
`src/modelhearth/defaults/config.toml`, or of a workflow's `env:` block, tells it where that pin comes from.

- **When:** weekly, at any time on Monday (America/Chicago), for releases at least 14 days old. A newer release that
  turns 14 days old while a PR is open updates that PR on the next run. Docker digest updates are the exception:
  monthly (below).
  Security fixes that OSV knows about (PyPI and npm packages only) skip both the wait and the schedule; for
  LiteLLM, which the tailnet reaches, that's the point.
- **One dependency per PR**, except what moves together: CI's actions in one PR (majors included), uv in the
  workflows with `uv_build`, and the vLLM image with the expert-cache extension, which break each other. Those last
  two come as one PR only after you tick them on Renovate's Dependency Dashboard issue.
- **LiteLLM** stays on its 1.108 LTS line; its PR changes `[litellm] version` only, and you add the digest with
  `uv run python tools/pin.py litellm`.
- **Postgres** stays on major version 16 (`[postgres] version`); a major upgrade needs a data migration.
- **Docker digests** (Postgres, vLLM) carry no release date, so the 14-day minimum can't apply to them. Check the
  image's date on Docker Hub before merging. Postgres' come on the first day of the month; vLLM's waits for the
  Dependency Dashboard (above).
- **Basalt's base images** (`[basalt.base]` CUDA, `[basalt.uv]`): monthly, and CUDA stays on 13, which Basalt is
  built for.
- **Open WebUI** (`src/modelhearth/payload/compose.open-webui.yaml`): its version, like any other. Only new installs get
  it. Try it as `docs/apps.md` says before merging, and when the image's size changed much, correct `DOWNLOAD` and `DISK`
  in `src/modelhearth/_openwebui.py`. The file's name has to start with `compose`, or Renovate doesn't find it.
- **gitleaks and actionlint in CI:** a PR each, labelled `needs-pin`, with the version only. Set the `_SHA256` below it
  in `.github/workflows/ci.yml` by hand: the PR says where it comes from, and CI fails until it's right.
- **Not tracked:** the local model's `revision` (`src/modelhearth/defaults/models.toml`), cosign (`COSIGN_VERSION` and
  its checksum in `tools/pin.py`), Basalt's release, Python and Python packages (below), and the newest Python CI tests
  (`NEWEST_PYTHON` in `.github/workflows/ci.yml`). Bump those by hand.

A commit of yours on a Renovate branch stops Renovate from updating that PR. Its "rebase" checkbox starts the branch over,
without your commit.

### What else names a pin

Some pins have a digest or a checksum of their own, or are named in a test or a page. Change these in the same PR. CI
notices only the ones in a test, and the `_SHA256`s in its own `env:` block:

| Pin | Change with it |
|---|---|
| `[litellm] version` | `image`, with `tools/pin.py` (below), and `LITELLM_VERSION` in `tests/test_pin.py` |
| `[vllm.extension] commit` | the links to its guide, which name the commit, in `src/modelhearth/defaults/models.toml` and `docs/models.md`; the short commit in `tests/test_vllm.py`. Compare the guide's flags with the model's `args` |
| `[basalt] version` | `release_sha256`, what the steps for Basalt (below) name, and the version in `tests/test_basalt_image.py` |
| Open WebUI | the version in `docs/apps.md`, and its sizes there when they changed much |
| a local model's `revision` | on Basalt, `sha256`. With `--trust-remote-code` in its `args`, read the model's Python files first |
| `COSIGN_VERSION` | `COSIGN_CHECKSUMS_SHA256`, the sha256 of that release's `cosign_checksums.txt` |
| actionlint and gitleaks in CI's `env:` block | the `_SHA256` beside each version |

### Applying an update

Each PR's description says how to apply it:

| PR updates | Apply it where the stack runs (check out the PR's branch first) |
|---|---|
| `[litellm] version` | `uv run python tools/pin.py litellm` (resolves and cosign-verifies the digest), set `LITELLM_VERSION` in `tests/test_pin.py` (CI fails until then), commit both to the branch, `uv run modelhearth restart litellm` |
| `[postgres] image` | `uv run modelhearth start litellm` (recreates Postgres) |
| `[vllm] image`, `[vllm.extension] commit` | `uv run modelhearth model download local/qwen4-35b-a3b-vllm` (pulls the image, puts the extension in its volume), then `uv run modelhearth model use local/qwen4-35b-a3b-vllm` |
| the package's tools and libraries (`uv.lock`) | nothing: `uv run` installs the new lock on the next command |
| `[basalt.base]`, `[basalt.uv]` | `uv run modelhearth model download local/qwen4-35b-a3b` (builds the new image), then, with that model in use, `uv run modelhearth restart model` |
| a local model's `revision` | `uv run modelhearth model download <model>`, then, with that model in use, `uv run modelhearth restart model` |
| Open WebUI | nothing in the stack: try it as a new install (above) |
| CI actions, the tools in CI's `env:` block | nothing: CI on the PR is the test |

Then run `modelhearth test` and merge. CI has already checked the PR: a bad pin or a moved `# renovate:` comment fails
`ci/check_repo.py`. **Rollback** is reverting the PR's commit and applying again.

### Digests for the images

**`tools/pin.py`** turns the versions and tags in `src/modelhearth/defaults/config.toml` into digests, for maintainers,
in a checkout: `uv run python tools/pin.py` for every image, or with the names of some (`vllm`, `litellm`, `postgres`);
`--dry-run` only prints. It reads the digests from the registries' API (no Docker needed) and checks LiteLLM's signature
with cosign, which it downloads into `.build/pin` and checks against the checksum pinned in the script.

### A new Basalt release

**Basalt** publishes no image, so `modelhearth` builds one from its release
([jesdga95/basalt](https://github.com/jesdga95/basalt/releases)) and gives it a local tag,
`modelhearth-basalt:<version>-<hash>`. The hash covers the Dockerfile and every pin, so a change to either makes a new
image and an unchanged one is never built twice. Renovate doesn't propose new releases, because a version without its
checksum can't be built. To move to another release, at least 14 days old:

1. Set `version` and `release_sha256` in `[basalt]` (`src/modelhearth/defaults/config.toml`). The release page shows
   the sha256 of `basalt-v<version>-linux-x64.tar.gz`; check it against a download of your own.
2. Compare the release's `requirements.txt` with the packages in `src/modelhearth/payload/basalt.Dockerfile`. For one
   that changed, put in the new version and the sha256 of its wheel for Python 3.12 on x86-64 Linux, from its files on
   PyPI. The build stops on a package or version that isn't there, or a wheel that doesn't match. Another Python
   (`[basalt.python]`) needs its own wheels' hashes, and a `[basalt.uv]` new enough to know that version. The Dockerfile's
   `sed` line puts in newer versions than 0.7.3 names, of Pillow and pypdf, for security fixes: take each out once the
   release names that version or a newer one, and correct it if the release names another old one.
3. Compare the release's list of models and the version of its model files (`model_file.py` in its `tools` folder) with `ARCHITECTURES`
   and `PACK_VERSION` in `src/modelhearth/_basalt.py`, and its `serve --help` with the flags there.
4. `uv run modelhearth setup` builds the image, then `uv run modelhearth restart model` and `uv run modelhearth test`.

Old images stay on disk until you delete them (`docker image ls modelhearth-basalt`, then `docker image rm`). They share
the CUDA layers, so each one after the first takes about 0.45 GB.

## Releases

The maintainer decides when there is a release and which version it gets, by [SemVer](https://semver.org). Before 1.0.0, a
change that breaks the public interface (the commands and their switches, the settings, `--json` output, the exit codes)
raises the minor version, and everything else the patch.

1. **A pull request for the release,** titled with the version and a short summary. It sets the version in `pyproject.toml`
   and `uv.lock` (`uv version X.Y.Z` does both), and turns "Unreleased" in `CHANGELOG.md` into the version and its date.
2. **The tag** `vX.Y.Z` on the merge commit in `main`. It publishes nothing.
3. **Publishing,** by hand: on GitHub under Actions, choose the workflow `release`, then "Run workflow", and pick the tag
   under "Use workflow from". It stops when the tag isn't the version in `pyproject.toml`. This can't be undone: PyPI never
   takes the same version twice.
4. **A check from outside:** `uv tool install --force --refresh "modelhearth==X.Y.Z"`, then `modelhearth --version`. Right
   after a release, PyPI may still give the version before to an install without a number.
5. **A GitHub release** on the tag, after that check: `gh release create vX.Y.Z --verify-tag --title "modelhearth X.Y.Z"
   --notes-file <file>`. The notes are the version's entry in `CHANGELOG.md`, how to install or update, what to run after
   updating (from the release's pull requests: the changelog doesn't say), and links to the package on PyPI and to the
   changelog at that tag. It has no files of its own: the package is on PyPI.

`release.yml` in `.github/workflows/` uses trusted publishing: PyPI trusts that workflow in the repo's `pypi` environment, so
no token is stored. Each file it uploads carries a [PEP 740](https://peps.python.org/pep-0740/) attestation that says which
repo, workflow and tag built it. PyPI shows it, and anyone can verify it.

## Outside this repo

What the project needs that the repo doesn't hold, so it has to be set up again by hand if it's lost:

- **PyPI's trusted publisher** for `modelhearth`: this repo, `release.yml`, the environment `pypi`. There is no token.
- **The environment `pypi`** on GitHub, which only `main` and `v*` tags can use (the workflow itself runs only on a tag).
- **The rulesets** on GitHub: `main` takes pull requests only, with CI passed and the maintainer's approval, and only an
  admin makes `v*` tags.
- **The approval for CI on pull requests from outside,** on GitHub under Settings, Actions, General: "Require approval for
  all external contributors". GitHub offers it only on a public repo.
- **Renovate's GitHub App,** installed on this repo. `renovate.json` holds its settings.
