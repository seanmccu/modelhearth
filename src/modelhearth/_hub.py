"""Hugging Face, asked over its API for what a model's repo has before anything is downloaded."""

from __future__ import annotations

from dataclasses import dataclass

from ._errors import ModelhearthError, NotRunning
from ._http import Http

URL = "https://huggingface.co"


@dataclass(frozen=True)
class HubFile:
    size: int          # bytes
    sha256: str        # "" for a small file, which Hugging Face lists without one


def files(http: Http, repo: str, revision: str) -> dict[str, HubFile]:
    """The files in a repo at a commit, by path. ModelhearthError when Hugging Face doesn't have it, or can't be
    reached."""
    try:
        answer = http.request("GET", f"{URL}/api/models/{repo}/tree/{revision}?recursive=true", timeout=60)
    except NotRunning as e:
        raise ModelhearthError(f"can't reach Hugging Face, where the model comes from: {e}") from e
    if not answer.ok:
        raise ModelhearthError(f"Hugging Face doesn't offer {repo} at {revision[:12]} (HTTP {answer.status}): its "
                               "publisher may have deleted that revision. Check repo and revision in the model list")
    try:
        return {str(f["path"]): HubFile(int(f["size"]), str((f.get("lfs") or {}).get("oid", "")))
                for f in answer.json() if f["type"] == "file"}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ModelhearthError(f"Hugging Face's list of {repo}'s files can't be read") from e
