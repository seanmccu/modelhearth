"""HTTP requests (LiteLLM's API, the local model's). Everything that makes one goes through an Http, so tests can pass a
fake."""

from __future__ import annotations

import http.client
import json as jsonlib
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ._errors import NotRunning


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return jsonlib.loads(self.body or b"null")


class Http(Protocol):
    def request(self, method: str, url: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30) -> Response:
        """Sends a request. An HTTP error status comes back as a Response; no answer at all raises NotRunning."""
        ...


def answers(http: Http, url: str) -> bool:
    """Whether something answers there, with a success status."""
    try:
        return http.request("GET", url, timeout=5).ok
    except NotRunning:
        return False


class UrllibHttp:
    """The real client, standard library only."""

    def request(self, method: str, url: str, *, json: Any = None, headers: Mapping[str, str] | None = None,
                timeout: float = 30) -> Response:
        data = None if json is None else jsonlib.dumps(json).encode()
        sent = {"Accept": "application/json", **(headers or {})}
        if data is not None:
            sent.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=sent, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return Response(resp.status, resp.read(), dict(resp.headers.items()))
        except urllib.error.HTTPError as e:
            return Response(e.code, e.read(), dict(e.headers.items()) if e.headers else {})
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
            reason = getattr(e, "reason", e)
            raise NotRunning(f"{url} did not answer: {reason}") from e
