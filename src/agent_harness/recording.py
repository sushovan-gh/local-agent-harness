"""Record, cache and strictly replay model requests.

Replay is ordered within each episode. Two identical requests can produce
different samples, so matching by content alone would lose information.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Literal

from agent_harness.backends import Backend, ReplayError, Request, Response
from agent_harness.config import canonical, digest

Mode = Literal["record", "cache", "replay"]


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a file so an interrupted run leaves a valid checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


class EpisodeSession:
    """Mediate every model call in one episode and account for its cost."""

    def __init__(
        self,
        mode: Mode,
        backend: Backend | None = None,
        recorded: list[dict[str, Any]] | None = None,
        cache_dir: Path | None = None,
        cache_scope: str = "",
    ) -> None:
        """Replay sessions deliberately require no backend, which keeps CI offline."""
        self.mode = mode
        self.backend = backend
        self.recorded = recorded or []
        self.cache_dir = cache_dir
        self.cache_scope = cache_scope
        self.calls: list[dict[str, Any]] = []
        self.cache_hits = 0

    def call(self, endpoint: str, payload: dict[str, Any], purpose: str = "agent") -> Response:
        """Execute or replay a request and append it to the episode trace.

        The purpose distinguishes retries and judging without changing the
        request sent to the model.
        """
        request = {"endpoint": endpoint, "payload": copy.deepcopy(payload)}
        index = len(self.calls)
        if self.mode == "replay":
            if index >= len(self.recorded):
                raise ReplayError(f"recording exhausted at call {index + 1}")
            entry = self.recorded[index]
            if canonical(entry["request"]) != canonical(request) or entry["purpose"] != purpose:
                raise ReplayError(
                    f"request differs from recording at call {index + 1}; "
                    "the prompt, model settings or agent behavior changed"
                )
            response = Response.from_dict(copy.deepcopy(entry["response"]))
        else:
            if self.backend is None:
                raise ValueError("live execution requires a backend")
            cache_path: Path | None = None
            if self.mode == "cache":
                if self.cache_dir is None:
                    raise ValueError("cache mode requires a cache directory")
                key = digest({"scope": self.cache_scope, "index": index, "request": request})
                cache_path = self.cache_dir / f"{key}.json"
            if cache_path is not None and cache_path.exists():
                response = Response.from_dict(json.loads(cache_path.read_text(encoding="utf-8")))
                self.cache_hits += 1
            else:
                response = self.backend.call(Request(endpoint, copy.deepcopy(payload)))
                # Transient failures should not become permanent cache entries.
                if cache_path is not None and response.error is None:
                    write_json(cache_path, response.to_dict())
        self.calls.append({"request": request, "purpose": purpose, "response": response.to_dict()})
        return response

    def finish(self) -> None:
        """Detect unused recorded calls, which indicate divergent agent behavior."""
        if self.mode == "replay" and len(self.calls) != len(self.recorded):
            raise ReplayError(
                f"replay used {len(self.calls)} of {len(self.recorded)} recorded calls"
            )
