"""Pluggable model backends and the local Ollama implementation."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx


@dataclass(frozen=True)
class Request:
    """A backend-neutral request; its full content is the recording key."""

    endpoint: str
    payload: dict[str, Any]


@dataclass
class Response:
    """Model output and measured cost, preserved unchanged during replay."""

    data: dict[str, Any]
    latency_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {"data": self.data, "latency_s": self.latency_s, "error": self.error}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Response:
        """Restore a recorded response."""
        return cls(data=value["data"], latency_s=value["latency_s"], error=value.get("error"))


class Backend(Protocol):
    """Interface implemented by Ollama, recordings and test doubles."""

    def call(self, request: Request) -> Response:
        """Execute one request and return transport failures as response errors."""
        ...


class ReplayError(Exception):
    """A recording cannot reproduce the current execution; never fall back to live calls."""


class OllamaBackend:
    """Call a loopback Ollama server. Remote hosts are refused to keep runs local."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Validate the address now; no network request is made until a task runs."""
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise ValueError("Ollama URL must point to localhost")
        self.base_url = base_url.rstrip("/")
        # Ignore proxy environment variables so local prompts stay on this machine.
        self.client = httpx.Client(timeout=timeout_s, transport=transport, trust_env=False)

    def call(self, request: Request) -> Response:
        """Send chat or embedding requests and retain only fields needed for replay."""
        if request.endpoint not in {"chat", "embed"}:
            raise ValueError(f"unknown endpoint: {request.endpoint}")
        start = time.perf_counter()
        try:
            resp = self.client.post(f"{self.base_url}/api/{request.endpoint}", json=request.payload)
            resp.raise_for_status()
            raw = resp.json()
            if request.endpoint == "chat":
                message = raw.get("message") or {}
                normalized: dict[str, Any] = {"content": message.get("content") or ""}
                if message.get("tool_calls"):
                    normalized["tool_calls"] = message["tool_calls"]
                data = {
                    "message": normalized,
                    "prompt_tokens": int(raw.get("prompt_eval_count") or 0),
                    "completion_tokens": int(raw.get("eval_count") or 0),
                    "done_reason": raw.get("done_reason") or "",
                }
            else:
                data = {
                    "embeddings": raw.get("embeddings") or [],
                    "prompt_tokens": int(raw.get("prompt_eval_count") or 0),
                    "completion_tokens": 0,
                }
            return Response(data=data, latency_s=time.perf_counter() - start)
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            return Response(
                data={},
                latency_s=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        """Close pooled HTTP connections."""
        self.client.close()


BackendFactory = Callable[[str, float], Backend]
BACKENDS: dict[str, BackendFactory] = {
    "ollama": lambda url, timeout: OllamaBackend(url, timeout),
}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Allow another local backend to be selected without changing agents or scorers."""
    BACKENDS[name] = factory


def create_backend(name: str, url: str, timeout_s: float) -> Backend:
    """Instantiate a registered backend or report the available names."""
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; available: {', '.join(BACKENDS)}")
    return BACKENDS[name](url, timeout_s)
