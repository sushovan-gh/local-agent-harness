"""Offline fixtures; every test is blocked from opening network connections."""

from __future__ import annotations

import copy
import json
import socket
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from agent_harness.backends import Request, Response
from agent_harness.config import Suite, Task


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make an accidental live model call fail immediately."""

    def denied(*args: Any, **kwargs: Any) -> Any:
        """Reject network access during offline tests."""
        raise AssertionError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


class FakeBackend:
    """Scripted backend that records requests and returns deterministic responses."""

    def __init__(self, responses: list[Any]) -> None:
        """Accept strings, response objects or native/embedding dictionaries."""
        self.responses = deque(responses)
        self.requests: list[Request] = []

    def call(self, request: Request) -> Response:
        """Return the next scripted response and fail if the script is exhausted."""
        self.requests.append(copy.deepcopy(request))
        if not self.responses:
            raise AssertionError("unexpected model call")
        item = self.responses.popleft()
        if isinstance(item, Response):
            return item
        if isinstance(item, dict) and "embeddings" in item:
            return Response(data=item, latency_s=0.5)
        if isinstance(item, dict):
            message = item
        else:
            message = {"content": item if isinstance(item, str) else json.dumps(item)}
        return Response(
            data={
                "message": message,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "done_reason": "stop",
            },
            latency_s=2.0,
        )


@pytest.fixture
def fake() -> type[FakeBackend]:
    """Provide the fake backend class without requiring test modules to import conftest."""
    return FakeBackend


@pytest.fixture
def make_suite():  # type: ignore[no-untyped-def]
    """Build small suites with concise overrides."""

    def factory(**overrides: Any) -> Suite:
        """Create a default one-task suite."""
        data: dict[str, Any] = {
            "id": "lookup",
            "prompt": "What is stored under price.apple?",
            "tools": ["kv_get", "calculator"],
            "fixtures": {"kv": {"price.apple": 3}},
            "scorers": [{"kind": "numeric", "expected": 3}],
            "expected_tools": [{"name": "kv_get", "arguments": {"key": "price.apple"}}],
        }
        data.update(overrides)
        return Suite(name="test", tasks=[Task.model_validate(data)])

    return factory


@pytest.fixture
def root() -> Path:
    """Locate bundled suites independently of the current working directory."""
    return Path(__file__).resolve().parents[1]
