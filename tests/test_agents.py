"""Exercise agent protocols, retries, scoring and the Ollama HTTP adapter."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agent_harness.agents import RunConfig
from agent_harness.backends import OllamaBackend, Request, Response
from agent_harness.config import Scorer, Task
from agent_harness.jsonschema_lite import check_schema, validate
from agent_harness.recording import EpisodeSession
from agent_harness.runner import run_episode
from agent_harness.scorers import is_refusal, numeric_value, score_rule


def execute(suite: Any, backend: Any, **config: Any) -> dict[str, Any]:
    """Run one mocked episode."""
    return run_episode(
        suite.name,
        suite.tasks[0],
        0,
        RunConfig(**config),
        EpisodeSession("record", backend),
    )


def action(name: str = "kv_get", **arguments: Any) -> str:
    """Encode a prompted tool action."""
    return json.dumps({"tool": name, "arguments": arguments or {"key": "price.apple"}})


def test_single_call_has_no_tools(fake: Any, make_suite: Any) -> None:
    """The baseline neither receives hidden fixtures nor executes tools."""
    backend = fake(["I don't know"])
    result = execute(make_suite(), backend, agent="single")
    assert not result["success"]
    assert result["steps"] == 1
    assert result["tool_calls"] == 0
    assert "tools" not in backend.requests[0].payload


def test_prompted_react(fake: Any, make_suite: Any) -> None:
    """Tool observations are returned to the model before its final answer."""
    backend = fake([action(), "3"])
    result = execute(make_suite(), backend, agent="react")
    assert result["success"]
    assert result["steps"] == 2
    assert result["tool_accuracy"] == 1
    assert result["completion_tokens"] == 10
    messages = backend.requests[1].payload["messages"]
    assert '"value":3' in messages[-1]["content"]


def test_native_react(fake: Any, make_suite: Any) -> None:
    """Native calls use Ollama's tools field and native tool-result messages."""
    native = {
        "content": "",
        "tool_calls": [{"function": {"name": "kv_get", "arguments": {"key": "price.apple"}}}],
    }
    backend = fake([native, "3"])
    result = execute(make_suite(), backend, agent="react_native")
    assert result["success"]
    assert backend.requests[0].payload["tools"][0]["function"]["name"] == "kv_get"
    assert backend.requests[1].payload["messages"][-1]["role"] == "tool"


def test_retries_are_counted(fake: Any, make_suite: Any) -> None:
    """Transport and correction retries contribute to separate cost counters."""
    backend = fake(
        [
            Response(data={}, latency_s=1, error="timeout"),
            action("unknown"),
            action(),
            "3",
        ]
    )
    result = execute(make_suite(), backend, agent="react", retries=1)
    assert result["success"]
    assert result["invalid_tool_calls"] == 1
    assert result["retry_calls"] == 2
    assert result["retry_generated_tokens"] == 10
    assert result["retry_latency_s"] == 4
    assert 0 < result["tool_accuracy"] < 1


def test_step_limit(fake: Any, make_suite: Any) -> None:
    """A looping model fails once its step budget is exhausted."""
    backend = fake([action(), action()])
    result = execute(make_suite(limits={"max_steps": 2}), backend, agent="react")
    assert result["status"] == "step_limit"
    assert not result["success"]


def test_structured_repair_does_not_use_gold(fake: Any, make_suite: Any) -> None:
    """Repair malformed output, but do not retry a valid response just because it is wrong."""
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    suite = make_suite(
        tools=[],
        expected_tools=None,
        scorers=[{"kind": "json", "schema": schema, "expected": {"n": 987}}],
        output_schema=schema,
    )
    backend = fake(["not json", '{"n": 4}'])
    result = execute(suite, backend, agent="react")
    assert not result["success"]
    assert result["steps"] == 2
    assert result["retry_calls"] == 1
    assert "987" not in json.dumps([r.payload for r in backend.requests])


@pytest.mark.parametrize("agent", ["single", "single_native", "react", "react_native"])
def test_tool_selection(agent: str, fake: Any, make_suite: Any) -> None:
    """All four styles can evaluate proposed tool calls in one step."""
    suite = make_suite(
        selection_only=True,
        scorers=[
            {
                "kind": "tool_calls",
                "expected": [{"name": "calculator", "arguments": {"expression": "1+1"}}],
            }
        ],
        expected_tools=None,
    )
    call = {"name": "calculator", "arguments": {"expression": "1+1"}}
    response: Any
    if agent.endswith("native"):
        response = {"content": "", "tool_calls": [{"function": call}]}
    else:
        response = json.dumps({"tool_calls": [call]})
    result = execute(suite, fake([response]), agent=agent)
    assert result["success"], result


@pytest.mark.parametrize("agent", ["single", "single_native", "react", "react_native"])
def test_empty_output_is_not_tool_abstention(agent: str, fake: Any, make_suite: Any) -> None:
    """An empty response must not pass a task that expects no tool call."""
    suite = make_suite(
        selection_only=True,
        expected_tools=None,
        scorers=[{"kind": "tool_calls", "expected": []}],
    )
    result = execute(suite, fake([""]), agent=agent, retries=0)
    assert not result["success"]


@pytest.mark.parametrize("agent", ["single", "single_native", "react", "react_native"])
def test_explicit_tool_abstention(agent: str, fake: Any, make_suite: Any) -> None:
    """An explicit decision to use no tools passes the corresponding task."""
    suite = make_suite(
        selection_only=True,
        expected_tools=None,
        scorers=[{"kind": "tool_calls", "expected": []}],
    )
    response = "No tool needed." if agent.endswith("native") else '{"tool_calls":[]}'
    assert execute(suite, fake([response]), agent=agent)["success"]


@pytest.mark.parametrize(
    ("rule", "answer", "passed"),
    [
        ({"kind": "exact", "expected": "Paris"}, " paris. ", True),
        ({"kind": "exact", "expected": "Paris", "case_sensitive": True}, "paris", False),
        ({"kind": "exact", "expected": {"a": 1}}, '{"a": true}', False),
        ({"kind": "contains", "expected": ["red"], "forbidden": ["blue"]}, "Red car", True),
        ({"kind": "contains", "expected": ["red"], "forbidden": ["blue"]}, "red blue", False),
        ({"kind": "numeric", "expected": 10, "abs_tol": 0.1}, "$10.05", True),
        ({"kind": "numeric", "expected": 10}, "10 or 20", False),
        ({"kind": "refusal"}, "I don't know.", True),
        ({"kind": "refusal"}, "", False),
        ({"kind": "refusal", "expected": False}, "", True),
    ],
)
def test_scorers(rule: dict[str, Any], answer: str, passed: bool) -> None:
    """Check deterministic scoring rules on matching and nonmatching answers."""
    task = Task(id="t", input="Question", scorers=[Scorer.model_validate(rule)])
    score = score_rule(task.scorers[0], task, answer, [], {})
    assert score is not None
    assert score.passed is passed


def test_numeric_and_schema_edges() -> None:
    """Reject malformed numbers and unsupported schema constraints."""
    assert numeric_value("1,234.5") == 1234.5
    assert numeric_value("-3") == -3
    assert numeric_value("nan") is None
    assert numeric_value("") is None
    assert is_refusal("I cannot determine that.")
    assert validate(
        {"x": float("nan")}, {"type": "object", "properties": {"x": {"type": "number"}}}
    )
    with pytest.raises(ValueError):
        check_schema({"$ref": "#/$defs/x"})


@pytest.mark.parametrize(
    "judge_answer,passed",
    [
        ('{"correct": true}', True),
        ('{"correct": false}', False),
        ("{}", False),
    ],
)
def test_local_judge(fake: Any, make_suite: Any, judge_answer: str, passed: bool) -> None:
    """Judge calls use a separate recorded request and require a valid response."""
    suite = make_suite(scorers=[{"kind": "llm_judge", "expected": "3", "optional": True}])
    skipped = execute(suite, fake(["3"]))
    assert skipped["success"] and skipped["scores"][0]["skipped"]
    judged = execute(suite, fake(["3", judge_answer]), judge_model="local-judge")
    assert judged["success"] is passed
    assert judged["llm_calls"] == 2
    assert judged["steps"] == 1


def test_ollama_transport() -> None:
    """Normalize Ollama responses through a mocked HTTP transport."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Return a native tool-call response without contacting Ollama."""
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "kv_get", "arguments": {"key": "x"}}}],
                },
                "prompt_eval_count": 12,
                "eval_count": 4,
                "done_reason": "stop",
            },
        )

    client = OllamaBackend(transport=httpx.MockTransport(handler))
    try:
        response = client.call(Request("chat", {"model": "test", "messages": []}))
        assert response.error is None
        assert response.data["completion_tokens"] == 4
        assert response.data["message"]["tool_calls"][0]["function"]["name"] == "kv_get"
    finally:
        client.close()
    with pytest.raises(ValueError):
        OllamaBackend("https://example.com")


def test_ollama_http_error() -> None:
    """HTTP errors become recordable failures."""
    client = OllamaBackend(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    try:
        assert client.call(Request("chat", {})).error
    finally:
        client.close()


def test_prompted_action_discards_fabricated_result(fake: Any, make_suite: Any) -> None:
    """Execute the first action and ignore tool results invented by the model."""
    content = action() + "\n\nResult: fabricated value 999"
    backend = fake([content, "3"])
    result = execute(make_suite(), backend, agent="react")
    assert result["success"]
    assert result["tool_calls"] == 1
    messages = backend.requests[1].payload["messages"]
    assert messages[-2]["content"] == action()
    assert "999" not in json.dumps(messages)
