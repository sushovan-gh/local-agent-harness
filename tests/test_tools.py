"""Check sandbox boundaries, tool behavior and execution limits."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from agent_harness.config import Task, load_suites, save_suite
from agent_harness.recording import EpisodeSession
from agent_harness.tools import ToolRuntime, calculate, describe, register_tool


def task(**kwargs) -> Task:  # type: ignore[no-untyped-def]
    """Create a task exposing all non-semantic tools."""
    data = {
        "id": "t",
        "prompt": "Use tools.",
        "tools": ["calculator", "kv_get", "list_files", "read_file", "write_file", "search_docs"],
        "fixtures": {
            "files": {"a.txt": "hello"},
            "kv": {"x": 2},
            "docs": {"d2": "red apples", "d1": "red apples", "d3": "blue cars"},
        },
        "scorers": [{"kind": "contains", "expected": ["ok"]}],
    }
    data.update(kwargs)
    return Task.model_validate(data)


def test_bundled_suites(root: Path, tmp_path: Path) -> None:
    """Bundled suites load and survive conversion to standalone YAML."""
    suites = load_suites([root / "suites"])
    assert {s.name: len(s.tasks) for s in suites} == {
        "tool_use": 4,
        "planning": 4,
        "structured_output": 4,
        "refusal": 4,
    }
    for suite in suites:
        path = tmp_path / f"{suite.name}.yaml"
        save_suite(suite, path)
        assert load_suites([path])[0] == suite


@pytest.mark.parametrize(
    "content",
    [
        "name: x\nname: y\ntasks: []\n",
        "name: x\ntasks:\n  - id: a\n    prompt: hi\n    tools: [shell]\n    scorers: [{kind: refusal}]\n",
        "name: x\ntasks:\n  - id: a\n    prompt: hi\n    scorers: [{kind: exact}]\n",
    ],
)
def test_invalid_suites(tmp_path: Path, content: str) -> None:
    """Reject ambiguous or incomplete task definitions before execution."""
    path = tmp_path / "s.yaml"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_suites([path])


def test_calculator() -> None:
    """Allow arithmetic and reject code execution and excessive computation."""
    assert calculate("(3 + 5) * 2 / 4") == 4
    assert calculate("-2 ** 2") == -4
    for expression in ["__import__('os').system('id')", "2 ** 1000", "'a' * 3"]:
        with pytest.raises(ValueError):
            calculate(expression)


def test_files_are_isolated(tmp_path: Path) -> None:
    """Writes disappear after an episode and traversal cannot reach outside files."""
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    with ToolRuntime(task()) as runtime:
        root = runtime.root
        assert runtime.execute("read_file", {"path": "a.txt"}).output == "hello"
        assert runtime.execute("write_file", {"path": "sub/b.txt", "content": "new"}).status == "ok"
        assert runtime.snapshot()["sub/b.txt"] == "new"
        for path in ["../secret.txt", str(outside)]:
            assert runtime.execute("read_file", {"path": path}).status == "error"
        (root / "link").symlink_to(outside)
        assert runtime.execute("read_file", {"path": "link"}).status == "error"
    assert not root.exists()
    assert outside.read_text() == "secret"


def test_lookup_search_and_validation() -> None:
    """Return stable search order and distinguish invalid calls from missing data."""
    with ToolRuntime(task()) as runtime:
        assert '"found":false' in runtime.execute("kv_get", {"key": "missing"}).output
        first = runtime.execute("search_docs", {"query": "red apples"})
        assert first.output.index('"d1"') < first.output.index('"d2"')
        assert "d3" not in first.output
        assert runtime.execute("kv_get", {"wrong": 1}).status == "invalid"
        assert runtime.execute("unknown", {}).status == "invalid"
        assert runtime.execute("calculator", '{"expression":"2+2"}').output == "4"


def test_disabled_tool_and_limit() -> None:
    """Enforce task permissions and count invalid attempts against the call budget."""
    with ToolRuntime(task(tools=["kv_get"], limits={"max_tool_calls": 2})) as runtime:
        assert runtime.execute("write_file", {"path": "a", "content": "b"}).status == "invalid"
        assert runtime.execute("kv_get", {"key": "x"}).status == "ok"
        assert runtime.execute("kv_get", {"key": "x"}).status == "limit"


def slow_tool(runtime: ToolRuntime) -> str:
    """Simulate a tool that never returns within its budget."""
    time.sleep(10)
    return "late"


def test_timeout() -> None:
    """A timed-out tool is terminated and reported to the agent."""
    from agent_harness import config, tools

    register_tool("test_slow", describe("Slow test tool.", {}), slow_tool)
    try:
        with ToolRuntime(task(tools=["test_slow"], limits={"tool_timeout_s": 0.1})) as runtime:
            start = time.monotonic()
            event = runtime.execute("test_slow", {})
            assert event.status == "timeout"
            assert time.monotonic() - start < 3
    finally:
        tools.DEFINITIONS.pop("test_slow")
        tools.EXTENSIONS.pop("test_slow")
        config.BUILTIN_TOOLS.remove("test_slow")


def test_semantic_search_replays(fake) -> None:  # type: ignore[no-untyped-def]
    """Embedding requests are recorded and replayed like chat requests."""
    backend = fake(
        [
            {"embeddings": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]},
            {"embeddings": [[0.0, 1.0]]},
        ]
    )
    t = task(tools=["semantic_search"])
    session = EpisodeSession("record", backend)
    with ToolRuntime(t, session) as runtime:
        first = runtime.execute("semantic_search", {"query": "cars"})
    replay = EpisodeSession("replay", recorded=session.calls)
    with ToolRuntime(t, runtime.session) as runtime:
        runtime.session = replay
        second = runtime.execute("semantic_search", {"query": "cars"})
    replay.finish()
    assert first == second
    assert first.output.startswith('[{"id":"d3"')

    # A replay mismatch must propagate rather than becoming a tool error.
    from agent_harness.backends import ReplayError

    with ToolRuntime(t, EpisodeSession("replay")) as runtime:
        with pytest.raises(ReplayError):
            runtime.execute("semantic_search", {"query": "cars"})
