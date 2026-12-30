"""Verify the full-benchmark launcher, including failure handling and resumption."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import yaml

from agent_harness.backends import Request, Response
from agent_harness.config import Suite, save_suite


def load_launcher(root: Path) -> Any:
    """Load the executable script as a module."""
    spec = importlib.util.spec_from_file_location(
        "run_benchmark", root / "scripts" / "run_benchmark.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_stops_and_resumes(
    tmp_path: Path,
    root: Path,
    make_suite: Any,
    monkeypatch: Any,
    capsys: Any,
) -> None:
    """A server failure stops without completion, and restarting reuses finished work."""
    launcher = load_launcher(root)
    suite: Suite = make_suite()
    second = suite.tasks[0].model_copy(update={"id": "second"})
    suite = suite.model_copy(update={"tasks": [suite.tasks[0], second]})
    save_suite(suite, tmp_path / "suite.yaml")
    benchmark = tmp_path / "bench.yaml"
    benchmark.write_text(
        yaml.safe_dump(
            {
                "defaults": {"retries": 0},
                "groups": [
                    {
                        "name": "main",
                        "models": ["test"],
                        "agents": ["react"],
                        "suites": [str(tmp_path / "suite.yaml")],
                    }
                ],
            }
        )
    )

    calls: list[int] = []
    state = {"fail": True}

    class Backend:
        """Return a tool call followed by an answer, failing once during the second episode."""

        def __init__(self, url: str, timeout: float) -> None:
            """Accept the same constructor arguments as the real backend."""

        def call(self, request: Request) -> Response:
            """Simulate an outage after the second episode's first call."""
            calls.append(1)
            if state["fail"] and len(calls) == 4:
                return Response(data={}, error="server unavailable")
            messages = request.payload["messages"]
            content = (
                "3" if len(messages) > 2 else '{"tool":"kv_get","arguments":{"key":"price.apple"}}'
            )
            return Response(
                data={
                    "message": {"content": content},
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                },
                latency_s=1,
            )

        def close(self) -> None:
            """Nothing to close in the test backend."""

    monkeypatch.setattr(launcher, "OllamaBackend", Backend)
    results = tmp_path / "results"
    args = [
        "--benchmark",
        str(benchmark),
        "--runs",
        str(results / "runs"),
        "--results",
        str(results),
    ]
    assert launcher.main(args) == 1
    assert "ALL HARNESS RUNS COMPLETE" not in capsys.readouterr().out
    assert not (results / "summary.csv").exists()
    assert len(list((results / "runs").glob("*/episodes/*.json"))) == 1

    state["fail"] = False
    assert launcher.main(args) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "ALL HARNESS RUNS COMPLETE"
    # Only the previously failed call is repeated; the cached tool action is reused.
    assert len(calls) == 5
    assert (results / "tasks.csv").is_file()
    assert (results / "overview.png").is_file()

    assert launcher.main(args) == 0
    assert len(calls) == 5
