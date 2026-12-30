"""End-to-end tests for recording, replay, caching, CLI and reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_harness.adapters import import_ontology, import_structured
from agent_harness.agents import RunConfig
from agent_harness.backends import BACKENDS, ReplayError, Response
from agent_harness.cli import main
from agent_harness.config import save_suite
from agent_harness.metrics import percentile, reliability
from agent_harness.runner import comparable, export_recording, load_episodes, run


def test_record_replay_and_repeat_independence(tmp_path: Path, fake: Any, make_suite: Any) -> None:
    """Repeated trials make independent calls and replay the exact saved samples."""
    suite = make_suite()
    backend = fake(["3", "I don't know", "4"])
    config = RunConfig(repeats=3, temperature=0.7)
    original = tmp_path / "original"
    first = run([suite], config, original, backend=backend)
    assert len(backend.requests) == 3
    assert [e["seed"] for e in first] == [42, 43, 44]

    cassette = tmp_path / "cassette.json"
    export_recording(original, cassette)
    second = run([suite], config, tmp_path / "replay", mode="replay", source=cassette)
    third = run([suite], config, tmp_path / "again", mode="replay", source=original)
    assert [comparable(e) for e in first] == [comparable(e) for e in second]
    assert first == third

    per_task, overall = reliability(first)
    assert per_task[0]["flaky"] is True
    assert per_task[0]["distinct_outputs"] == 3
    assert overall[0]["flaky_tasks"] == 1


def test_replay_fails_closed(tmp_path: Path, fake: Any, make_suite: Any) -> None:
    """Changed suites or corrupted recordings never trigger a live fallback."""
    suite = make_suite()
    config = RunConfig()
    original = tmp_path / "original"
    run([suite], config, original, backend=fake(["3"]))
    cassette = tmp_path / "cassette.json"
    export_recording(original, cassette)

    changed = make_suite(prompt="A different question")
    backend = fake(["3"])
    with pytest.raises(ReplayError):
        run(
            [changed], config, tmp_path / "changed", mode="replay", source=cassette, backend=backend
        )

    data = json.loads(cassette.read_text())
    entry = next(iter(data["episodes"].values()))
    entry["calls"][0]["request"]["payload"]["model"] = "different"
    cassette.write_text(json.dumps(data))
    with pytest.raises(ReplayError):
        run([suite], config, tmp_path / "corrupt", mode="replay", source=cassette, backend=backend)
    assert backend.requests == []


def test_cache_is_scoped_to_trial(tmp_path: Path, fake: Any, make_suite: Any) -> None:
    """Cache hits reuse a trial, while additional trials still generate samples."""
    suite = make_suite()
    cache = tmp_path / "cache"
    backend = fake(["3", "3"])
    run([suite], RunConfig(), tmp_path / "a", mode="cache", cache_dir=cache, backend=backend)
    cached = run(
        [suite], RunConfig(), tmp_path / "b", mode="cache", cache_dir=cache, backend=backend
    )
    assert len(backend.requests) == 1
    assert cached[0]["cache_hits"] == 1
    # Changing the configuration changes the cache scope.
    config = RunConfig(repeats=2)
    more = fake(["3", "3"])
    run([suite], config, tmp_path / "c", mode="cache", cache_dir=cache, backend=more)
    assert len(more.requests) == 2


def test_cache_does_not_store_errors(tmp_path: Path, fake: Any, make_suite: Any) -> None:
    """A transient error remains retryable on a later cached run."""
    suite = make_suite()
    config = RunConfig(retries=0)
    cache = tmp_path / "cache"
    first = run(
        [suite],
        config,
        tmp_path / "a",
        mode="cache",
        cache_dir=cache,
        backend=fake([Response(data={}, error="offline")]),
    )
    assert first[0]["status"] == "model_error"
    second = run(
        [suite], config, tmp_path / "b", mode="cache", cache_dir=cache, backend=fake(["3"])
    )
    assert second[0]["success"]


def test_resume_and_no_overwrite(tmp_path: Path, fake: Any, make_suite: Any) -> None:
    """Completed checkpoints survive interruption and existing runs are protected."""
    suite = make_suite()
    config = RunConfig(repeats=2)
    output = tmp_path / "run"
    with pytest.raises(AssertionError):
        run([suite], config, output, backend=fake(["3"]))
    assert len(load_episodes(output)) == 1
    assert not json.loads((output / "manifest.json").read_text())["complete"]
    with pytest.raises(ValueError, match="already contains"):
        run([suite], config, output, backend=fake([]))
    remaining = fake(["3"])
    result = run([suite], config, output, backend=remaining, resume=True)
    assert len(result) == 2
    assert len(remaining.requests) == 1


def test_cli_run_report_replay(
    tmp_path: Path,
    root: Path,
    fake: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Drive the public CLI across recording, reporting and offline replay."""
    backend = fake(["14", "B12"])
    monkeypatch.setitem(BACKENDS, "ollama", lambda url, timeout: backend)
    output = tmp_path / "run"
    suite = str(root / "suites" / "tool_use.yaml")
    assert (
        main(
            [
                "run",
                suite,
                "--model",
                "test-model",
                "--agent",
                "single",
                "--limit",
                "2",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = output / "report"
    with (report / "tasks.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(row["success"] == "True" for row in rows)
    assert (report / "overview.png").read_bytes().startswith(b"\x89PNG")
    assert (report / "success_by_suite.png").exists()

    cassette = tmp_path / "recording.json"
    assert main(["export", str(output), str(cassette)]) == 0

    def no_backend(*args: Any) -> Any:
        """Ensure replay does not even construct a live backend."""
        raise AssertionError("replay constructed a backend")

    monkeypatch.setitem(BACKENDS, "ollama", no_backend)
    repeated = tmp_path / "replay"
    assert (
        main(
            [
                "run",
                suite,
                "--mode",
                "replay",
                "--recording",
                str(cassette),
                "--output",
                str(repeated),
                "--no-report",
                "--fail-under",
                "1",
            ]
        )
        == 0
    )
    assert main(["report", str(output), "--output", str(tmp_path / "combined")]) == 0
    capsys.readouterr()


def test_benchmark_cli(
    tmp_path: Path,
    root: Path,
    fake: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run a small benchmark matrix and generate reliability artifacts."""
    backend = fake(["14", "13", "B12", "B12"])
    monkeypatch.setitem(BACKENDS, "ollama", lambda url, timeout: backend)
    group = {
        "name": "repeat",
        "models": ["test-model"],
        "agents": ["single"],
        "suites": [str(root / "suites" / "tool_use.yaml")],
        "limit": 2,
        "repeats": 2,
    }
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump({"groups": [group]}))
    output = tmp_path / "out"
    assert main(["benchmark", str(path), "--dry-run"]) == 0
    assert not backend.requests
    assert main(["benchmark", str(path), "--output", str(output)]) == 0
    assert (output / "report" / "reliability.png").exists()
    assert main(["benchmark", str(path), "--output", str(output), "--resume"]) == 0


def test_bundled_benchmark(root: Path) -> None:
    """The planned CPU benchmark expands to the documented number of episodes."""
    from agent_harness.benchmark import plan

    assert sum(item.episodes for item in plan(root / "benchmarks" / "full.yaml")) == 150


def test_ontology_adapter(tmp_path: Path) -> None:
    """Import ontology questions without exposing gold evidence or answers."""
    generated = tmp_path / "data" / "generated"
    generated.mkdir(parents=True)
    docs = [{"doc_id": "doc_001", "text": "Mira works for Acme."}]
    questions = [
        {
            "question_id": "q1",
            "question": "Where does Mira work?",
            "answer": "Acme",
            "answerable": True,
            "evidence_doc_ids": ["doc_001"],
        },
        {
            "question_id": "q2",
            "question": "Where does Leo work?",
            "answer": None,
            "answerable": False,
            "evidence_doc_ids": [],
        },
    ]
    (generated / "documents.jsonl").write_text("\n".join(map(json.dumps, docs)))
    (generated / "questions.jsonl").write_text("\n".join(map(json.dumps, questions)))
    suite = import_ontology(tmp_path)
    assert len(suite.tasks) == 2
    assert suite.tasks[0].fixtures.docs == {"doc_001": "Mira works for Acme."}
    assert "Acme" not in suite.tasks[0].input
    assert suite.tasks[1].scorers[0].expected is True
    save_suite(suite, tmp_path / "out.yaml")


def test_structured_adapter(tmp_path: Path) -> None:
    """Convert a minimal external project with the structured-output-bench data interface."""
    package = tmp_path / "src" / "sobench"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "cases.py").write_text(
        "from types import SimpleNamespace\n"
        "ALL_CASES = [\n"
        " SimpleNamespace(id='e1', kind='extraction', category='flat', text='One', "
        "expected={'n': 1}, schema='N'),\n"
        " SimpleNamespace(id='t1', kind='tool', category='tool', text='Do nothing', "
        "expected={'tool_calls': []}, schema=None),\n"
        "]\n"
    )
    (package / "extraction_schemas.py").write_text(
        'SCHEMAS = {"N": {"type": "object", "properties": {"n": {"type": "integer"}}}}\n'
    )
    (package / "tools.py").write_text(
        "def tool_param_schemas():\n"
        "    return {'lookup': {'type': 'object', 'properties': {}}}\n"
        "TOOL_DESCRIPTIONS = {'lookup': 'Look up a value.'}\n"
    )
    (package / "schema_utils.py").write_text("def model_schema(model):\n    return model\n")
    try:
        suite = import_structured(tmp_path)
        assert [t.selection_only for t in suite.tasks] == [False, True]
        assert suite.tasks[0].output_schema is not None
    finally:
        import sys

        for name in list(sys.modules):
            if name == "sobench" or name.startswith("sobench."):
                del sys.modules[name]


def test_percentiles() -> None:
    """Nearest-rank percentiles handle empty and small collections."""
    assert percentile([], 0.95) == 0
    assert percentile([4], 0.5) == 4
    assert percentile(list(range(1, 21)), 0.95) == 19
