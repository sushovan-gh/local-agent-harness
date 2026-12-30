"""Keep the published benchmark, its reports and the failure review consistent."""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from agent_harness.backends import ReplayError

ROOT = Path(__file__).resolve().parents[1]


def load_replay() -> Any:
    """Load the offline replay script without requiring it to be a package."""
    spec = importlib.util.spec_from_file_location(
        "replay_recordings", ROOT / "scripts" / "replay_recordings.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def published_copy(tmp_path: Path) -> Any:
    """Copy only published inputs so each test can damage one artifact safely."""
    module = load_replay()
    for name in ("benchmarks", "suites", "results/runs"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns(".cache"))
    for path in (ROOT / "results").glob("*.csv"):
        shutil.copy2(path, tmp_path / "results" / path.name)
    module.ROOT = tmp_path
    return module


def test_published_results_replay(capsys: pytest.CaptureFixture[str]) -> None:
    """Reproduce all published episodes and their aggregated CSV reports."""
    assert load_replay().replay_published() == 0
    assert "Replayed 150 published benchmark episodes" in capsys.readouterr().out


def test_published_replay_detects_changed_summary(published_copy: Any) -> None:
    """A report table that disagrees with saved episodes must fail verification."""
    path = published_copy.ROOT / "results" / "summary.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert published_copy.replay_published() == 1


def test_published_replay_detects_changed_episode(published_copy: Any) -> None:
    """A changed saved outcome must not pass as the recorded result."""
    path = next((published_copy.ROOT / "results" / "runs").glob("*/episodes/*.json"))
    episode = json.loads(path.read_text(encoding="utf-8"))
    episode["success"] = not episode["success"]
    path.write_text(json.dumps(episode), encoding="utf-8")
    with pytest.raises(ReplayError):
        published_copy.replay_published()


def test_failure_review_covers_every_failed_episode() -> None:
    """Every failed episode has exactly one review entry, and passes have none."""
    failed = set()
    for path in (ROOT / "results" / "runs").glob("*/episodes/*.json"):
        if not json.loads(path.read_text(encoding="utf-8"))["success"]:
            failed.add(str(path.relative_to(ROOT / "results")))
    with (ROOT / "results" / "failure_review.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    reviewed = [row["episode"] for row in rows]
    assert len(reviewed) == len(set(reviewed))
    assert set(reviewed) == failed
