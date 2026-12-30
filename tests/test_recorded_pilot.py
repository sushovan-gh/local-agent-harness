"""Replay real pilot recordings under the offline test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_harness.agents import RunConfig
from agent_harness.config import load_suites
from agent_harness.runner import comparable, read_source, run

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = sorted((ROOT / "fixtures" / "recordings").glob("*.json"))


def test_recordings_exist() -> None:
    """Prevent CI from silently skipping the recorded pilot if fixtures disappear."""
    assert len(RECORDINGS) >= 8


@pytest.mark.parametrize("recording", RECORDINGS, ids=lambda p: p.stem)
def test_recorded_pilot_replays(recording: Path, tmp_path: Path) -> None:
    """Reproduce recorded answers, tool traces and scores without contacting Ollama."""
    data = read_source(recording)
    manifest = data["manifest"]
    suites = [s for s in load_suites([ROOT / "suites"]) if s.name in manifest["suites"]]
    episodes = run(
        suites,
        RunConfig.model_validate(manifest["config"]),
        tmp_path / "replay",
        mode="replay",
        source=recording,
        task_ids=manifest["selection"],
        label=manifest["label"],
    )
    assert [comparable(e) for e in episodes] == [
        data["episodes"][f"{e['suite']}__{e['task_id']}__{e['trial']:03d}"]["expected"]
        for e in episodes
    ]
