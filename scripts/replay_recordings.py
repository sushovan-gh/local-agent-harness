"""Replay committed pilot recordings and published benchmark runs without Ollama."""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_harness.agents import RunConfig  # noqa: E402
from agent_harness.benchmark import plan  # noqa: E402
from agent_harness.cli import main  # noqa: E402
from agent_harness.config import load_suites  # noqa: E402
from agent_harness.metrics import reliability, summarize  # noqa: E402
from agent_harness.report import write_csv  # noqa: E402
from agent_harness.runner import read_source, run  # noqa: E402


def replay_published() -> int:
    """Verify every published episode and the aggregate CSV files derived from it."""
    episodes = []
    with tempfile.TemporaryDirectory(prefix="harness-full-replay-") as temp:
        tmp = Path(temp)
        for item in plan(ROOT / "benchmarks" / "full.yaml"):
            source = ROOT / "results" / "runs" / item.name
            if not (source / "manifest.json").is_file():
                print(f"Missing published run: {item.name}", file=sys.stderr)
                return 1
            manifest = read_source(source)["manifest"]
            if not manifest.get("complete"):
                print(f"Incomplete published run: {item.name}", file=sys.stderr)
                return 1
            recorded_config = RunConfig.model_validate(manifest["config"])
            if recorded_config != item.config:
                print(f"Run settings differ from benchmark: {item.name}", file=sys.stderr)
                return 1
            rows = run(
                item.suites,
                item.config,
                tmp / item.name,
                mode="replay",
                source=source,
                task_ids=item.tasks,
                limit=item.limit,
                label=item.name.split("__", 1)[0],
            )
            if len(rows) != item.episodes:
                print(f"Episode count differs: {item.name}", file=sys.stderr)
                return 1
            episodes.extend(rows)

        per_task, repeats = reliability(episodes)
        tables = {
            "summary.csv": summarize(episodes),
            "summary_by_suite.csv": summarize(episodes, by_suite=True),
            "reliability_tasks.csv": per_task,
            "reliability.csv": repeats,
        }
        for name, rows in tables.items():
            generated = tmp / name
            write_csv(generated, rows)
            if generated.read_bytes() != (ROOT / "results" / name).read_bytes():
                print(f"Published results/{name} differs from replayed episodes", file=sys.stderr)
                return 1
    print(f"Replayed {len(episodes)} published benchmark episodes; aggregate CSVs match.")
    return 0


def replay_all(published: bool = False, quiet: bool = False) -> int:
    """Replay bundled suites referenced by each cassette into temporary directories."""
    recordings = sorted((ROOT / "fixtures" / "recordings").glob("*.json"))
    if not recordings:
        print("No recorded runs found in fixtures/recordings/.", file=sys.stderr)
        return 1
    available = {
        suite.name: path
        for path in sorted((ROOT / "suites").glob("*.yaml"))
        for suite in load_suites([path])
    }
    with tempfile.TemporaryDirectory(prefix="harness-replay-") as temp:
        for i, recording in enumerate(recordings):
            names = list(read_source(recording)["manifest"]["suites"])
            suites = [str(available[name]) for name in names]
            output = (
                contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
            )
            with output:
                code = main(
                    [
                        "run",
                        *suites,
                        "--mode",
                        "replay",
                        "--recording",
                        str(recording),
                        "--output",
                        str(Path(temp) / str(i)),
                        "--no-report",
                    ]
                )
            if code:
                return code
    if published:
        return replay_published()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published",
        action="store_true",
        help="also replay results/runs and verify the published aggregate CSVs",
    )
    args = parser.parse_args()
    raise SystemExit(replay_all(published=args.published, quiet=args.published))
