"""Run the full benchmark with caching and publish reports only after verification.

Launch through scripts/run_benchmark.sh, which holds the machine-wide benchmark
lock so concurrent timed runs do not distort latency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_harness.backends import OllamaBackend, Request, Response  # noqa: E402
from agent_harness.benchmark import plan  # noqa: E402
from agent_harness.report import make_report  # noqa: E402
from agent_harness.runner import load_episodes, run  # noqa: E402

REPORT_FILES = (
    "tasks.csv",
    "summary.csv",
    "summary_by_suite.csv",
    "reliability_tasks.csv",
    "reliability.csv",
    "summary.json",
    "report.md",
    "overview.png",
    "success_by_suite.png",
)


def log(message: str) -> None:
    """Write flushed, timestamped progress for unattended monitoring."""
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


class MonitoredBackend:
    """Stop the benchmark when the model server fails repeatedly.

    An outage should not fill the saved results with failed episodes that a
    restart would then skip.
    """

    def __init__(self, url: str, timeout: float) -> None:
        """Create the local backend; no request is sent yet."""
        self.inner = OllamaBackend(url, timeout)

    def call(self, request: Request) -> Response:
        """Forward a request to Ollama."""
        response = self.inner.call(request)
        if response.error:
            log(f"model error: {response.error}")
        return response

    def close(self) -> None:
        """Release HTTP connections."""
        self.inner.close()


def main(argv: list[str] | None = None) -> int:
    """Run or resume all episodes, verify completeness, and write final reports."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, default=ROOT / "benchmarks" / "full.yaml")
    p.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--timeout", type=float, default=300.0)
    args = p.parse_args(argv)

    backend: MonitoredBackend | None = None
    try:
        runs = plan(args.benchmark)
        expected = sum(item.episodes for item in runs)
        log(f"starting benchmark; expected {expected} episodes")
        backend = MonitoredBackend(args.ollama_url, args.timeout)
        completed = 0
        for item in runs:
            output = args.runs / item.name
            saved = len(load_episodes(output))
            completed += saved
            log(f"=== {item.name}: {item.episodes} episodes, {saved} already saved ===")

            def progress(message: str) -> None:
                """Attach overall progress to each newly saved episode."""
                nonlocal completed
                completed += 1
                log(f"total [{completed}/{expected}] {message}")

            run(
                item.suites,
                item.config,
                output,
                mode="cache",
                backend=backend,
                # Keep this benchmark's cache separate from every other run.
                cache_dir=args.runs / ".cache" / item.name,
                task_ids=item.tasks,
                limit=item.limit,
                resume=True,
                stop_on_model_error=True,
                label=item.name.split("__", 1)[0],
                progress=progress,
            )

        episodes: list[dict[str, Any]] = []
        for item in runs:
            output = args.runs / item.name
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            rows = load_episodes(output)
            if not manifest.get("complete") or len(rows) != item.episodes:
                raise RuntimeError(f"incomplete run: {item.name}")
            episodes.extend(rows)
        if len(episodes) != expected:
            raise RuntimeError(f"expected {expected} episodes, found {len(episodes)}")

        args.results.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".report-", dir=args.results) as temp:
            staging = Path(temp)
            log("generating reports\n" + make_report(args.runs, staging))
            required = list(REPORT_FILES)
            if any(item.config.repeats > 1 for item in runs):
                required.append("reliability.png")
            for name in required:
                path = staging / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"missing report file: {name}")
            for name in required:
                os.replace(staging / name, args.results / name)
        backend.close()
        backend = None
        print("ALL HARNESS RUNS COMPLETE", flush=True)
        return 0
    except BaseException:
        traceback.print_exc()
        log("BENCHMARK FAILED; restart the same command to resume")
        return 1
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
