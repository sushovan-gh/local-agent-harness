"""Command-line interface built on the standard library."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agent_harness import __version__
from agent_harness.adapters import import_ontology, import_structured
from agent_harness.agents import AGENTS, RunConfig
from agent_harness.backends import Backend, create_backend
from agent_harness.benchmark import output_name, plan
from agent_harness.config import load_suites, save_suite
from agent_harness.report import make_report
from agent_harness.runner import export_recording, read_source, run


def positive(value: str) -> int:
    """Parse a positive integer argument."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parser() -> argparse.ArgumentParser:
    """Declare commands and options in one place."""
    p = argparse.ArgumentParser(
        prog="harness", description="Local evaluation harness for LLM agents."
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="validate suites and list their tasks")
    validate.add_argument("suites", nargs="+", type=Path)

    r = sub.add_parser("run", help="run, cache or replay one or more suites")
    r.add_argument("suites", nargs="+", type=Path)
    r.add_argument("--model")
    r.add_argument("--agent", choices=sorted(AGENTS))
    r.add_argument("--temperature", type=float)
    r.add_argument("--seed", type=int)
    r.add_argument("--seed-mode", choices=["fixed", "increment"])
    r.add_argument("--repeats", type=positive)
    r.add_argument("--retries", type=int)
    r.add_argument("--judge-model", help="enable local LLM judging with this model")
    r.add_argument("--embed-model")
    r.add_argument(
        "--task", action="append", dest="tasks", help="task ID or suite/task; repeatable"
    )
    r.add_argument("--limit", type=positive, help="maximum tasks per suite")
    r.add_argument("--mode", choices=["record", "cache", "replay"], default="record")
    r.add_argument("--recording", type=Path, help="cassette or run directory to replay")
    r.add_argument("--cache-dir", type=Path, default=Path(".cache/harness"))
    r.add_argument("--output", type=Path)
    r.add_argument("--label", default="")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--fail-under", type=float, help="exit with status 1 if success rate is lower")

    b = sub.add_parser("benchmark", help="run a benchmark matrix defined in YAML")
    b.add_argument("file", type=Path)
    b.add_argument("--output", type=Path, default=Path("results/fresh/benchmark"))
    b.add_argument("--resume", action="store_true")
    b.add_argument("--dry-run", action="store_true", help="show runs and episode counts only")
    b.add_argument("--group", action="append", help="run only named benchmark groups")

    for command in (r, b):
        command.add_argument("--backend", default="ollama")
        command.add_argument("--ollama-url", default="http://127.0.0.1:11434")
        command.add_argument("--timeout", type=float, default=300.0)

    rep = sub.add_parser("report", help="generate CSV, Markdown and PNG reports")
    rep.add_argument("input", nargs="?", type=Path, default=Path("results"))
    rep.add_argument("--output", type=Path)

    export = sub.add_parser("export", help="export a completed run as a replay cassette")
    export.add_argument("run", type=Path)
    export.add_argument("output", type=Path)

    imp = sub.add_parser("import", help="convert data from an existing project into a suite")
    imp.add_argument("project", choices=["structured-output-bench", "ontology-graph-rag"])
    imp.add_argument("root", type=Path)
    imp.add_argument("--output", type=Path, required=True)
    imp.add_argument("--limit", type=positive)
    imp.add_argument("--heldout", action="store_true")
    imp.add_argument("--documents", type=Path)
    imp.add_argument("--questions", type=Path)
    return p


@contextmanager
def backend_for(args: argparse.Namespace, enabled: bool = True) -> Iterator[Backend | None]:
    """Create a backend lazily and close it even if execution is interrupted."""
    backend = create_backend(args.backend, args.ollama_url, args.timeout) if enabled else None
    try:
        yield backend
    finally:
        close = getattr(backend, "close", None)
        if close is not None:
            close()


def progress(message: str) -> None:
    """Flush progress so redirected logs show the current state of long CPU runs."""
    print(message, flush=True)


def command_run(args: argparse.Namespace) -> int:
    """Resolve run settings, restoring recorded settings during replay."""
    suites = load_suites(args.suites)
    values: dict[str, Any] = {}
    recorded_manifest: dict[str, Any] = {}
    if args.mode == "replay":
        if args.recording is None:
            raise ValueError("--mode replay requires --recording")
        recorded_manifest = read_source(args.recording)["manifest"]
        values.update(recorded_manifest["config"])
    elif args.recording is not None:
        raise ValueError("--recording is only valid with --mode replay")

    options = {
        "model": args.model,
        "agent": args.agent,
        "temperature": args.temperature,
        "seed": args.seed,
        "seed_mode": args.seed_mode,
        "repeats": args.repeats,
        "retries": args.retries,
        "judge_model": args.judge_model,
        "embed_model": args.embed_model,
    }
    values.update({k: v for k, v in options.items() if v is not None})
    config = RunConfig.model_validate(values)

    tasks, limit = args.tasks, args.limit
    if args.mode == "replay" and tasks is None and limit is None:
        selection = recorded_manifest["selection"]
        available = [f"{s.name}/{t.id}" for s in suites for t in s.tasks]
        if selection != available:
            tasks = selection

    output = args.output or Path("results") / "fresh" / (
        output_name(suites, config) + ("-replay" if args.mode == "replay" else "")
    )
    backend_name = args.backend
    if args.mode == "replay" and backend_name == "ollama":
        backend_name = recorded_manifest.get("backend", "ollama")
    label = args.label
    if args.mode == "replay" and not label:
        label = recorded_manifest.get("label", "")

    with backend_for(args, enabled=args.mode != "replay") as backend:
        episodes = run(
            suites,
            config,
            output,
            mode=args.mode,
            backend=backend,
            backend_name=backend_name,
            source=args.recording,
            cache_dir=args.cache_dir,
            task_ids=tasks,
            limit=limit,
            resume=args.resume,
            label=label,
            progress=progress,
        )
    if not args.no_report:
        print(make_report(output, output / "report"))
    print(f"Results: {output}")
    if args.fail_under is not None:
        rate = sum(e["success"] for e in episodes) / len(episodes)
        if rate < args.fail_under:
            print(f"Success rate {rate:.1%} is below {args.fail_under:.1%}", file=sys.stderr)
            return 1
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    """Execute selected benchmark groups and produce one combined report."""
    runs = plan(args.file)
    if args.group:
        spec_groups = set(args.group)
        from agent_harness.config import read_yaml

        known = {g["name"] for g in read_yaml(args.file)["groups"]}
        if spec_groups - known:
            raise ValueError(f"unknown benchmark groups: {sorted(spec_groups - known)}")
        runs = [r for r in runs if r.name.split("__", 1)[0] in spec_groups]
    if args.dry_run:
        for item in runs:
            print(f"{item.name}: {item.episodes} episodes")
        print(f"Total: {sum(r.episodes for r in runs)} episodes")
        return 0
    with backend_for(args) as backend:
        for item in runs:
            progress(f"=== {item.name} ===")
            run(
                item.suites,
                item.config,
                args.output / item.name,
                mode="record",
                backend=backend,
                backend_name=args.backend,
                task_ids=item.tasks,
                limit=item.limit,
                resume=args.resume,
                label=item.name.split("__", 1)[0],
                progress=progress,
            )
    print(make_report(args.output, args.output / "report"))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch a command and turn configuration or replay errors into concise failures."""
    args = parser().parse_args(argv)
    try:
        if args.command == "validate":
            for suite in load_suites(args.suites):
                print(f"{suite.name}: {len(suite.tasks)} tasks")
                for task in suite.tasks:
                    print(f"  {task.id}")
            return 0
        if args.command == "run":
            return command_run(args)
        if args.command == "benchmark":
            return command_benchmark(args)
        if args.command == "report":
            output = args.output or args.input / "report"
            print(make_report(args.input, output), end="")
            return 0
        if args.command == "export":
            export_recording(args.run, args.output)
            print(f"Recording: {args.output}")
            return 0
        if args.command == "import":
            if args.project == "structured-output-bench":
                suite = import_structured(args.root, args.limit)
            else:
                suite = import_ontology(
                    args.root, args.limit, args.heldout, args.documents, args.questions
                )
            save_suite(suite, args.output)
            print(
                json.dumps(
                    {"suite": suite.name, "tasks": len(suite.tasks), "output": str(args.output)}
                )
            )
            return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Completed episodes are saved; rerun with --resume.", file=sys.stderr)
        return 130
    return 2
