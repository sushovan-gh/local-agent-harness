"""Sequential episode execution with checkpoints and strict replay verification."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent_harness.agents import AGENTS, AgentResult, Context, ModelFailure, RunConfig
from agent_harness.backends import Backend, ReplayError
from agent_harness.config import Suite, Task, canonical
from agent_harness.recording import EpisodeSession, Mode, write_json
from agent_harness.scorers import is_refusal, score_episode, tool_accuracy
from agent_harness.tools import ToolRuntime, events_as_dicts


def episode_key(suite: str, task: str, trial: int) -> str:
    """Create a stable, filesystem-safe identifier for one trial."""
    return f"{suite}__{task}__{trial:03d}"


def identity(manifest: dict[str, Any]) -> dict[str, Any]:
    """Extract settings that must agree when resuming or replaying a run."""
    return {
        key: manifest.get(key) for key in ("version", "backend", "config", "suites", "selection")
    }


def read_source(source: Path) -> dict[str, Any]:
    """Read either an exported cassette or a completed or partial run directory."""
    if source.is_dir():
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        episodes = {}
        for path in sorted((source / "episodes").glob("*.json")):
            episode = json.loads(path.read_text(encoding="utf-8"))
            episodes[path.stem] = {
                "calls": episode["recording"],
                "expected": comparable(episode),
            }
        return {"manifest": manifest, "episodes": episodes}
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "manifest" not in data or "episodes" not in data:
        raise ValueError(f"{source}: not a recording cassette")
    return data


def comparable(episode: dict[str, Any]) -> dict[str, Any]:
    """Select deterministic results for exact replay comparison."""
    return {k: v for k, v in episode.items() if k not in {"recording", "cache_hits"}}


def load_episodes(directory: Path) -> list[dict[str, Any]]:
    """Load saved episodes in a stable order."""
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((directory / "episodes").glob("*.json"))
    ]


def run_episode(
    suite: str,
    task: Task,
    trial: int,
    config: RunConfig,
    session: EpisodeSession,
    backend_name: str = "ollama",
    label: str = "",
) -> dict[str, Any]:
    """Run and score one isolated episode; task failures become recorded results."""
    if config.agent not in AGENTS:
        raise ValueError(f"unknown agent {config.agent!r}; available: {', '.join(AGENTS)}")
    with ToolRuntime(task, session, config.embed_model) as runtime:
        ctx = Context(task, config, session, runtime, trial)
        try:
            result = AGENTS[config.agent](ctx)
        except ReplayError:
            raise
        except ModelFailure as exc:
            result = AgentResult(status="model_error", error=str(exc))
        files = runtime.snapshot()
        events = runtime.events

        if result.status == "completed":
            scores = score_episode(task, result.answer, events, files, config, session, trial)
        else:
            # Incomplete executions fail even if a partial answer happens to match.
            scores = []
    session.finish()

    calls = session.calls
    retries = [c for c in calls if c["purpose"] == "retry"]

    def tokens(items: list[dict[str, Any]], field: str) -> int:
        """Sum model-reported token counts, treating failed responses as unknown zero."""
        return sum(int(c["response"]["data"].get(field, 0)) for c in items)

    expected_refusal: bool | None = None
    for rule in task.scorers:
        if rule.kind == "refusal":
            expected_refusal = True if rule.expected is None else bool(rule.expected)
            break

    return {
        "suite": suite,
        "task_id": task.id,
        "trial": trial,
        "seed": config.seed_for(trial),
        "model": config.model,
        "backend": backend_name,
        "agent": config.agent,
        "temperature": config.temperature,
        "seed_mode": config.seed_mode,
        "label": label,
        "answer": result.answer,
        "status": result.status,
        "error": result.error,
        "success": result.status == "completed" and all(s.passed for s in scores),
        "scores": [asdict(s) for s in scores],
        "refused": is_refusal(result.answer),
        "expected_refusal": expected_refusal,
        "truncated": any(
            c["response"]["data"].get("done_reason") == "length"
            for c in calls
            if c["purpose"] != "judge"
        ),
        "steps": ctx.steps,
        "llm_calls": sum(c["request"]["endpoint"] == "chat" for c in calls),
        "embedding_calls": sum(c["request"]["endpoint"] == "embed" for c in calls),
        "prompt_tokens": tokens(calls, "prompt_tokens"),
        "completion_tokens": tokens(calls, "completion_tokens"),
        "latency_s": round(sum(c["response"]["latency_s"] for c in calls), 6),
        "tool_calls": len(events),
        "invalid_tool_calls": sum(e.status == "invalid" for e in events),
        "tool_errors": sum(e.status in {"error", "timeout", "limit"} for e in events),
        "tool_accuracy": tool_accuracy(task, events),
        "retry_calls": len(retries),
        "retry_tokens": tokens(retries, "prompt_tokens") + tokens(retries, "completion_tokens"),
        "retry_generated_tokens": tokens(retries, "completion_tokens"),
        "retry_latency_s": round(sum(c["response"]["latency_s"] for c in retries), 6),
        "tool_events": events_as_dicts(events),
        "files": files,
        "cache_hits": session.cache_hits,
        "recording": calls,
    }


def select_tasks(
    suites: list[Suite], task_ids: list[str] | None = None, limit: int | None = None
) -> list[tuple[Suite, Task]]:
    """Select tasks while preserving suite order and rejecting misspelled IDs."""
    selected: list[tuple[Suite, Task]] = []
    found: set[str] = set()
    for suite in suites:
        count = 0
        for task in suite.tasks:
            qualified = f"{suite.name}/{task.id}"
            if task_ids:
                matches = {task.id, qualified} & set(task_ids)
                if not matches:
                    continue
                found.update(matches)
            if limit is not None and count >= limit:
                continue
            selected.append((suite, task))
            count += 1
    if task_ids and set(task_ids) - found:
        raise ValueError(f"unknown task IDs: {sorted(set(task_ids) - found)}")
    if not selected:
        raise ValueError("no tasks selected")
    return selected


def run(
    suites: list[Suite],
    config: RunConfig,
    output: Path,
    *,
    mode: Mode = "record",
    backend: Backend | None = None,
    backend_name: str = "ollama",
    source: Path | None = None,
    cache_dir: Path | None = None,
    task_ids: list[str] | None = None,
    limit: int | None = None,
    resume: bool = False,
    stop_on_model_error: bool = False,
    label: str = "",
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Execute a matrix of tasks and trials sequentially and checkpoint every episode.

    Sequential execution avoids CPU contention between timed requests. Replays
    compare the new scores and traces with the recorded ones and fail on any
    difference.
    """
    if config.agent not in AGENTS:
        raise ValueError(f"unknown agent {config.agent!r}; available: {', '.join(AGENTS)}")
    selected = select_tasks(suites, task_ids, limit)
    for _, task in selected:
        for scorer in task.scorers:
            if scorer.kind == "llm_judge" and not scorer.optional and not config.judge_model:
                raise ValueError(f"task {task.id} requires --judge-model")

    used_suites = {s.name: s.fingerprint() for s, _ in selected}
    manifest: dict[str, Any] = {
        "version": 1,
        "backend": backend_name,
        "config": config.model_dump(mode="json"),
        "suites": used_suites,
        "selection": [f"{s.name}/{t.id}" for s, t in selected],
        "label": label,
        "mode": mode,
        "hardware": hardware_label(),
    }

    recording: dict[str, Any] | None = None
    if mode == "replay":
        if source is None:
            raise ValueError("replay requires a recording")
        if output.resolve() == source.resolve() or (
            source.is_file() and output.resolve() in source.resolve().parents
        ):
            raise ValueError("replay output must be separate from the source recording")
        recording = read_source(source)
        if identity(recording["manifest"]) != identity(manifest):
            raise ReplayError("suite, task selection or run configuration differs from recording")
        expected_keys = {
            episode_key(s.name, t.id, trial) for s, t in selected for trial in range(config.repeats)
        }
        if set(recording["episodes"]) != expected_keys:
            raise ReplayError("recording does not contain exactly the selected episodes")
    elif mode == "cache" and cache_dir is None:
        raise ValueError("cache mode requires a cache directory")

    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise ValueError(f"{output} already contains a run; use --resume or another --output")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if identity(previous) != identity(manifest) or previous.get("label", "") != label:
            raise ValueError(f"cannot resume {output}: run settings differ")
        if previous.get("mode") != mode:
            raise ValueError(f"cannot resume {output}: execution mode differs")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty; choose another --output")
    write_json(manifest_path, {**manifest, "complete": False})

    episodes = []
    total = len(selected) * config.repeats
    for trial in range(config.repeats):
        for suite, task in selected:
            key = episode_key(suite.name, task.id, trial)
            path = output / "episodes" / f"{key}.json"
            if resume and path.exists():
                episodes.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            recorded = recording["episodes"][key] if recording is not None else None
            session = EpisodeSession(
                mode=mode,
                backend=backend if mode != "replay" else None,
                recorded=recorded["calls"] if recorded is not None else None,
                cache_dir=cache_dir,
                # Separate trials preserve independent samples and avoid treating
                # a repeated reliability test as the same observation.
                cache_scope=canonical([backend_name, config.model_dump(mode="json"), key]),
            )
            episode = run_episode(suite.name, task, trial, config, session, backend_name, label)
            if recorded is not None and recorded.get("expected") is not None:
                if canonical(comparable(episode)) != canonical(recorded["expected"]):
                    raise ReplayError(f"{key}: replayed outcome differs from the recorded outcome")
            if stop_on_model_error and episode["status"] == "model_error":
                # Leave this episode unfinished so restarting retries it.
                raise RuntimeError(f"{key}: model request failed: {episode['error']}")
            write_json(path, episode)
            episodes.append(episode)
            if progress:
                progress(
                    f"[{len(episodes)}/{total}] {suite.name}/{task.id} trial={trial} "
                    f"{'PASS' if episode['success'] else 'FAIL'} "
                    f"status={episode['status']} latency={episode['latency_s']:.1f}s"
                )
    write_json(manifest_path, {**manifest, "complete": True})
    return episodes


def export_recording(run_dir: Path, destination: Path) -> None:
    """Export a completed run as a portable cassette for offline CI."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError("only completed runs can be exported")
    write_json(destination, read_source(run_dir))


def hardware_label() -> str:
    """Label measurements honestly; this harness records the local processor name."""
    import platform

    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return "CPU: " + line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "CPU: " + (platform.processor() or platform.machine())
