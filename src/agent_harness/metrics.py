"""Aggregate episode results and measure variation across repeated trials."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Any

from agent_harness.scorers import normalize


def percentile(values: list[float], q: float) -> float:
    """Use nearest-rank percentiles, which remain defined for very small samples."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(q * len(ordered)) - 1)
    return float(ordered[index])


def group_key(e: dict[str, Any]) -> tuple[Any, ...]:
    """Keep different models, agents and decoding experiments separate."""
    return (
        e["label"],
        e["model"],
        e["agent"],
        e["temperature"],
        e["seed_mode"],
    )


def group_fields(key: tuple[Any, ...]) -> dict[str, Any]:
    """Convert a grouping tuple into named report columns."""
    return dict(zip(("label", "model", "agent", "temperature", "seed_mode"), key, strict=True))


def mean(values: list[float]) -> float:
    """Return zero for empty aggregates so reports contain no NaN values."""
    return sum(values) / len(values) if values else 0.0


def summarize(episodes: list[dict[str, Any]], by_suite: bool = False) -> list[dict[str, Any]]:
    """Summarize each experiment, optionally splitting results by suite."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        key = group_key(e)
        if by_suite:
            key = (*key, e["suite"])
        groups[key].append(e)

    rows = []
    for key, items in sorted(groups.items(), key=lambda pair: str(pair[0])):
        accuracy = [e["tool_accuracy"] for e in items if e["tool_accuracy"] is not None]
        unanswerable = [e for e in items if e["expected_refusal"] is True]
        answerable = [e for e in items if e["expected_refusal"] is False]
        total_tools = sum(e["tool_calls"] for e in items)
        invalid = sum(e["invalid_tool_calls"] for e in items)
        row = group_fields(key[:5])
        if by_suite:
            row["suite"] = key[5]
        row.update(
            {
                "episodes": len(items),
                "success_rate": mean([float(e["success"]) for e in items]),
                "mean_steps": mean([e["steps"] for e in items]),
                "llm_calls": sum(e["llm_calls"] for e in items),
                "tool_accuracy": mean(accuracy) if accuracy else None,
                "tool_calls": total_tools,
                "invalid_tool_calls": invalid,
                "invalid_tool_rate": invalid / total_tools if total_tools else 0.0,
                "tool_errors": sum(e["tool_errors"] for e in items),
                "prompt_tokens": sum(e["prompt_tokens"] for e in items),
                "completion_tokens": sum(e["completion_tokens"] for e in items),
                "latency_p50_s": percentile([e["latency_s"] for e in items], 0.50),
                "latency_p95_s": percentile([e["latency_s"] for e in items], 0.95),
                "total_latency_s": sum(e["latency_s"] for e in items),
                "retry_calls": sum(e["retry_calls"] for e in items),
                "retry_tokens": sum(e["retry_tokens"] for e in items),
                "retry_generated_tokens": sum(e["retry_generated_tokens"] for e in items),
                "retry_latency_s": sum(e["retry_latency_s"] for e in items),
                "truncated": sum(bool(e["truncated"]) for e in items),
                "refusal_accuracy": (
                    mean([float(e["success"]) for e in unanswerable]) if unanswerable else None
                ),
                "false_refusal_rate": (
                    mean([float(e["refused"]) for e in answerable]) if answerable else None
                ),
            }
        )
        rows.append(row)
    return rows


def reliability(
    episodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure per-task flakiness and variation of aggregate success across trials."""
    tasks: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        tasks[(*group_key(e), e["suite"], e["task_id"])].append(e)

    per_task = []
    for key, items in sorted(tasks.items(), key=lambda pair: str(pair[0])):
        if len(items) < 2:
            continue
        outcomes = [float(e["success"]) for e in items]
        # Tool-selection answers may be empty, so include the selected calls.
        outputs = [
            (
                normalize(e["answer"])
                + "|"
                + (
                    str([(t["name"], t["arguments"]) for t in e["tool_events"]])
                    if any(s["kind"] == "tool_calls" for s in e["scores"])
                    else ""
                )
            )
            for e in items
        ]
        counts = Counter(outputs)
        row = group_fields(key[:5])
        row.update(
            {
                "suite": key[5],
                "task_id": key[6],
                "trials": len(items),
                "success_rate": mean(outcomes),
                "success_variance": statistics.pvariance(outcomes),
                "flaky": 0 < sum(outcomes) < len(outcomes),
                "distinct_outputs": len(counts),
                "output_agreement": max(counts.values()) / len(items),
                "latency_std_s": statistics.pstdev([e["latency_s"] for e in items]),
            }
        )
        per_task.append(row)

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    repeated = {(*group_key(r), r["suite"], r["task_id"]) for r in per_task}
    for e in episodes:
        if (*group_key(e), e["suite"], e["task_id"]) in repeated:
            groups[group_key(e)].append(e)

    overall = []
    for key, items in sorted(groups.items(), key=lambda pair: str(pair[0])):
        trials: dict[int, list[float]] = defaultdict(list)
        for e in items:
            trials[e["trial"]].append(float(e["success"]))
        rates = [mean(trials[t]) for t in sorted(trials)]
        task_rows = [r for r in per_task if group_key(r) == key]
        row = group_fields(key)
        row.update(
            {
                "tasks": len(task_rows),
                "trials": len(trials),
                "success_rate": mean([float(e["success"]) for e in items]),
                "trial_success_std": statistics.pstdev(rates),
                "flaky_tasks": sum(bool(r["flaky"]) for r in task_rows),
                "flaky_rate": mean([float(r["flaky"]) for r in task_rows]),
                "output_agreement": mean([r["output_agreement"] for r in task_rows]),
            }
        )
        overall.append(row)
    return per_task, overall
