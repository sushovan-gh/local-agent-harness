"""Write CSV tables, a Markdown summary and PNG charts from saved episodes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agent_harness.metrics import group_key, reliability, summarize
from agent_harness.recording import write_json
from agent_harness.runner import load_episodes

TASK_COLUMNS = [
    "label",
    "model",
    "agent",
    "temperature",
    "seed_mode",
    "suite",
    "task_id",
    "trial",
    "seed",
    "success",
    "status",
    "answer",
    "steps",
    "llm_calls",
    "embedding_calls",
    "tool_calls",
    "tool_accuracy",
    "invalid_tool_calls",
    "tool_errors",
    "prompt_tokens",
    "completion_tokens",
    "latency_s",
    "retry_calls",
    "retry_tokens",
    "retry_generated_tokens",
    "retry_latency_s",
    "refused",
    "truncated",
    "cache_hits",
    "error",
]


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    """Write a header even for empty tables so consumers see a stable schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = columns or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Find a run or a collection of runs; exclude replay outputs to avoid duplicates."""
    if (root / "manifest.json").is_file():
        directories = [root]
    else:
        directories = sorted(p.parent for p in root.rglob("manifest.json"))
    episodes: list[dict[str, Any]] = []
    manifests = []
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("mode") == "replay" and directory != root:
            continue
        manifests.append(manifest)
        episodes.extend(load_episodes(directory))
    if not episodes:
        raise ValueError(f"no episodes found in {root}")
    seen: set[tuple[Any, ...]] = set()
    for e in episodes:
        key = (*group_key(e), e["suite"], e["task_id"], e["trial"])
        if key in seen:
            raise ValueError(
                f"duplicate episode in report: {key}. "
                "Use distinct --label values or report a smaller directory."
            )
        seen.add(key)
    return episodes, manifests


def display_name(row: dict[str, Any]) -> str:
    """Build a compact chart label that distinguishes repeated experiments."""
    label = f"{row['label']}: " if row["label"] else ""
    model = str(row["model"]).replace("-instruct", "")
    return f"{label}{model}\n{row['agent']} | T={row['temperature']:g}"


def charts(
    output: Path,
    summary: list[dict[str, Any]],
    suites: list[dict[str, Any]],
    repeat_summary: list[dict[str, Any]],
) -> None:
    """Create headless charts labeled as CPU measurements."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = [display_name(r) for r in summary]
    height = max(3.0, 0.65 * len(summary) + 1.5)
    positions = np.arange(len(summary))

    fig, axes = plt.subplots(1, 2, figsize=(12, height), sharey=True)
    axes[0].barh(positions, [r["success_rate"] * 100 for r in summary], color="#2878b5")
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Success rate (%)")
    axes[0].set_yticks(positions, names, fontsize=8)
    axes[1].barh(
        positions - 0.18,
        [r["latency_p50_s"] for r in summary],
        height=0.36,
        label="p50",
        color="#4c9f70",
    )
    axes[1].barh(
        positions + 0.18,
        [r["latency_p95_s"] for r in summary],
        height=0.36,
        label="p95",
        color="#d98c3f",
    )
    axes[1].set_xlabel("Model latency per episode (s)")
    axes[1].legend()
    axes[0].invert_yaxis()
    fig.suptitle("Agent evaluation (CPU)")
    fig.tight_layout()
    fig.savefig(output / "overview.png", dpi=140)
    plt.close(fig)

    suite_names = sorted({r["suite"] for r in suites})
    matrix = np.full((len(summary), len(suite_names)), np.nan)
    lookup = {group_key(r): i for i, r in enumerate(summary)}
    for row in suites:
        matrix[lookup[group_key(row)], suite_names.index(row["suite"])] = row["success_rate"]
    fig, ax = plt.subplots(figsize=(max(6, 1.7 * len(suite_names) + 3), height))
    ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(suite_names)), suite_names)
    ax.set_yticks(positions, names, fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = "n/a" if np.isnan(value) else f"{value:.0%}"
            color = "white" if not np.isnan(value) and value > 0.65 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color)
    ax.set_title("Success rate by suite (CPU)")
    fig.tight_layout()
    fig.savefig(output / "success_by_suite.png", dpi=140)
    plt.close(fig)

    if repeat_summary:
        fig, ax = plt.subplots(figsize=(10, max(3, 0.65 * len(repeat_summary) + 1.5)))
        y = np.arange(len(repeat_summary))
        ax.barh(
            y - 0.18,
            [r["success_rate"] * 100 for r in repeat_summary],
            height=0.36,
            xerr=[r["trial_success_std"] * 100 for r in repeat_summary],
            label="Success rate (error bar: SD across trials)",
            color="#2878b5",
        )
        ax.barh(
            y + 0.18,
            [r["flaky_rate"] * 100 for r in repeat_summary],
            height=0.36,
            label="Flaky tasks",
            color="#c95c54",
        )
        ax.set_yticks(y, [display_name(r) for r in repeat_summary], fontsize=8)
        ax.set_xlim(0, 110)
        ax.set_xlabel("Percent")
        ax.invert_yaxis()
        ax.legend(
            fontsize=8,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.28 if len(repeat_summary) < 4 else -0.14),
            ncol=2,
        )
        ax.set_title(
            f"Reliability across repeated runs (CPU), "
            f"seed modes: {', '.join(sorted({r['seed_mode'] for r in repeat_summary}))}"
        )
        fig.tight_layout()
        fig.savefig(output / "reliability.png", dpi=140)
        plt.close(fig)


def markdown(summary: list[dict[str, Any]], repeats: list[dict[str, Any]]) -> str:
    """Render a compact table suitable for the terminal or a README."""
    lines = [
        "| Experiment | Model | Agent | Temp | N | Success | Steps | Tool accuracy | Invalid tools | Generated tokens | p50 (s) | p95 (s) | Retries |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        accuracy = "n/a" if r["tool_accuracy"] is None else f"{r['tool_accuracy']:.1%}"
        lines.append(
            f"| {r['label'] or '-'} | {r['model']} | {r['agent']} | {r['temperature']:g} "
            f"| {r['episodes']} | {r['success_rate']:.1%} | {r['mean_steps']:.2f} "
            f"| {accuracy} | {r['invalid_tool_calls']} | {r['completion_tokens']} "
            f"| {r['latency_p50_s']:.2f} | {r['latency_p95_s']:.2f} | {r['retry_calls']} |"
        )
    if repeats:
        lines.extend(
            [
                "",
                "| Experiment | Model | Agent | Temp | Seeds | Tasks | Trials | Success | SD across trials | Flaky tasks | Output agreement |",
                "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in repeats:
            lines.append(
                f"| {r['label'] or '-'} | {r['model']} | {r['agent']} | {r['temperature']:g} "
                f"| {r['seed_mode']} | {r['tasks']} | {r['trials']} | {r['success_rate']:.1%} "
                f"| {r['trial_success_std']:.3f} | {r['flaky_tasks']} | {r['output_agreement']:.1%} |"
            )
    return "\n".join(lines) + "\n"


def make_report(root: Path, output: Path) -> str:
    """Generate all report artifacts without contacting a model server."""
    episodes, manifests = collect(root)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(episodes)
    suites = summarize(episodes, by_suite=True)
    per_task, repeats = reliability(episodes)
    write_csv(output / "tasks.csv", episodes, TASK_COLUMNS)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "summary_by_suite.csv", suites)
    write_csv(
        output / "reliability_tasks.csv",
        per_task,
        None
        if per_task
        else [
            "label",
            "model",
            "agent",
            "temperature",
            "seed_mode",
            "suite",
            "task_id",
            "trials",
            "success_rate",
            "success_variance",
            "flaky",
            "distinct_outputs",
            "output_agreement",
            "latency_std_s",
        ],
    )
    write_csv(
        output / "reliability.csv",
        repeats,
        None
        if repeats
        else [
            "label",
            "model",
            "agent",
            "temperature",
            "seed_mode",
            "tasks",
            "trials",
            "success_rate",
            "trial_success_std",
            "flaky_tasks",
            "flaky_rate",
            "output_agreement",
        ],
    )
    modes = sorted({str(m.get("mode")) for m in manifests})
    hardware = sorted({str(m.get("hardware", "CPU")) for m in manifests})
    notes = [
        "# Evaluation report",
        "",
        f"Hardware: {'; '.join(hardware)}. Execution modes: {', '.join(modes)}.",
        "",
        "Latency is the sum of recorded model-call times. Cached and replayed runs "
        "retain the original model latency; they are not new timing measurements.",
        "",
    ]
    if any(not m.get("complete", False) for m in manifests):
        notes.extend(
            ["**Some runs are incomplete; this report contains only saved episodes.**", ""]
        )
    text = "\n".join(notes) + "\n" + markdown(summary, repeats)
    (output / "report.md").write_text(text, encoding="utf-8")
    write_json(output / "summary.json", {"summary": summary, "reliability": repeats})
    # Remove a stale reliability chart if this output directory is regenerated.
    old = output / "reliability.png"
    if old.exists() and not repeats:
        old.unlink()
    charts(output, summary, suites, repeats)
    return text
