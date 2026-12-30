"""Expand a declarative benchmark matrix into resumable sequential runs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from agent_harness.agents import RunConfig
from agent_harness.config import (
    ID_PATTERN,
    Strict,
    Suite,
    digest,
    load_suites,
    read_yaml,
)
from agent_harness.runner import select_tasks


class Group(Strict):
    """Cartesian product of models and agent styles over the same tasks."""

    name: str = Field(pattern=ID_PATTERN)
    models: list[str] = Field(min_length=1)
    agents: list[str] = Field(min_length=1)
    suites: list[str] = Field(min_length=1)
    tasks: list[str] | None = None
    temperature: float = 0.0
    repeats: int = 1
    seed_mode: str = "fixed"
    limit: int | None = Field(default=None, ge=1)


class Benchmark(Strict):
    """Benchmark specification shared by dry runs and actual execution."""

    defaults: dict[str, Any] = Field(default_factory=dict)
    groups: list[Group] = Field(min_length=1)


@dataclass
class PlannedRun:
    """One fully resolved run and its output directory name."""

    name: str
    suites: list[Suite]
    config: RunConfig
    tasks: list[str] | None
    limit: int | None

    @property
    def episodes(self) -> int:
        """Count episodes without calling a model."""
        return len(select_tasks(self.suites, self.tasks, self.limit)) * self.config.repeats


def plan(path: Path) -> list[PlannedRun]:
    """Load the matrix and order runs by model to avoid repeatedly loading weights."""
    spec = Benchmark.model_validate(read_yaml(path))
    runs: list[PlannedRun] = []
    model_order: list[str] = []
    for group in spec.groups:
        suites = load_suites([path.parent / p for p in group.suites])
        if group.tasks is not None:
            # Resolve only the requested subset, but retain original suite
            # fingerprints by letting the runner perform the selection.
            qualified = select_tasks(suites, group.tasks, group.limit)
            needed = {s.name for s, _ in qualified}
            suites = [s for s in suites if s.name in needed]
        for model in group.models:
            if model not in model_order:
                model_order.append(model)
            for agent in group.agents:
                values = {
                    **spec.defaults,
                    "model": model,
                    "agent": agent,
                    "temperature": group.temperature,
                    "repeats": group.repeats,
                    "seed_mode": group.seed_mode,
                }
                config = RunConfig.model_validate(values)
                slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
                name = f"{group.name}__{slug}__{agent}"
                runs.append(PlannedRun(name, suites, config, group.tasks, group.limit))
                select_tasks(suites, group.tasks, group.limit)
    if not runs:
        raise ValueError("benchmark contains no runs")
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("benchmark produces duplicate run names")
    return sorted(runs, key=lambda r: model_order.index(r.config.model))


def output_name(suites: list[Suite], config: RunConfig) -> str:
    """Generate a readable default directory name for an ad-hoc run."""
    base = "-".join([*(s.name for s in suites), config.model, config.agent])
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", base)[:140]
    return f"{slug}-{digest(config.model_dump(mode='json'))[:8]}"
