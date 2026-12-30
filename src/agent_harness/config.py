"""Validated YAML task definitions.

Expected answers live in separate fields from the task input, and agents only
build prompts from the input, so gold labels cannot leak into the conversation.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_harness.jsonschema_lite import check_schema

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
BUILTIN_TOOLS = {
    "calculator",
    "kv_get",
    "list_files",
    "read_file",
    "write_file",
    "search_docs",
    "semantic_search",
}


def canonical(value: Any) -> str:
    """Stable serialization used for hashes, cassette matching and comparisons."""
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(value: Any) -> str:
    """Fingerprint content without depending on dictionary insertion order."""
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


class Strict(BaseModel):
    """Reject unknown fields: a misspelled scorer or limit must not be ignored."""

    model_config = ConfigDict(extra="forbid")


class Limits(Strict):
    """Per-episode budgets that stop loops and bound CPU time."""

    max_steps: int = Field(default=5, ge=1, le=30)
    max_tool_calls: int = Field(default=8, ge=0, le=100)
    tool_timeout_s: float = Field(default=5.0, gt=0)
    max_output_chars: int = Field(default=2000, ge=100)
    max_tokens: int = Field(default=96, ge=1, le=4096)
    num_ctx: int = Field(default=4096, ge=256)


class Fixtures(Strict):
    """Synthetic environment recreated for every episode."""

    kv: dict[str, Any] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict)
    docs: dict[str, str] = Field(default_factory=dict)
    docs_dir: str | None = None


class CustomTool(Strict):
    """A declarative mock tool, for evaluating which call a model proposes."""

    description: str
    parameters: dict[str, Any]
    result: Any = "ok"

    @model_validator(mode="after")
    def valid_schema(self) -> CustomTool:
        """Fail at load time if the mock tool's argument schema is unsupported."""
        check_schema(self.parameters)
        return self


class Call(Strict):
    """A normalized tool call shared by prompted and native protocols."""

    name: str
    arguments: Any = Field(default_factory=dict)


class Scorer(Strict):
    """One scoring rule. A task passes only if every enabled rule passes."""

    kind: Literal[
        "exact", "contains", "numeric", "json", "tool_calls", "refusal", "files", "llm_judge"
    ]
    expected: Any = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    abs_tol: float = Field(default=0.0, ge=0)
    rel_tol: float = Field(default=0.0, ge=0)
    case_sensitive: bool = False
    forbidden: list[str] = Field(default_factory=list)
    ordered: bool = False
    subset: bool = False
    optional: bool = False

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def consistent(self) -> Scorer:
        """Catch incomplete scoring rules before starting a run."""
        if self.kind == "json":
            if self.schema_ is None:
                raise ValueError("json scorer requires schema")
            check_schema(self.schema_)
        elif self.kind != "refusal" and "expected" not in self.model_fields_set:
            raise ValueError(f"{self.kind} scorer requires expected")
        if (
            self.kind == "refusal"
            and self.expected is not None
            and not isinstance(self.expected, bool)
        ):
            raise ValueError("refusal expected must be a boolean")
        if self.kind == "numeric":
            if isinstance(self.expected, bool) or not isinstance(self.expected, (int, float)):
                raise ValueError("numeric scorer requires a numeric expected value")
        if self.kind == "contains":
            if not isinstance(self.expected, list) or not all(
                isinstance(x, str) for x in self.expected
            ):
                raise ValueError("contains expected must be a list of strings")
        if self.kind == "tool_calls":
            if not isinstance(self.expected, list):
                raise ValueError("tool_calls expected must be a list")
            for call in self.expected:
                Call.model_validate(call)
        if self.kind == "files":
            if not isinstance(self.expected, dict) or not all(
                isinstance(k, str) and (v is None or isinstance(v, str))
                for k, v in self.expected.items()
            ):
                raise ValueError("files expected must map paths to text or null")
        if self.optional and self.kind != "llm_judge":
            raise ValueError("only llm_judge can be optional")
        return self


class Task(Strict):
    """A single evaluation task after suite defaults have been applied."""

    id: str = Field(pattern=ID_PATTERN)
    input: str = Field(alias="prompt", min_length=1)
    tools: list[str] = Field(default_factory=list)
    custom_tools: dict[str, CustomTool] = Field(default_factory=dict)
    fixtures: Fixtures = Field(default_factory=Fixtures)
    limits: Limits = Field(default_factory=Limits)
    scorers: list[Scorer] = Field(min_length=1)
    expected_tools: list[Call] | None = None
    output_schema: dict[str, Any] | None = None
    selection_only: bool = False
    tags: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def consistent(self) -> Task:
        """Ensure every referenced tool exists and all schemas are enforceable."""
        overlap = set(self.custom_tools) & BUILTIN_TOOLS
        if overlap:
            raise ValueError(f"custom tools cannot replace built-in tools: {sorted(overlap)}")
        unknown = set(self.tools) - BUILTIN_TOOLS - set(self.custom_tools)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")
        if self.output_schema is not None:
            check_schema(self.output_schema)
        return self


class Suite(Strict):
    """A named collection of resolved tasks."""

    name: str = Field(pattern=ID_PATTERN)
    description: str = ""
    tasks: list[Task] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self) -> Suite:
        """Task IDs become file names, so duplicates would overwrite results."""
        ids = [t.id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate task IDs in suite {self.name}")
        return self

    def fingerprint(self) -> str:
        """Detect changes to prompts, fixtures or scoring when replaying or resuming."""
        return digest(self.model_dump(mode="json", by_alias=True))


class UniqueLoader(yaml.SafeLoader):
    """Safe YAML loader that also rejects duplicate keys, which PyYAML overwrites."""


def _mapping(loader: UniqueLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    """Construct a mapping while checking for duplicate keys."""
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path: Path) -> Any:
    """Load YAML data only; Python object tags are never constructed."""
    return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)


def load_suite(path: str | Path) -> Suite:
    """Load a suite and resolve defaults and local document files.

    Documents are read into the task immediately, making the resolved suite
    self-contained and ensuring replay detects changes to the source documents.
    """
    path = Path(path)
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: suite must be a mapping")
    raw = copy.deepcopy(raw)
    unknown = set(raw) - {"name", "description", "defaults", "tasks"}
    if unknown:
        raise ValueError(f"{path}: unknown suite fields: {sorted(unknown)}")
    defaults = raw.pop("defaults", {}) or {}
    if not isinstance(defaults, dict):
        raise ValueError("defaults must be a mapping")
    if not isinstance(raw.get("tasks"), list):
        raise ValueError(f"{path}: tasks must be a list")
    tasks = []
    for item in raw["tasks"]:
        if not isinstance(item, dict):
            raise ValueError("each task must be a mapping")
        merged = copy.deepcopy(defaults)
        for key, value in item.items():
            if key in {"fixtures", "limits", "custom_tools"} and isinstance(value, dict):
                base = merged.setdefault(key, {})
                for subkey, subvalue in value.items():
                    if (
                        key == "fixtures"
                        and isinstance(subvalue, dict)
                        and isinstance(base.get(subkey), dict)
                    ):
                        base[subkey].update(subvalue)
                    else:
                        base[subkey] = subvalue
            else:
                merged[key] = value
        fixtures = merged.get("fixtures", {})
        docs_dir = fixtures.pop("docs_dir", None)
        if docs_dir:
            root = (path.parent / docs_dir).resolve()
            if not root.is_dir():
                raise ValueError(f"docs_dir does not exist: {root}")
            docs = fixtures.setdefault("docs", {})
            for file in sorted(root.rglob("*")):
                if file.is_file() and file.suffix in {".txt", ".md"}:
                    if not file.resolve().is_relative_to(root):
                        raise ValueError(f"document escapes docs_dir: {file}")
                    docs[str(file.relative_to(root))] = file.read_text(encoding="utf-8")
        task = Task.model_validate(merged)
        if task.output_schema is None:
            # JSON tasks give every agent style the same requested output format.
            for scorer in task.scorers:
                if scorer.kind == "json":
                    task.output_schema = scorer.schema_
                    break
        tasks.append(task)
    raw["tasks"] = tasks
    return Suite.model_validate(raw)


def load_suites(paths: list[str | Path]) -> list[Suite]:
    """Accept files or directories, with deterministic ordering for directories."""
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted([*p.glob("*.yaml"), *p.glob("*.yml")]))
        else:
            files.append(p)
    if not files:
        raise ValueError("no suite files found")
    suites = [load_suite(p) for p in files]
    names = [s.name for s in suites]
    if len(names) != len(set(names)):
        raise ValueError("duplicate suite names")
    return suites


def save_suite(suite: Suite, path: str | Path) -> None:
    """Write a resolved suite, for example after importing another project's data."""
    data = suite.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    # exclude_defaults would drop scorer fields; write scorers explicitly below.
    for serialized, task in zip(data["tasks"], suite.tasks, strict=True):
        serialized["scorers"] = [
            s.model_dump(mode="json", by_alias=True, include=s.model_fields_set)
            for s in task.scorers
        ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
