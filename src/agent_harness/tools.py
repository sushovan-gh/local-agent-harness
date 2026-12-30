"""Deterministic tools confined to a fresh temporary directory per episode.

This restricts the capabilities exposed to the model. It is not an operating
system security boundary for untrusted custom Python plugins.
"""

from __future__ import annotations

import ast
import json
import math
import multiprocessing
import operator
import re
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any

from agent_harness.config import Task, canonical
from agent_harness.jsonschema_lite import validate
from agent_harness.recording import EpisodeSession


@dataclass
class ToolEvent:
    """One attempted tool call, including rejected and timed-out attempts."""

    name: str
    arguments: Any
    output: str
    status: str  # ok, invalid, error, timeout, limit, proposed


def params(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    """Build a closed argument schema so unexpected arguments are rejected."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def describe(
    description: str, properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    """Define a tool in the same shape for both prompted and native protocols."""
    return {"description": description, "parameters": params(properties, required)}


STR = {"type": "string"}
DEFINITIONS: dict[str, dict[str, Any]] = {
    "calculator": describe("Evaluate an arithmetic expression.", {"expression": STR}),
    "kv_get": describe("Look up a value by key.", {"key": STR}),
    "list_files": describe("List available files.", {}),
    "read_file": describe("Read a text file.", {"path": STR}),
    "write_file": describe("Write a text file.", {"path": STR, "content": STR}),
    "search_docs": describe("Search local documents by keywords.", {"query": STR}),
    "semantic_search": describe("Search local documents by semantic similarity.", {"query": STR}),
}

# Optional extensions registered from Python, never loaded from arbitrary YAML.
EXTENSIONS: dict[str, tuple[dict[str, Any], Callable[..., Any]]] = {}


def register_tool(name: str, definition: dict[str, Any], function: Callable[..., Any]) -> None:
    """Register a Python tool; the function receives the runtime plus keyword arguments."""
    from agent_harness import config
    from agent_harness.jsonschema_lite import check_schema

    check_schema(definition["parameters"])
    if name in DEFINITIONS:
        raise ValueError(f"tool already registered: {name}")
    DEFINITIONS[name] = definition
    EXTENSIONS[name] = (definition, function)
    config.BUILTIN_TOOLS.add(name)


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def calculate(expression: str) -> int | float:
    """Evaluate only numeric arithmetic; never use eval on model output."""
    if len(expression) > 200:
        raise ValueError("expression is too long")
    tree = ast.parse(expression, mode="eval")

    def visit(node: ast.AST) -> Any:
        """Walk a small whitelist of syntax nodes and reject everything else."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 10:
                    raise ValueError("exponent is too large")
                value = left**right
            elif type(node.op) in _BINARY:
                value = _BINARY[type(node.op)](left, right)
            else:
                raise ValueError("unsupported operator")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
        else:
            raise ValueError("unsupported expression")
        if isinstance(value, complex) or not math.isfinite(value) or abs(value) > 1e15:
            raise ValueError("result is out of range")
        return value

    result = visit(tree.body)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "of",
    "in",
    "on",
    "to",
    "what",
    "which",
    "who",
    "where",
    "when",
    "how",
    "does",
    "do",
    "and",
    "for",
}


def words(text: str) -> set[str]:
    """Tokenize for deterministic keyword matching."""
    return set(re.findall(r"\w+", text.casefold())) - STOPWORDS


def _worker(conn: Any, function: Callable[..., Any], kwargs: dict[str, Any]) -> None:
    """Run a tool in a child process that can be killed if it exceeds its timeout."""
    try:
        value = function(**kwargs)
        text = value if isinstance(value, str) else canonical(value)
        conn.send(("ok", text))
    except Exception as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


class ToolRuntime:
    """Own one episode's files, tool permissions and call trace."""

    def __init__(
        self,
        task: Task,
        session: EpisodeSession | None = None,
        embed_model: str = "nomic-embed-text",
    ) -> None:
        """Keep construction separate from entry so the context manager owns cleanup."""
        self.task = task
        self.session = session
        self.embed_model = embed_model
        self.events: list[ToolEvent] = []
        self._temp: tempfile.TemporaryDirectory[str] | None = None
        self.root = Path()
        self._doc_embeddings: list[list[float]] | None = None
        self.final_files: dict[str, str] = {}

    def __enter__(self) -> ToolRuntime:
        """Create isolated fixtures; each repetition starts from the same state."""
        self._temp = tempfile.TemporaryDirectory(prefix="agent-harness-")
        self.root = Path(self._temp.name).resolve()
        try:
            for name, content in self.task.fixtures.files.items():
                target = self.path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
        except Exception:
            self._temp.cleanup()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Always remove temporary files, including after failures."""
        if self._temp is not None:
            self._temp.cleanup()

    def path(self, name: str) -> Path:
        """Resolve a relative path and reject traversal, absolute paths and escaping links."""
        p = PurePosixPath(name)
        if not name or "\x00" in name or "\\" in name or p.is_absolute():
            raise ValueError("path must be relative to the task sandbox")
        target = (self.root / name).resolve()
        if target == self.root or not target.is_relative_to(self.root):
            raise ValueError("path escapes the task sandbox")
        return target

    def definitions(self) -> dict[str, dict[str, Any]]:
        """Expose only the tools enabled for this task."""
        result: dict[str, dict[str, Any]] = {}
        for name in self.task.tools:
            if name in self.task.custom_tools:
                custom = self.task.custom_tools[name]
                result[name] = {"description": custom.description, "parameters": custom.parameters}
            else:
                result[name] = DEFINITIONS[name]
        return result

    def _read(self, path: str) -> str:
        """Bound file reads before loading content into the model context."""
        target = self.path(path)
        if target.stat().st_size > 100_000:
            raise ValueError("file is too large")
        return target.read_text(encoding="utf-8")

    def _write(self, path: str, content: str) -> str:
        """Limit writes to prevent a looping agent from filling the disk."""
        target = self.path(path)
        if len(content.encode("utf-8")) > 10_000:
            raise ValueError("content exceeds 10000 bytes")
        existing = [p for p in self.root.rglob("*") if p.is_file()]
        if not target.exists() and len(existing) >= 50:
            raise ValueError("too many files")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {path}"

    def _list(self) -> list[str]:
        """Return sorted relative file names without revealing the temporary directory."""
        return sorted(
            str(p.relative_to(self.root))
            for p in self.root.rglob("*")
            if p.is_file() and not p.is_symlink()
        )

    def _kv(self, key: str) -> Any:
        """Return a missing-key message as data, allowing the agent to refuse."""
        if key not in self.task.fixtures.kv:
            return {"found": False, "key": key}
        return {"found": True, "value": self.task.fixtures.kv[key]}

    def _search(self, query: str) -> list[dict[str, str]]:
        """Rank documents by distinct keyword overlap, breaking ties by document ID."""
        q = words(query)
        ranked = []
        for doc_id, text in self.task.fixtures.docs.items():
            score = len(q & words(text))
            if score:
                ranked.append((-score, doc_id, text))
        return [{"id": doc_id, "text": text} for _, doc_id, text in sorted(ranked)[:3]]

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        """Record embedding requests through the same session as chat requests."""
        if self.session is None:
            raise ValueError("semantic search requires a model session")
        response = self.session.call(
            "embed", {"model": self.embed_model, "input": inputs}, purpose="embedding"
        )
        if response.error:
            raise RuntimeError(response.error)
        embeddings = response.data.get("embeddings", [])
        if len(embeddings) != len(inputs):
            raise RuntimeError("embedding response has the wrong number of vectors")
        return embeddings

    def _semantic(self, query: str) -> list[dict[str, str]]:
        """Search with nomic-embed-text, caching document vectors within the episode."""
        docs = sorted(self.task.fixtures.docs.items())
        if not docs:
            return []
        if self._doc_embeddings is None:
            self._doc_embeddings = self._embed([f"search_document: {text}" for _, text in docs])
        query_vector = self._embed([f"search_query: {query}"])[0]

        def cosine(vector: list[float]) -> float:
            """Treat a zero vector as unrelated instead of dividing by zero."""
            norm = math.sqrt(sum(x * x for x in vector) * sum(x * x for x in query_vector))
            if not norm:
                return 0.0
            return sum(x * y for x, y in zip(vector, query_vector, strict=True)) / norm

        ranked = sorted(
            (
                (-cosine(v), doc_id, text)
                for (doc_id, text), v in zip(docs, self._doc_embeddings, strict=True)
            )
        )
        return [{"id": doc_id, "text": text} for _, doc_id, text in ranked[:3]]

    def _function(
        self, name: str, kwargs: dict[str, Any]
    ) -> tuple[Callable[..., Any], dict[str, Any]]:
        """Resolve a permitted tool to its implementation."""
        functions: dict[str, Callable[..., Any]] = {
            "calculator": calculate,
            "kv_get": self._kv,
            "list_files": self._list,
            "read_file": self._read,
            "write_file": self._write,
            "search_docs": self._search,
        }
        if name in functions:
            fn = functions[name]
            if name == "calculator":
                return fn, {"expression": kwargs["expression"]}
            return fn, kwargs
        if name in EXTENSIONS:
            extension = EXTENSIONS[name][1]
            return extension, {"runtime": self, **kwargs}
        custom = self.task.custom_tools[name]
        return lambda: custom.result, {}

    def execute(self, name: str, arguments: Any) -> ToolEvent:
        """Validate and execute a call, returning errors to the agent as observations."""
        limit = self.task.limits.max_tool_calls
        if len(self.events) >= limit:
            return self._add(name, arguments, "tool-call limit exceeded", "limit")
        defs = self.definitions()
        if name not in defs:
            return self._add(name, arguments, f"unknown or unavailable tool: {name}", "invalid")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return self._add(name, arguments, "arguments are not valid JSON", "invalid")
        if not isinstance(arguments, dict):
            return self._add(name, arguments, "arguments must be an object", "invalid")
        errors = validate(arguments, {"type": "object", **defs[name]["parameters"]})
        if errors:
            return self._add(name, arguments, "; ".join(errors), "invalid")

        if self.task.selection_only:
            # Selection tasks score the proposed action itself; no side effect is needed.
            return self._add(
                name,
                arguments,
                canonical(self.task.custom_tools[name].result)
                if name in self.task.custom_tools
                else "accepted",
                "proposed",
            )

        if name == "semantic_search":
            # Model requests must be recorded in the parent process. The backend
            # enforces its own HTTP timeout for these calls.
            try:
                value = canonical(self._semantic(**arguments))
                status = "ok"
            except RuntimeError as exc:
                value, status = str(exc), "error"
            return self._add(name, arguments, value, status)

        function, kwargs = self._function(name, arguments)
        status, output = self._isolated(function, kwargs)
        return self._add(name, arguments, output, status)

    def _isolated(self, function: Callable[..., Any], kwargs: dict[str, Any]) -> tuple[str, str]:
        """Use a killable process because Python cannot stop a hung worker thread."""
        ctx = multiprocessing.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_worker, args=(child, function, kwargs), daemon=True)
        process.start()
        child.close()
        try:
            if parent.poll(self.task.limits.tool_timeout_s):
                try:
                    status, output = parent.recv()
                except EOFError:
                    status, output = "error", "tool process exited without a result"
            else:
                status, output = "timeout", "tool timed out"
        finally:
            parent.close()
            process.join(timeout=0.05)
            if process.is_alive():
                process.terminate()
            process.join(timeout=0.2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        return status, output

    def _add(self, name: str, arguments: Any, output: str, status: str) -> ToolEvent:
        """Truncate observations to protect the context window and log the result."""
        limit = self.task.limits.max_output_chars
        if len(output) > limit:
            output = output[:limit] + " [truncated]"
        event = ToolEvent(name=name, arguments=arguments, output=output, status=status)
        self.events.append(event)
        return event

    def snapshot(self) -> dict[str, str]:
        """Capture final files before cleanup so write tasks can be scored."""
        return {name: self._read(name) for name in self._list()}


def events_as_dicts(events: list[ToolEvent]) -> list[dict[str, Any]]:
    """Convert tool events into serializable trace data."""
    return [asdict(event) for event in events]
