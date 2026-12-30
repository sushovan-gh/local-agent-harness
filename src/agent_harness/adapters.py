"""Convert datasets from existing local projects into harness suites.

Nothing from those projects is copied into this repository. The converted YAML
contains only the selected task data and is written wherever the user chooses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from agent_harness.config import Suite, Task


def import_structured(root: Path, limit: int | None = None) -> Suite:
    """Load structured-output-bench cases from a trusted local checkout.

    That project defines its cases in Python, so this explicitly requested
    adapter imports its data modules. The checkout itself is a required,
    opt-in argument; dependencies and model code are not copied.
    """
    root = root.resolve()
    src = root / "src"
    if not (src / "sobench" / "cases.py").is_file():
        raise ValueError(f"{root}: not a structured-output-bench checkout")
    existing = sys.modules.get("sobench")
    if existing is not None:
        location = Path(getattr(existing, "__file__", "") or "").resolve()
        if not location.is_relative_to(src):
            raise ValueError("a different sobench package is already imported")

    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(src))
    try:
        import importlib

        cases = importlib.import_module("sobench.cases")
        schemas = importlib.import_module("sobench.extraction_schemas")
        tools = importlib.import_module("sobench.tools")
        utils = importlib.import_module("sobench.schema_utils")
        definitions = tools.tool_param_schemas()
        tasks = []
        selected = cases.ALL_CASES if limit is None else cases.ALL_CASES[:limit]
        for case in selected:
            if case.kind == "extraction":
                schema = utils.model_schema(schemas.SCHEMAS[case.schema])
                data: dict[str, Any] = {
                    "id": case.id,
                    "prompt": "Extract the requested information.\n" + case.text,
                    "scorers": [{"kind": "json", "schema": schema, "expected": case.expected}],
                    "output_schema": schema,
                    "limits": {"max_steps": 2, "max_tokens": 256},
                    "tags": [case.category],
                }
            elif case.kind == "tool":
                data = {
                    "id": case.id,
                    "prompt": case.text,
                    "selection_only": True,
                    "tools": list(definitions),
                    "custom_tools": {
                        name: {
                            "description": tools.TOOL_DESCRIPTIONS[name],
                            "parameters": schema,
                        }
                        for name, schema in definitions.items()
                    },
                    "scorers": [{"kind": "tool_calls", "expected": case.expected["tool_calls"]}],
                    "limits": {"max_steps": 2, "max_tokens": 256},
                    "tags": [case.category],
                }
            else:
                raise ValueError(f"unknown case kind: {case.kind}")
            tasks.append(Task.model_validate(data))
    finally:
        sys.path.remove(str(src))
        sys.dont_write_bytecode = previous_bytecode
    return Suite(
        name="imported_structured",
        description="Imported structured-output-bench extraction and tool-selection cases.",
        tasks=tasks,
    )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines dataset without executing any project code."""
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def import_ontology(
    root: Path,
    limit: int | None = None,
    heldout: bool = False,
    documents: Path | None = None,
    questions: Path | None = None,
) -> Suite:
    """Load ontology-graph-rag questions and source documents as search tasks.

    Only document text is exposed to the agent. Gold triples, evidence IDs and
    answers are never placed in the fixtures.
    """
    root = root.resolve()
    documents = documents or root / "data" / "generated" / "documents.jsonl"
    questions = questions or (
        root / "data" / ("heldout" if heldout else "generated") / "questions.jsonl"
    )
    if not documents.is_file():
        raise ValueError(
            f"documents not found: {documents}. Generate the ontology project's dataset "
            "first or pass --documents."
        )
    docs = {str(d["doc_id"]): str(d["text"]) for d in _jsonl(documents)}
    rows = _jsonl(questions)
    if limit is not None:
        rows = rows[:limit]
    tasks = []
    for row in rows:
        answerable = bool(row["answerable"])
        scorers: list[dict[str, Any]] = [{"kind": "refusal", "expected": not answerable}]
        if answerable:
            scorers.append({"kind": "exact", "expected": row["answer"]})
        tasks.append(
            Task.model_validate(
                {
                    "id": str(row["question_id"]),
                    "prompt": str(row["question"])
                    + " Search the local documents and answer with only the entity name.",
                    "tools": ["search_docs"],
                    "fixtures": {"docs": docs},
                    "limits": {"max_steps": 6, "max_tokens": 96},
                    "scorers": scorers,
                    "tags": [str(row.get("category", ""))],
                }
            )
        )
    return Suite(
        name="imported_ontology_heldout" if heldout else "imported_ontology",
        description="Imported ontology-graph-rag questions over the original documents.",
        tasks=tasks,
    )
