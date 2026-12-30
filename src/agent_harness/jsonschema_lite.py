"""Validation for the JSON Schema subset used by tasks and tools.

The jsonschema package is not a dependency. Unsupported keywords are rejected
when a suite is loaded, so a task can never appear validated while some of its
constraints were silently ignored.
"""

from __future__ import annotations

import math
import re
from typing import Any

ANNOTATIONS = {"description", "title", "default", "examples"}
SUPPORTED = ANNOTATIONS | {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "allOf",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "pattern",
    "uniqueItems",
}


def equal(a: Any, b: Any) -> bool:
    """Compare JSON values recursively, keeping booleans distinct from numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and bool(a == b)


def check_schema(schema: Any) -> None:
    """Reject schemas this validator cannot enforce before any model is called."""
    if not isinstance(schema, dict):
        raise ValueError("JSON schema must be an object")
    unknown = set(schema) - SUPPORTED
    if unknown:
        raise ValueError(f"unsupported JSON schema keywords: {sorted(unknown)}")
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        raise ValueError("schema properties must be an object")
    for sub in props.values():
        check_schema(sub)
    for key in ("items", "additionalProperties"):
        if key in schema:
            if key == "additionalProperties" and isinstance(schema[key], bool):
                continue
            check_schema(schema[key])
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            if not isinstance(schema[key], list) or not schema[key]:
                raise ValueError(f"{key} must be a non-empty list")
            for sub in schema[key]:
                check_schema(sub)
    if "pattern" in schema:
        re.compile(schema["pattern"])
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else types
    allowed = {"object", "array", "string", "integer", "number", "boolean", "null"}
    if any(t not in allowed for t in types):
        raise ValueError(f"unknown schema type: {types}")


def _is_type(value: Any, kind: str) -> bool:
    """Apply JSON type rules; Python's bool is a subclass of int and needs exclusion."""
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, bool)
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(value):
            return False
        return kind == "number" or float(value).is_integer()
    return isinstance(value, {"object": dict, "array": list, "string": str}[kind])


def validate(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return all violations so an agent can correct its output in one retry."""
    errors: list[str] = []
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, k) for k in kinds):
            return [f"{path}: expected {' or '.join(kinds)}"]
    if "enum" in schema and not any(equal(value, x) for x in schema["enum"]):
        errors.append(f"{path}: value is not one of {schema['enum']}")
    if "const" in schema and not equal(value, schema["const"]):
        errors.append(f"{path}: expected {schema['const']!r}")
    for sub in schema.get("allOf", []):
        errors.extend(validate(value, sub, path))
    if "anyOf" in schema and not any(not validate(value, s, path) for s in schema["anyOf"]):
        errors.append(f"{path}: does not match any allowed schema")
    if "oneOf" in schema and sum(not validate(value, s, path) for s in schema["oneOf"]) != 1:
        errors.append(f"{path}: must match exactly one allowed schema")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field {key}")
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                errors.extend(validate(item, props[key], f"{path}.{key}"))
            elif extra is False:
                errors.append(f"{path}: unexpected field {key}")
            elif isinstance(extra, dict):
                errors.extend(validate(item, extra, f"{path}.{key}"))
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: too many items")
        if schema.get("uniqueItems"):
            if any(equal(value[i], value[j]) for i in range(len(value)) for j in range(i)):
                errors.append(f"{path}: items must be unique")
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: string is too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: string is too long")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: string does not match {schema['pattern']}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        checks = [
            ("minimum", lambda x: value < x),
            ("maximum", lambda x: value > x),
            ("exclusiveMinimum", lambda x: value <= x),
            ("exclusiveMaximum", lambda x: value >= x),
        ]
        for key, fails in checks:
            if key in schema and fails(schema[key]):
                errors.append(f"{path}: violates {key} {schema[key]}")
    return errors
