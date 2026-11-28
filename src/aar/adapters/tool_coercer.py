"""Deterministic, schema-driven tool-call argument type coercion.

Phase 1 benchmarks proved that some local XML tool-call parsers (notably Kapitsa v0.2.40
for Qwen3.5) stringify boolean, numeric, and nested JSON arguments—for example
returning ``"notify_oncall": "True"`` instead of JSON ``true``.

This module inspects the OpenAI ``tools`` JSON Schema definitions passed in the
request and safely coerces only fields whose schema expects non-string types,
leaving string fields strictly untouched and recording audit metadata.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import BaseModel, Field

from aar.adapters.base import ToolCall

_INT_STR_RE = re.compile(r"^[+-]?\d+$")


class CoercedField(BaseModel):
    """Audit record for a single coerced tool-call argument value."""

    tool: str
    call_id: str
    field: str
    from_type: str
    to_type: str


class CoercionResult(BaseModel):
    """Result of coercing a tool-call arguments mapping."""

    arguments: dict[str, Any] = Field(default_factory=dict)
    coerced_fields: list[CoercedField] = Field(default_factory=list)


def extract_tool_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map tool function names to their JSON Schema ``parameters`` object."""
    if not tools:
        return {}
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name and isinstance(params, dict):
            schemas[name] = params
    return schemas


def _resolve_schema_types(schema: dict[str, Any]) -> tuple[set[str], list[dict[str, Any]]]:
    """Return all declared JSON Schema type names and branch subschemas."""
    types: set[str] = set()
    branches: list[dict[str, Any]] = []

    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        types.add(raw_type)
    elif isinstance(raw_type, list):
        for item in raw_type:
            if isinstance(item, str):
                types.add(item)

    for combiner in ("anyOf", "oneOf"):
        sub = schema.get(combiner)
        if isinstance(sub, list):
            for entry in sub:
                if isinstance(entry, dict):
                    branches.append(entry)
                    sub_types, _ = _resolve_schema_types(entry)
                    types.update(sub_types)

    return types, branches


def _find_branch_for_type(
    schema: dict[str, Any],
    branches: list[dict[str, Any]],
    target_type: str,
) -> dict[str, Any]:
    raw_type = schema.get("type")
    if raw_type == target_type or (isinstance(raw_type, list) and target_type in raw_type):
        return schema
    for branch in branches:
        b_type = branch.get("type")
        if b_type == target_type or (isinstance(b_type, list) and target_type in b_type):
            return branch
    return schema


def _coerce_value(
    value: Any,
    schema: dict[str, Any] | None,
    *,
    tool: str,
    call_id: str,
    path: str,
    audit: list[CoercedField],
) -> Any:
    if not isinstance(schema, dict):
        return value

    allowed_types, branches = _resolve_schema_types(schema)
    if not allowed_types:
        # Schema may omit explicit "type" but specify "properties" or "items"
        if isinstance(schema.get("properties"), dict):
            allowed_types.add("object")
        elif isinstance(schema.get("items"), dict):
            allowed_types.add("array")
        else:
            return value

    # Handle string values: never coerce if "string" is an accepted schema type.
    if isinstance(value, str):
        if "string" in allowed_types:
            return value

        stripped = value.strip()

        if "null" in allowed_types and stripped.lower() in {"null", "none"}:
            audit.append(
                CoercedField(
                    tool=tool,
                    call_id=call_id,
                    field=path,
                    from_type="str",
                    to_type="null",
                )
            )
            return None

        if "boolean" in allowed_types:
            lowered = stripped.lower()
            if lowered == "true":
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="bool",
                    )
                )
                return True
            if lowered == "false":
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="bool",
                    )
                )
                return False

        if "integer" in allowed_types:
            if _INT_STR_RE.match(stripped):
                coerced_int = int(stripped)
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="int",
                    )
                )
                return coerced_int
            try:
                as_float = float(stripped)
            except ValueError:
                as_float = math.nan
            if math.isfinite(as_float) and as_float.is_integer():
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="int",
                    )
                )
                return int(as_float)

        if "number" in allowed_types:
            if _INT_STR_RE.match(stripped):
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="int",
                    )
                )
                return int(stripped)
            try:
                as_float = float(stripped)
            except ValueError:
                as_float = math.nan
            if math.isfinite(as_float):
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="float",
                    )
                )
                return as_float

        if "array" in allowed_types or "object" in allowed_types:
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return value
            if isinstance(parsed, list) and "array" in allowed_types:
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="list",
                    )
                )
                arr_schema = _find_branch_for_type(schema, branches, "array")
                return _coerce_array_items(
                    parsed, arr_schema, tool=tool, call_id=call_id, path=path, audit=audit
                )
            if isinstance(parsed, dict) and "object" in allowed_types:
                audit.append(
                    CoercedField(
                        tool=tool,
                        call_id=call_id,
                        field=path,
                        from_type="str",
                        to_type="dict",
                    )
                )
                obj_schema = _find_branch_for_type(schema, branches, "object")
                return _coerce_object_properties(
                    parsed, obj_schema, tool=tool, call_id=call_id, path=path, audit=audit
                )

        return value

    # Handle float -> int when schema strictly expects integer (not number)
    if (
        isinstance(value, float)
        and "integer" in allowed_types
        and "number" not in allowed_types
        and math.isfinite(value)
        and value.is_integer()
    ):
        audit.append(
            CoercedField(
                tool=tool,
                call_id=call_id,
                field=path,
                from_type="float",
                to_type="int",
            )
        )
        return int(value)

    # Recurse into lists and dicts
    if isinstance(value, list) and "array" in allowed_types:
        arr_schema = _find_branch_for_type(schema, branches, "array")
        return _coerce_array_items(
            value, arr_schema, tool=tool, call_id=call_id, path=path, audit=audit
        )

    if isinstance(value, dict) and "object" in allowed_types:
        obj_schema = _find_branch_for_type(schema, branches, "object")
        return _coerce_object_properties(
            value, obj_schema, tool=tool, call_id=call_id, path=path, audit=audit
        )

    return value


def _coerce_array_items(
    items: list[Any],
    schema: dict[str, Any],
    *,
    tool: str,
    call_id: str,
    path: str,
    audit: list[CoercedField],
) -> list[Any]:
    item_schema = schema.get("items")
    if not isinstance(item_schema, dict):
        return list(items)
    result: list[Any] = []
    for idx, elem in enumerate(items):
        elem_path = f"{path}[{idx}]" if path else f"[{idx}]"
        result.append(
            _coerce_value(
                elem,
                item_schema,
                tool=tool,
                call_id=call_id,
                path=elem_path,
                audit=audit,
            )
        )
    return result


def _coerce_object_properties(
    obj: dict[str, Any],
    schema: dict[str, Any],
    *,
    tool: str,
    call_id: str,
    path: str,
    audit: list[CoercedField],
) -> dict[str, Any]:
    properties = schema.get("properties")
    prop_map = properties if isinstance(properties, dict) else {}
    additional = schema.get("additionalProperties")
    additional_schema = additional if isinstance(additional, dict) else None

    result: dict[str, Any] = {}
    for key, val in obj.items():
        field_path = f"{path}.{key}" if path else str(key)
        field_schema = prop_map.get(key)
        if not isinstance(field_schema, dict):
            field_schema = additional_schema
        result[key] = _coerce_value(
            val,
            field_schema,
            tool=tool,
            call_id=call_id,
            path=field_path,
            audit=audit,
        )
    return result


def coerce_tool_arguments(
    arguments: dict[str, Any],
    parameters_schema: dict[str, Any] | None,
    *,
    tool_name: str = "",
    call_id: str = "call_1",
) -> CoercionResult:
    """Coerce a single tool call's argument mapping against its JSON Schema."""
    if not isinstance(arguments, dict) or not isinstance(parameters_schema, dict):
        return CoercionResult(arguments=dict(arguments) if isinstance(arguments, dict) else {})
    audit: list[CoercedField] = []
    coerced = _coerce_object_properties(
        arguments,
        parameters_schema,
        tool=tool_name,
        call_id=call_id,
        path="",
        audit=audit,
    )
    return CoercionResult(arguments=coerced, coerced_fields=audit)


def coerce_tool_calls(
    tool_calls: list[ToolCall],
    tools: list[dict[str, Any]] | None,
) -> tuple[list[ToolCall], list[dict[str, Any]]]:
    """Coerce a list of ``ToolCall`` objects using OpenAI ``tools`` JSON Schemas.

    Returns ``(coerced_tool_calls, coerced_fields_audit)`` where each audit entry
    is a JSON-serializable dict suitable for telemetry and response metadata.
    """
    if not tool_calls or not tools:
        return list(tool_calls), []

    schemas = extract_tool_schemas(tools)
    if not schemas:
        return list(tool_calls), []

    coerced_calls: list[ToolCall] = []
    all_audit: list[dict[str, Any]] = []

    for tc in tool_calls:
        schema = schemas.get(tc.name)
        if schema is None:
            coerced_calls.append(tc)
            continue
        res = coerce_tool_arguments(
            tc.arguments,
            schema,
            tool_name=tc.name,
            call_id=tc.id,
        )
        coerced_calls.append(
            ToolCall(id=tc.id, name=tc.name, arguments=res.arguments)
        )
        all_audit.extend(entry.model_dump() for entry in res.coerced_fields)

    return coerced_calls, all_audit


__all__ = [
    "CoercedField",
    "CoercionResult",
    "coerce_tool_arguments",
    "coerce_tool_calls",
    "extract_tool_schemas",
]
