"""JSON schema helpers for tool-calling APIs."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel


def _inline(node: Any, defs: Mapping[str, Any], stack: tuple[str, ...] = ()) -> Any:
    """Replace `$ref`s by their definitions and drop schema titles (not property names)."""
    if isinstance(node, list):
        return [_inline(v, defs, stack) for v in node]
    if not isinstance(node, dict):
        return node
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        name = ref.removeprefix("#/$defs/")
        if name in stack:
            raise ValueError(f"recursive schema reference {' -> '.join((*stack, name))}")
        target = _inline(copy.deepcopy(defs[name]), defs, (*stack, name))
        extra = {k: _inline(v, defs, stack) for k, v in node.items() if k != "$ref"}
        return {**target, **extra}
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("$defs", "title"):
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _inline(sub, defs, stack) for name, sub in value.items()}
        else:
            out[key] = _inline(value, defs, stack)
    return out


def inline_refs(schema: Mapping[str, Any]) -> dict[str, Any]:
    """`schema` with every `#/$defs/...` reference replaced by its definition."""
    inlined: dict[str, Any] = _inline(dict(schema), schema.get("$defs", {}))
    return inlined


def tool_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """A pydantic model as a self-contained tool input schema."""
    return inline_refs(model.model_json_schema(mode="validation"))
