"""Named, reproducible inputs for `tool-agent run --scenario ID` (apps/tool-agent/scenarios.json).

A scenario is one CLI command with fixed arguments plus the output a healthy run
must produce. The fault injector (Phase 3) runs scenarios and uses the
expectation check to tell a healthy run from a wrong-output one.

`expect` operators (all must hold):
  contains  {field: [needle, ...]}  string field: case-insensitive substring;
                                    list field: element membership
  equals    {field: value}          exact JSON equality (1 != true)
  length    {field: n}              len(field) == n
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rca_tool_agent.config import APP_ROOT

SCENARIOS_FILE = APP_ROOT / "scenarios.json"

# command -> required string arguments
COMMANDS: Mapping[str, tuple[str, ...]] = {"seed": (), "ask": ("question",)}
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_SCENARIO_KEYS = {"id", "description", "command", "expect"}
_OPERATORS = {"contains", "equals", "length"}


class ScenarioError(ValueError):
    """The scenarios file is invalid or the scenario id is unknown."""


@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    command: str
    args: Mapping[str, str] = field(default_factory=dict)
    expect: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def _parse_expect(sid: str, raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ScenarioError(f"scenario {sid!r}: expect must be an object")
    unknown = set(raw) - _OPERATORS
    if unknown:
        raise ScenarioError(f"scenario {sid!r}: unknown expect operator(s) {sorted(unknown)}")
    for op, checks in raw.items():
        if not isinstance(checks, dict) or not checks:
            raise ScenarioError(f"scenario {sid!r}: expect.{op} must be a non-empty object")
        for name, value in checks.items():
            if op == "contains" and not (
                isinstance(value, list) and all(isinstance(v, str) for v in value)
            ):
                raise ScenarioError(f"scenario {sid!r}: expect.contains.{name} must be strings")
            if op == "length" and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ScenarioError(f"scenario {sid!r}: expect.length.{name} must be an int >= 0")
    if not raw:
        raise ScenarioError(f"scenario {sid!r}: expect needs at least one check")
    return {op: dict(checks) for op, checks in raw.items()}


def _parse_scenario(raw: Any) -> Scenario:
    if not isinstance(raw, dict):
        raise ScenarioError("each scenario must be an object")
    sid = raw.get("id")
    if not isinstance(sid, str) or not _ID.match(sid):
        raise ScenarioError(f"invalid scenario id {sid!r} (lowercase letters, digits, '-')")
    command = raw.get("command")
    if not isinstance(command, str) or command not in COMMANDS:
        raise ScenarioError(f"scenario {sid!r}: unknown command {command!r}")
    required = COMMANDS[command]
    unknown = set(raw) - _SCENARIO_KEYS - set(required)
    if unknown:
        raise ScenarioError(f"scenario {sid!r}: unknown key(s) {sorted(unknown)}")
    args: dict[str, str] = {}
    for name in required:
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ScenarioError(f"scenario {sid!r}: {name!r} must be a non-empty string")
        args[name] = value
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ScenarioError(f"scenario {sid!r}: description must be a string")
    expect = _parse_expect(sid, raw.get("expect"))
    return Scenario(sid, description, command, args, expect)


def load_scenarios(path: Path = SCENARIOS_FILE) -> dict[str, Scenario]:
    """All scenarios by id, in file order."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ScenarioError(f"cannot read scenarios file {path}: {err}") from err
    items = data.get("scenarios") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ScenarioError(f"{path}: expected an object with a 'scenarios' list")
    scenarios: dict[str, Scenario] = {}
    for raw in items:
        scenario = _parse_scenario(raw)
        if scenario.id in scenarios:
            raise ScenarioError(f"duplicate scenario id {scenario.id!r}")
        scenarios[scenario.id] = scenario
    return scenarios


def _normalize(value: Any) -> Any:
    """Integral floats as ints, so 42.0 == 42 as in JavaScript (the TS app agrees)."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_normalize(value), sort_keys=True, ensure_ascii=False)


def _check_contains(name: str, actual: Any, needles: list[str]) -> list[str]:
    if isinstance(actual, str):
        low = actual.lower()
        return [f"{name} does not contain {n!r}" for n in needles if n.lower() not in low]
    if isinstance(actual, (list, tuple)):
        return [f"{name} has no element {n!r}" for n in needles if n not in actual]
    return [f"{name} is not a string or list"]


def check_expectations(
    expect: Mapping[str, Mapping[str, Any]], result: Mapping[str, Any]
) -> list[str]:
    """Human-readable failures; empty when the result meets every expectation."""
    failures: list[str] = []
    for op, checks in expect.items():
        for name, expected in checks.items():
            if name not in result:
                failures.append(f"{name} missing from result")
                continue
            actual = result[name]
            if op == "contains":
                failures += _check_contains(name, actual, expected)
            elif op == "equals" and _canonical(actual) != _canonical(expected):
                failures.append(f"{name} is {_canonical(actual)}, expected {_canonical(expected)}")
            elif op == "length":
                if not isinstance(actual, (str, list, tuple)):
                    failures.append(f"{name} has no length")
                elif len(actual) != expected:
                    failures.append(f"{name} has length {len(actual)}, expected {expected}")
    return failures
