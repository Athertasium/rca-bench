// Named, reproducible inputs for `notes-pipeline run --scenario ID` (apps/notes-pipeline/scenarios.json).
//
// A scenario is one CLI command with fixed arguments plus the output a healthy run must
// produce. The fault injector (Phase 3) runs scenarios and uses the expectation check to
// tell a healthy run from a wrong-output one. Same format as the Python apps.
//
// `expect` operators (all must hold):
//   contains  {field: [needle, ...]}  string field: case-insensitive substring;
//                                     array field: element membership
//   equals    {field: value}          exact JSON equality (1 !== true)
//   length    {field: n}              field.length === n

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export const SCENARIOS_FILE = fileURLToPath(new URL("../scenarios.json", import.meta.url));

/** command -> required string arguments */
const COMMANDS: Readonly<Record<string, readonly string[]>> = { run: ["transcript"] };
const ID = /^[a-z0-9][a-z0-9-]{0,62}$/;
const SCENARIO_KEYS = new Set(["id", "description", "command", "expect"]);
const OPERATORS = new Set(["contains", "equals", "length"]);

export class ScenarioError extends Error {
  override name = "ScenarioError";
}

export type Expect = Readonly<Record<string, Readonly<Record<string, unknown>>>>;

export interface Scenario {
  readonly id: string;
  readonly description: string;
  readonly command: string;
  readonly args: Readonly<Record<string, string>>;
  readonly expect: Expect;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseExpect(sid: string, raw: unknown): Expect {
  if (!isObject(raw)) throw new ScenarioError(`scenario '${sid}': expect must be an object`);
  for (const [op, checks] of Object.entries(raw)) {
    if (!OPERATORS.has(op)) throw new ScenarioError(`scenario '${sid}': unknown expect operator '${op}'`);
    if (!isObject(checks) || Object.keys(checks).length === 0) {
      throw new ScenarioError(`scenario '${sid}': expect.${op} must be a non-empty object`);
    }
    for (const [name, value] of Object.entries(checks)) {
      if (op === "contains" && !(Array.isArray(value) && value.every((v) => typeof v === "string"))) {
        throw new ScenarioError(`scenario '${sid}': expect.contains.${name} must be strings`);
      }
      if (op === "length" && !(Number.isInteger(value) && (value as number) >= 0)) {
        throw new ScenarioError(`scenario '${sid}': expect.length.${name} must be an int >= 0`);
      }
    }
  }
  if (Object.keys(raw).length === 0)
    throw new ScenarioError(`scenario '${sid}': expect needs at least one check`);
  return raw as Expect;
}

function parseScenario(raw: unknown): Scenario {
  if (!isObject(raw)) throw new ScenarioError("each scenario must be an object");
  const sid = raw.id;
  if (typeof sid !== "string" || !ID.test(sid)) {
    throw new ScenarioError(`invalid scenario id ${JSON.stringify(sid)} (lowercase letters, digits, '-')`);
  }
  const command = raw.command;
  const required = typeof command === "string" ? COMMANDS[command] : undefined;
  if (typeof command !== "string" || !required) {
    throw new ScenarioError(`scenario '${sid}': unknown command ${JSON.stringify(command)}`);
  }
  const unknown = Object.keys(raw).filter((k) => !SCENARIO_KEYS.has(k) && !required.includes(k));
  if (unknown.length > 0) throw new ScenarioError(`scenario '${sid}': unknown key(s) ${unknown.join(", ")}`);
  const args: Record<string, string> = {};
  for (const name of required) {
    const value = raw[name];
    if (typeof value !== "string" || !value.trim()) {
      throw new ScenarioError(`scenario '${sid}': '${name}' must be a non-empty string`);
    }
    args[name] = value;
  }
  const description = raw.description ?? "";
  if (typeof description !== "string")
    throw new ScenarioError(`scenario '${sid}': description must be a string`);
  return { id: sid, description, command, args, expect: parseExpect(sid, raw.expect) };
}

/** All scenarios by id, in file order. */
export function loadScenarios(path: string = SCENARIOS_FILE): Map<string, Scenario> {
  let data: unknown;
  try {
    data = JSON.parse(readFileSync(path, "utf8"));
  } catch (err) {
    throw new ScenarioError(`cannot read scenarios file ${path}: ${(err as Error).message}`);
  }
  const items = isObject(data) ? data.scenarios : undefined;
  if (!Array.isArray(items)) throw new ScenarioError(`${path}: expected an object with a 'scenarios' list`);
  const scenarios = new Map<string, Scenario>();
  for (const raw of items) {
    const scenario = parseScenario(raw);
    if (scenarios.has(scenario.id)) throw new ScenarioError(`duplicate scenario id '${scenario.id}'`);
    scenarios.set(scenario.id, scenario);
  }
  return scenarios;
}

/** JSON with sorted object keys, so equality does not depend on key order. */
function canonical(value: unknown): string {
  return JSON.stringify(value, (_key, v: unknown) =>
    isObject(v) ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) : v,
  );
}

function checkContains(name: string, actual: unknown, needles: readonly string[]): string[] {
  if (typeof actual === "string") {
    const low = actual.toLowerCase();
    return needles
      .filter((n) => !low.includes(n.toLowerCase()))
      .map((n) => `${name} does not contain '${n}'`);
  }
  if (Array.isArray(actual)) {
    return needles.filter((n) => !actual.includes(n)).map((n) => `${name} has no element '${n}'`);
  }
  return [`${name} is not a string or list`];
}

/** Human-readable failures; empty when the result meets every expectation. */
export function checkExpectations(expect: Expect, result: Readonly<Record<string, unknown>>): string[] {
  const failures: string[] = [];
  for (const [op, checks] of Object.entries(expect)) {
    for (const [name, expected] of Object.entries(checks)) {
      if (!Object.hasOwn(result, name)) {
        failures.push(`${name} missing from result`);
        continue;
      }
      const actual = result[name];
      if (op === "contains") {
        failures.push(...checkContains(name, actual, expected as string[]));
      } else if (op === "equals" && canonical(actual) !== canonical(expected)) {
        failures.push(`${name} is ${canonical(actual)}, expected ${canonical(expected)}`);
      } else if (op === "length") {
        const len = typeof actual === "string" || Array.isArray(actual) ? actual.length : undefined;
        if (len === undefined) failures.push(`${name} has no length`);
        else if (len !== expected) failures.push(`${name} has length ${len}, expected ${String(expected)}`);
      }
    }
  }
  return failures;
}
