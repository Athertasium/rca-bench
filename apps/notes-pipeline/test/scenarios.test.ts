// Scenario file loading, the expectation check, `run --scenario` / `run --list`, and every
// bundled scenario run against the real mock-llm + a throwaway DB (skips without them).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { after, before, describe, test } from "node:test";
import { parseCommand, runCommand, scenarioCommand, UsageError, withExpectations } from "../src/cli.ts";
import { checkExpectations, loadScenarios, type Scenario, ScenarioError } from "../src/scenarios.ts";
import {
  createTestDb,
  type MockLlm,
  oneSpan,
  resetTelemetry,
  startMockLlm,
  type TestDb,
  testSettings,
} from "./helpers.ts";

const CLI = fileURLToPath(new URL("../src/cli.ts", import.meta.url));

function writeScenarios(scenarios: unknown): string {
  const path = join(mkdtempSync(join(tmpdir(), "notes-scenarios-")), "scenarios.json");
  writeFileSync(path, JSON.stringify({ scenarios }));
  return path;
}

describe("scenario file", () => {
  test("the bundled file loads in order", () => {
    const scenarios = loadScenarios();
    assert.deepEqual([...scenarios.keys()], ["launch-review", "support-sync", "warehouse-retro"]);
    assert.deepEqual(scenarios.get("support-sync")?.args, { transcript: "support-sync" });
  });

  const invalid: [unknown, RegExp][] = [
    [{ id: "Bad Id", command: "run", transcript: "t" }, /invalid scenario id/],
    [{ id: "a", command: "ask", transcript: "t" }, /unknown command/],
    [{ id: "a", command: "run" }, /'transcript' must be a non-empty string/],
    [{ id: "a", command: "run", transcript: " " }, /non-empty string/],
    [{ id: "a", command: "run", transcript: "t", question: "q" }, /unknown key/],
    [{ id: "a", command: "run", transcript: "t", description: 3 }, /description must be a string/],
    [{ id: "a", command: "run", transcript: "t", expect: [] }, /expect must be an object/],
    [{ id: "a", command: "run", transcript: "t", expect: { regex: {} } }, /unknown expect operator/],
    [{ id: "a", command: "run", transcript: "t", expect: { equals: 1 } }, /non-empty object/],
    [{ id: "a", command: "run", transcript: "t", expect: { equals: {} } }, /non-empty object/],
    [{ id: "a", command: "run", transcript: "t", expect: {} }, /at least one check/],
    [{ id: "a", command: "run", transcript: "t" }, /expect must be an object/],
    [{ id: "a", command: "run", transcript: "t", expect: { contains: { x: "s" } } }, /must be strings/],
    [{ id: "a", command: "run", transcript: "t", expect: { length: { x: 1.5 } } }, /int >= 0/],
    [{ id: "a", command: "run", transcript: "t", expect: { length: { x: -1 } } }, /int >= 0/],
    ["nope", /must be an object/],
  ];
  for (const [raw, message] of invalid) {
    test(`rejects ${JSON.stringify(raw)}`, () => {
      assert.throws(
        () => loadScenarios(writeScenarios([raw])),
        (err: Error) => {
          assert.ok(err instanceof ScenarioError);
          assert.match(err.message, message);
          return true;
        },
      );
    });
  }

  test("duplicates, unreadable and malformed files", () => {
    const raw = { id: "a", command: "run", transcript: "t", expect: { equals: { x: 1 } } };
    assert.throws(() => loadScenarios(writeScenarios([raw, raw])), /duplicate/);
    assert.throws(() => loadScenarios(join(tmpdir(), "no-such-scenarios.json")), /cannot read/);
    const bad = writeScenarios([]);
    writeFileSync(bad, "{not json");
    assert.throws(() => loadScenarios(bad), /cannot read/);
    writeFileSync(bad, '{"scenarios": {}}');
    assert.throws(() => loadScenarios(bad), /'scenarios' list/);
  });
});

describe("expectations", () => {
  test("met", () => {
    const expect = {
      contains: { summary: ["DECEMBER 8"], tags: ["a"] },
      equals: { stored: true, meta: { b: 1, a: [1, 2] } },
      length: { actions: 2, summary: 11 },
    };
    const result = {
      summary: "December 8!",
      tags: ["a"],
      stored: true,
      meta: { a: [1, 2], b: 1 },
      actions: [1, 2],
    };
    assert.deepEqual(checkExpectations(expect, result), []);
  });

  test("failures are reported", () => {
    const expect = {
      contains: { summary: ["refund"], tags: ["b"], count: ["1"] },
      equals: { stored: 1, missing: 0 },
      length: { actions: 3, count: 1 },
    };
    const result = { summary: "no", tags: ["a"], count: 1, stored: true, actions: [] };
    assert.deepEqual(checkExpectations(expect, result), [
      "summary does not contain 'refund'",
      "tags has no element 'b'",
      "count is not a string or list",
      "stored is true, expected 1",
      "missing missing from result",
      "actions has length 0, expected 3",
      "count has no length",
    ]);
  });

  test("withExpectations marks failed commands", () => {
    const scenario: Scenario = {
      id: "s",
      description: "",
      command: "run",
      args: { transcript: "t" },
      expect: { equals: { x: 1 } },
    };
    assert.deepEqual(withExpectations(scenario, 1, { trace_id: "t" }), {
      trace_id: "t",
      scenario: "s",
      expectation_met: false,
      expectation_failures: ["command failed"],
    });
    assert.equal(withExpectations(scenario, 0, { x: 1 }).expectation_met, true);
    assert.throws(() => scenarioCommand({ ...scenario, args: {} }), ScenarioError);
  });
});

describe("cli", () => {
  test("parses run --scenario / run --list", () => {
    assert.deepEqual(parseCommand(["run", "--scenario", "support-sync"]), {
      command: "scenario",
      id: "support-sync",
    });
    assert.deepEqual(parseCommand(["run", "--list"]), { command: "list" });
    for (const bad of [
      ["run", "x", "--list"],
      ["run", "x", "--scenario", "y"],
      ["run", "--list", "--scenario", "y"],
      ["run", "--scenario", ""],
    ]) {
      assert.throws(() => parseCommand(bad), UsageError, JSON.stringify(bad));
    }
  });

  test("run --list prints the scenarios", () => {
    const res = spawnSync(process.execPath, [CLI, "run", "--list"], { encoding: "utf8" });
    assert.equal(res.status, 0, res.stderr);
    const listing = JSON.parse(res.stdout) as { id: string; command: string }[];
    assert.deepEqual(
      listing.map((s) => s.id),
      ["launch-review", "support-sync", "warehouse-retro"],
    );
  });

  test("an unknown scenario exits 2 without starting telemetry", () => {
    const res = spawnSync(process.execPath, [CLI, "run", "--scenario", "nope"], { encoding: "utf8" });
    assert.equal(res.status, 2);
    assert.match(res.stderr, /unknown scenario 'nope' \(known: launch-review/);
    assert.equal(res.stdout, "");
  });
});

describe("bundled scenarios against mock-llm + Postgres", () => {
  let mock: MockLlm | undefined;
  let db: TestDb | undefined;

  before(async () => {
    mock = await startMockLlm();
    db = await createTestDb();
  });

  after(async () => {
    await mock?.stop();
    await db?.drop();
  });

  test("every scenario is healthy", async (t) => {
    if (!mock) return t.skip("no Python venv for mock-llm (run `uv sync`)");
    if (!db) return t.skip("Postgres not reachable (run `docker compose up -d`)");
    const settings = testSettings(mock, { databaseUrl: db.dsn });
    for (const scenario of loadScenarios().values()) {
      resetTelemetry();
      const [code, result] = await runCommand(scenarioCommand(scenario), () => settings, scenario);
      const out = withExpectations(scenario, code, result);
      assert.equal(out.expectation_met, true, `${scenario.id}: ${JSON.stringify(out)}`);
      assert.equal(oneSpan("notes-pipeline run").attributes["notes.scenario"], scenario.id);
    }
  });
});
