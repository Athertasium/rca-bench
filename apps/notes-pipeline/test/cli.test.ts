import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, test } from "node:test";
import { SpanStatusCode } from "@opentelemetry/api";
import { parseCommand, runCommand, UsageError } from "../src/cli.ts";
import { ConfigError } from "../src/config.ts";
import { buildResource, gitRevision } from "../src/telemetry.ts";
import { oneSpan, resetTelemetry } from "./helpers.ts";

const CLI = fileURLToPath(new URL("../src/cli.ts", import.meta.url));

describe("cli", () => {
  test("parses `run <transcript>`", () => {
    assert.deepEqual(parseCommand(["run", "launch-review"]), { command: "run", transcript: "launch-review" });
    for (const bad of [[], ["run"], ["ask", "x"], ["run", "a", "b"]]) {
      assert.throws(() => parseCommand(bad), UsageError);
    }
    assert.throws(() => parseCommand(["run", "x", "--verbose"]));
  });

  test("a failure is recorded on the root span and returned as JSON", async () => {
    resetTelemetry();
    const [code, result] = await runCommand({ command: "run", transcript: "x" }, () => {
      throw new ConfigError("NOTES_MAX_TOKENS must be an integer");
    });
    assert.equal(code, 1);
    assert.match(String(result.error), /^ConfigError: NOTES_MAX_TOKENS/);
    const root = oneSpan("notes-pipeline run");
    assert.equal(root.status.code, SpanStatusCode.ERROR);
    assert.equal(root.attributes["error.type"], "ConfigError");
    assert.equal(root.attributes["code.function.name"], "cli.runCommand");
    assert.equal(root.events[0]?.attributes?.["exception.escaped"], true);
  });

  test("bad usage exits 2 without starting telemetry", () => {
    const res = spawnSync(process.execPath, [CLI, "ask"], { encoding: "utf8" });
    assert.equal(res.status, 2);
    assert.match(res.stderr, /usage: notes-pipeline run/);
    assert.equal(res.stdout, "");
  });

  test("a failed run still prints JSON with the trace id and exits 1", () => {
    const res = spawnSync(process.execPath, [CLI, "run", "no-such-meeting"], {
      encoding: "utf8",
      env: {
        ...process.env,
        OTEL_EXPORTER_OTLP_ENDPOINT: "http://127.0.0.1:1",
        OTEL_EXPORTER_OTLP_TIMEOUT: "500",
      },
      timeout: 30_000,
    });
    assert.equal(res.status, 1, res.stderr);
    const out = JSON.parse(res.stdout) as { trace_id: string; error: string };
    assert.match(out.trace_id, /^[0-9a-f]{32}$/);
    assert.match(out.error, /ENOENT/);
    assert.match(res.stderr, /telemetry: could not export/); // collector down is only a warning
  });
});

describe("resource", () => {
  test("attributes from env", () => {
    const attrs = buildResource({
      NOTES_SERVICE_VERSION: "1.2.3-bad",
      DEPLOYMENT_ID: "deploy-9",
      DEPLOYMENT_ENVIRONMENT: "bench",
      RCA_GIT_SHA: "abc123",
    }).attributes;
    assert.equal(attrs["service.name"], "notes-pipeline");
    assert.equal(attrs["service.version"], "1.2.3-bad");
    assert.equal(attrs["deployment.id"], "deploy-9");
    assert.equal(attrs["deployment.environment.name"], "bench");
    assert.equal(attrs["vcs.ref.head.revision"], "abc123");
  });

  test("defaults: package version, git HEAD", () => {
    const attrs = buildResource({}).attributes;
    assert.equal(attrs["service.version"], "1.0.0");
    assert.equal(attrs["deployment.environment.name"], "dev");
    assert.equal(attrs["deployment.id"], undefined);
    assert.match(String(gitRevision({})), /^[0-9a-f]{40}$/);
  });
});
