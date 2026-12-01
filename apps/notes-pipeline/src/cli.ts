#!/usr/bin/env node
// Command line:  notes-pipeline run <transcript-id | path/to/file.txt>  |  run --scenario ID  |  run --list
//
// `run --scenario ID` runs a named input from apps/notes-pipeline/scenarios.json and adds
// `scenario`, `expectation_met` and `expectation_failures` to the JSON (exit 2 for an
// unknown scenario).
//
// One trace per run; its id is printed (JSON on stdout) so the fault injector and
// the RCA agent can find it. Exit code 1 if the run failed (the trace is still flushed).

import { realpathSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { SpanKind } from "@opentelemetry/api";
import { type Settings, settingsFromEnv } from "./config.ts";
import { createLlm } from "./llm.ts";
import { runPipeline } from "./pipeline.ts";
import { checkExpectations, loadScenarios, type Scenario, ScenarioError } from "./scenarios.ts";
import {
  codeAttributes,
  errorMessage,
  initTelemetry,
  located,
  log,
  recordError,
  tracer,
} from "./telemetry.ts";

export const USAGE =
  "usage: notes-pipeline run <transcript-id | path/to/file.txt>\n" +
  "       notes-pipeline run --scenario ID\n" +
  "       notes-pipeline run --list";

export class UsageError extends Error {
  override name = "UsageError";
}

export interface RunCommand {
  readonly command: "run";
  readonly transcript: string;
}

export type Command =
  RunCommand | { readonly command: "scenario"; readonly id: string } | { readonly command: "list" };

export function parseCommand(argv: readonly string[]): Command {
  const { positionals, values } = parseArgs({
    args: [...argv],
    allowPositionals: true,
    strict: true,
    options: { scenario: { type: "string" }, list: { type: "boolean" } },
  });
  const [command, transcript, ...rest] = positionals;
  if (command !== "run" || rest.length > 0) throw new UsageError(USAGE);
  const modes = [transcript !== undefined, values.scenario !== undefined, values.list === true];
  if (modes.filter(Boolean).length !== 1) throw new UsageError(USAGE);
  if (values.list) return { command: "list" };
  if (values.scenario !== undefined) {
    if (!values.scenario) throw new UsageError(USAGE);
    return { command: "scenario", id: values.scenario };
  }
  if (!transcript) throw new UsageError(USAGE);
  return { command, transcript };
}

export type JsonResult = Record<string, unknown>;

/** The plain command a scenario stands for. */
export function scenarioCommand(scenario: Scenario): RunCommand {
  const transcript = scenario.args.transcript;
  if (!transcript) throw new ScenarioError(`scenario '${scenario.id}' has no transcript`);
  return { command: "run", transcript };
}

export function withExpectations(scenario: Scenario, code: number, result: JsonResult): JsonResult {
  const failures = code !== 0 ? ["command failed"] : checkExpectations(scenario.expect, result);
  return {
    ...result,
    scenario: scenario.id,
    expectation_met: failures.length === 0,
    expectation_failures: failures,
  };
}

/** Run one command inside a root span; returns [exit code, JSON result]. */
export const runCommand = located(async function runCommand(
  cmd: RunCommand,
  settingsFactory: () => Settings = settingsFromEnv,
  scenario?: Scenario,
): Promise<[number, JsonResult]> {
  const attributes = {
    "notes.command": cmd.command,
    ...(scenario ? { "notes.scenario": scenario.id } : {}),
    ...codeAttributes(runCommand),
  };
  // a CLI run: no inbound request, so the root span is INTERNAL
  return tracer.startActiveSpan(
    `notes-pipeline ${cmd.command}`,
    { kind: SpanKind.INTERNAL, attributes },
    async (root): Promise<[number, JsonResult]> => {
      const traceId = root.spanContext().traceId;
      try {
        const settings = settingsFactory();
        const llm = createLlm(settings);
        const result = await runPipeline(settings, llm, cmd.transcript);
        return [0, { trace_id: traceId, ...toJson(result) }];
      } catch (err) {
        recordError(root, err);
        log.error(`notes-pipeline ${cmd.command} failed: ${errorMessage(err)}`);
        return [1, { trace_id: traceId, error: errorMessage(err) }];
      } finally {
        root.end();
      }
    },
  );
});

function toJson(result: Awaited<ReturnType<typeof runPipeline>>): JsonResult {
  return {
    transcript_id: result.transcriptId,
    title: result.title,
    summary: result.summary,
    actions: result.actions,
    stored: result.stored,
    notified: result.notified,
  };
}

export async function main(argv: readonly string[] = process.argv.slice(2)): Promise<number> {
  let cmd: Command;
  try {
    cmd = parseCommand(argv);
  } catch (err) {
    process.stderr.write(`${err instanceof UsageError ? err.message : `${errorMessage(err)}\n${USAGE}`}\n`);
    return 2;
  }
  let run: RunCommand;
  let scenario: Scenario | undefined;
  try {
    if (cmd.command === "list") {
      process.stdout.write(`${JSON.stringify(scenarioListing(), null, 2)}\n`);
      return 0;
    }
    if (cmd.command === "scenario") {
      scenario = resolveScenario(cmd.id);
      run = scenarioCommand(scenario);
    } else {
      run = cmd;
    }
  } catch (err) {
    if (!(err instanceof ScenarioError)) throw err;
    process.stderr.write(`notes-pipeline: ${err.message}\n`);
    return 2;
  }
  const telemetry = initTelemetry();
  let code: number;
  let result: JsonResult;
  try {
    [code, result] = await runCommand(run, settingsFromEnv, scenario);
  } finally {
    await telemetry.shutdown();
  }
  if (scenario) result = withExpectations(scenario, code, result);
  process.stdout.write(`${JSON.stringify(result)}\n`);
  return code;
}

function scenarioListing(): JsonResult[] {
  return [...loadScenarios().values()].map((s) => ({
    id: s.id,
    command: s.command,
    description: s.description,
  }));
}

function resolveScenario(id: string): Scenario {
  const scenarios = loadScenarios();
  const scenario = scenarios.get(id);
  if (!scenario) {
    const known = [...scenarios.keys()].join(", ") || "none";
    throw new ScenarioError(`unknown scenario '${id}' (known: ${known})`);
  }
  return scenario;
}

function isEntryPoint(): boolean {
  const script = process.argv[1];
  if (!script) return false;
  try {
    return import.meta.url === pathToFileURL(realpathSync(script)).href;
  } catch {
    return false;
  }
}

if (isEntryPoint()) {
  process.exitCode = await main();
}
