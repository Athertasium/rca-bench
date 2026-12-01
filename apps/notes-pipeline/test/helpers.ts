// Test helpers: in-memory OTel exporters, a real mock-llm process, a throwaway Postgres DB.

import { type ChildProcess, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { createServer } from "node:net";
import path from "node:path";
import { logs, trace } from "@opentelemetry/api";
import {
  InMemoryLogRecordExporter,
  LoggerProvider,
  type ReadableLogRecord,
  SimpleLogRecordProcessor,
} from "@opentelemetry/sdk-logs";
import {
  InMemorySpanExporter,
  type ReadableSpan,
  SimpleSpanProcessor,
  TracerProvider,
} from "@opentelemetry/sdk-trace";
import pg from "pg";
import { defaultSettings, type Settings } from "../src/config.ts";
import { installContextManager, log, REPO_ROOT, SCOPE } from "../src/telemetry.ts";

// --- telemetry -----------------------------------------------------------------------------

const spanExporter = new InMemorySpanExporter();
const logExporter = new InMemoryLogRecordExporter();
installContextManager();
trace.setGlobalTracerProvider(
  new TracerProvider({ spanProcessors: [new SimpleSpanProcessor({ exporter: spanExporter })] }),
);
logs.setGlobalLoggerProvider(
  new LoggerProvider({ processors: [new SimpleLogRecordProcessor({ exporter: logExporter })] }),
);
log.quiet();

export function finishedSpans(): ReadableSpan[] {
  return spanExporter.getFinishedSpans().filter((s) => s.instrumentationScope.name === SCOPE);
}

export function spansNamed(name: string): ReadableSpan[] {
  return finishedSpans().filter((s) => s.name === name);
}

export function oneSpan(name: string): ReadableSpan {
  const found = spansNamed(name);
  if (found.length !== 1) throw new Error(`expected one span ${name}, got ${found.length}`);
  return found[0] as ReadableSpan;
}

export function parentOf(span: ReadableSpan): ReadableSpan | undefined {
  const parentId = span.parentSpanContext?.spanId;
  return finishedSpans().find((s) => s.spanContext().spanId === parentId);
}

export function logRecords(): readonly ReadableLogRecord[] {
  return logExporter.getFinishedLogRecords();
}

export function resetTelemetry(): void {
  spanExporter.reset();
  logExporter.reset();
}

// --- mock-llm ------------------------------------------------------------------------------

export interface MockLlm {
  readonly baseUrl: string; // http://127.0.0.1:<port>
  setFaults(faults: readonly Record<string, unknown>[]): Promise<void>;
  stop(): Promise<void>;
}

function venvPython(): string | undefined {
  const candidates = [
    path.join(REPO_ROOT, ".venv", "Scripts", "python.exe"),
    path.join(REPO_ROOT, ".venv", "bin", "python"),
  ];
  return candidates.find((p) => existsSync(p));
}

export async function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

/** Start the real mock-llm (Python) with the notes-pipeline replies; undefined without a venv. */
export async function startMockLlm(): Promise<MockLlm | undefined> {
  const python = venvPython();
  if (!python) return undefined;
  const port = await freePort();
  const config = [
    path.join(REPO_ROOT, "apps", "mock-llm", "responses"),
    path.join(REPO_ROOT, "apps", "notes-pipeline", "mock"),
  ].join(path.delimiter);
  const child: ChildProcess = spawn(python, ["-m", "rca_mock_llm.main"], {
    cwd: REPO_ROOT,
    env: { ...process.env, MOCK_LLM_HOST: "127.0.0.1", MOCK_LLM_PORT: String(port), MOCK_LLM_CONFIG: config },
    stdio: "ignore",
  });
  const baseUrl = `http://127.0.0.1:${port}`;
  const deadline = Date.now() + 20_000;
  for (;;) {
    try {
      const res = await fetch(`${baseUrl}/v1/models`, { headers: { authorization: "Bearer k" } });
      if (res.ok) break;
    } catch {
      // not up yet
    }
    if (child.exitCode !== null || Date.now() > deadline) {
      child.kill();
      throw new Error(`mock-llm did not start (exit ${child.exitCode})`);
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  return {
    baseUrl,
    async setFaults(faults) {
      const res = await fetch(`${baseUrl}/_admin/faults`, {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(faults),
      });
      if (!res.ok) throw new Error(`setting faults failed: ${res.status} ${await res.text()}`);
      await fetch(`${baseUrl}/_admin/reset`, { method: "POST" });
    },
    async stop() {
      child.kill();
      await new Promise((r) => child.once("exit", r).once("error", r));
    },
  };
}

// --- Postgres -------------------------------------------------------------------------------

export const ADMIN_DSN = process.env.DATABASE_URL ?? "postgresql://rca:rca@127.0.0.1:5432/rca";

export interface TestDb {
  readonly dsn: string;
  drop(): Promise<void>;
}

/** A fresh database; undefined if Postgres is not reachable. */
export async function createTestDb(): Promise<TestDb | undefined> {
  const admin = new pg.Client({ connectionString: ADMIN_DSN, connectionTimeoutMillis: 3_000 });
  try {
    await admin.connect();
  } catch {
    await admin.end().catch(() => undefined);
    return undefined;
  }
  const name = `rca_notes_test_${randomBytes(5).toString("hex")}`;
  await admin.query(`CREATE DATABASE ${name}`);
  const url = new URL(ADMIN_DSN);
  url.pathname = `/${name}`;
  return {
    dsn: url.toString(),
    async drop() {
      await admin.query(`DROP DATABASE IF EXISTS ${name} WITH (FORCE)`);
      await admin.end();
    },
  };
}

export function testSettings(mock: MockLlm, overrides: Partial<Settings> = {}): Settings {
  return defaultSettings({
    llmBaseUrl: `${mock.baseUrl}/v1`,
    webhookUrl: `${mock.baseUrl}/stub/notes-webhook`,
    llmMaxBackoffMs: 20,
    llmTimeoutMs: 5_000,
    ...overrides,
  });
}
