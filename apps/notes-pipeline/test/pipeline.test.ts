// The pipeline end to end against the real mock-llm process and a throwaway Postgres DB.
// Skips (with a message) when the Python venv or Postgres is not available.

import assert from "node:assert/strict";
import { after, afterEach, before, describe, test } from "node:test";
import { SpanKind, SpanStatusCode } from "@opentelemetry/api";
import type { ReadableSpan } from "@opentelemetry/sdk-trace";
import pg from "pg";
import { runCommand } from "../src/cli.ts";
import { createLlm } from "../src/llm.ts";
import { runPipeline } from "../src/pipeline.ts";
import {
  createTestDb,
  finishedSpans,
  freePort,
  logRecords,
  type MockLlm,
  oneSpan,
  parentOf,
  resetTelemetry,
  spansNamed,
  startMockLlm,
  type TestDb,
  testSettings,
} from "./helpers.ts";

let mock: MockLlm | undefined;
let db: TestDb | undefined;
let skip: string | false = false;

before(async () => {
  mock = await startMockLlm();
  db = await createTestDb();
  if (!mock) skip = "no Python venv for mock-llm (run `uv sync`)";
  else if (!db) skip = "Postgres not reachable (run `docker compose up -d`)";
});

after(async () => {
  await mock?.stop();
  await db?.drop();
});

afterEach(async () => {
  resetTelemetry();
  await mock?.setFaults([]);
});

function settings(overrides = {}) {
  if (!mock || !db) throw new Error("not started");
  return testSettings(mock, { databaseUrl: db.dsn, ...overrides });
}

async function run(ref: string, overrides = {}) {
  const s = settings(overrides);
  return runPipeline(s, createLlm(s), ref);
}

function attr(span: ReadableSpan, key: string): unknown {
  return span.attributes[key];
}

function exceptionEvent(span: ReadableSpan) {
  const event = span.events.find((e) => e.name === "exception");
  assert.ok(event, `${span.name} has no exception event`);
  return event.attributes ?? {};
}

describe("notes pipeline", () => {
  test("healthy run: summary, actions, stored, notified, full span tree", async (t) => {
    if (skip) return t.skip(skip);
    const result = await run("launch-review");
    assert.equal(result.actions.length, 3);
    assert.deepEqual(result.actions[0], {
      owner: "Tomas",
      task: "Update the pricing page with the S2 Pro price",
      due: "2026-11-28",
    });
    assert.match(result.summary, /December 8/);
    assert.equal(result.notified, true);

    const root = oneSpan("notes.pipeline");
    assert.equal(root.status.code, SpanStatusCode.UNSET);
    assert.equal(attr(root, "code.file.path"), "apps/notes-pipeline/src/pipeline.ts");
    assert.equal(attr(root, "code.function.name"), "pipeline.runPipeline");
    for (const name of [
      "notes.load_transcript",
      "notes.summarize",
      "notes.extract_actions",
      "notes.store",
      "notes.notify",
    ]) {
      assert.equal(parentOf(oneSpan(name))?.name, "notes.pipeline", name);
    }
    const chats = spansNamed("chat mock-model");
    assert.equal(chats.length, 2);
    assert.deepEqual(chats.map((s) => parentOf(s)?.name).sort(), [
      "notes.extract_actions",
      "notes.summarize",
    ]);
    for (const chat of chats) {
      assert.equal(chat.kind, SpanKind.CLIENT);
      assert.equal(attr(chat, "gen_ai.operation.name"), "chat");
      assert.equal(attr(chat, "gen_ai.provider.name"), "openai");
      assert.equal(attr(chat, "gen_ai.response.model"), "mock-model");
      assert.ok((attr(chat, "gen_ai.usage.input_tokens") as number) > 0);
      assert.equal(attr(chat, "code.function.name"), "llm.chat");
    }
    const extract = oneSpan("notes.extract_actions");
    assert.equal(attr(extract, "notes.actions"), 3);
    const extractChat = chats.find((s) => parentOf(s)?.name === "notes.extract_actions");
    assert.equal(extractChat && attr(extractChat, "gen_ai.output.type"), "json");

    const store = oneSpan("notes.store");
    const dbSpans = finishedSpans().filter(
      (s) => parentOf(s)?.spanContext().spanId === store.spanContext().spanId,
    );
    assert.deepEqual(
      dbSpans.map((s) => s.name),
      [
        "connect postgresql",
        "CREATE notes_pipeline.notes",
        "INSERT notes_pipeline.notes",
        "DELETE notes_pipeline.actions",
        "INSERT notes_pipeline.actions",
        "COMMIT",
      ],
    );
    const insert = oneSpan("INSERT notes_pipeline.actions");
    assert.equal(insert.kind, SpanKind.CLIENT);
    assert.equal(attr(insert, "db.response.returned_rows"), 3);
    assert.equal(attr(insert, "db.system.name"), "postgresql");
    assert.equal(attr(insert, "code.function.name"), "store.saveNote");

    const post = oneSpan("POST");
    assert.equal(attr(post, "http.response.status_code"), 202);
    assert.match(String(attr(post, "url.full")), /\/stub\/notes-webhook$/);

    // logs carry the trace/span of the step that wrote them
    const loaded = logRecords().find((r) => String(r.body).startsWith("loaded transcript"));
    const load = oneSpan("notes.load_transcript");
    assert.equal(loaded?.spanContext?.spanId, load.spanContext().spanId);
    assert.equal(loaded?.attributes["code.file.path"], "apps/notes-pipeline/src/transcript.ts");

    // and the rows are really there
    const client = new pg.Client({ connectionString: db?.dsn });
    await client.connect();
    try {
      const rows = await client.query(
        "SELECT owner, due::text FROM notes_pipeline.actions WHERE transcript_id = $1 ORDER BY ordinal",
        ["launch-review"],
      );
      assert.deepEqual(rows.rows, [
        { owner: "Tomas", due: "2026-11-28" },
        { owner: "Jun", due: "2026-12-02" },
        { owner: "Mara", due: null },
      ]);
    } finally {
      await client.end();
    }
  });

  test("re-running replaces the note's actions (idempotent)", async (t) => {
    if (skip) return t.skip(skip);
    await run("support-sync");
    const again = await run("support-sync");
    assert.equal(again.actions.length, 2);
    assert.equal(
      attr(spansNamed("INSERT notes_pipeline.actions")[1] as ReadableSpan, "db.response.returned_rows"),
      2,
    );
  });

  test("rate limit is retried with one span per attempt", async (t) => {
    if (skip || !mock) return t.skip(skip || "");
    await mock.setFaults([{ id: "rl", endpoint: "chat", times: 1, status: 429, retry_after_s: 0.01 }]);
    const result = await run("warehouse-retro");
    assert.equal(result.actions.length, 1);
    const chats = spansNamed("chat mock-model");
    assert.equal(chats.length, 3);
    const failed = chats.find((s) => s.status.code === SpanStatusCode.ERROR);
    assert.ok(failed);
    assert.equal(attr(failed, "error.type"), "429");
    assert.equal(attr(failed, "http.response.status_code"), 429);
    assert.equal(attr(failed, "notes.llm.will_retry"), true);
    assert.equal(attr(failed, "notes.llm.retry_after_ms"), 10);
    assert.equal(exceptionEvent(failed)["exception.escaped"], false);
    assert.equal(oneSpan("notes.summarize").status.code, SpanStatusCode.UNSET);
  });

  test("non-JSON extraction fails the run", async (t) => {
    if (skip || !mock) return t.skip(skip || "");
    await mock.setFaults([
      {
        id: "prose",
        endpoint: "chat",
        match: { system_contains: "extract action items" },
        malformed: "not_json",
      },
    ]);
    const [code, result] = await runCommand({ command: "run", transcript: "launch-review" }, () =>
      settings(),
    );
    assert.equal(code, 1);
    assert.match(String(result.error), /^ActionsParseError: model reply is not JSON/);
    const extract = oneSpan("notes.extract_actions");
    assert.equal(extract.status.code, SpanStatusCode.ERROR);
    assert.equal(attr(extract, "error.type"), "ActionsParseError");
    assert.equal(exceptionEvent(extract)["exception.escaped"], true);
    assert.equal(spansNamed("notes.store").length, 0); // nothing stored
    const root = oneSpan("notes-pipeline run");
    assert.equal(root.parentSpanContext, undefined);
    assert.equal(root.status.code, SpanStatusCode.ERROR);
    assert.equal(root.spanContext().traceId, result.trace_id);
  });

  test("unknown model: 404 is not retried", async (t) => {
    if (skip) return t.skip(skip);
    await assert.rejects(run("launch-review", { chatModel: "gpt-typo" }), { status: 404 });
    const chat = oneSpan("chat gpt-typo");
    assert.equal(attr(chat, "error.type"), "404");
    assert.equal(attr(chat, "notes.llm.will_retry"), false);
    assert.equal(exceptionEvent(chat)["exception.escaped"], true);
    const summarize = oneSpan("notes.summarize");
    assert.equal(summarize.status.code, SpanStatusCode.ERROR);
    // ancestors carry the same error.type as the failing leaf
    assert.equal(attr(summarize, "error.type"), "404");
    assert.equal(attr(oneSpan("notes.pipeline"), "error.type"), "404");
    assert.equal(exceptionEvent(summarize)["exception.type"], "NotFoundError");
  });

  test("x-should-retry: false stops the retry loop", async (t) => {
    if (skip || !mock) return t.skip(skip || "");
    await mock.setFaults([{ id: "quota", endpoint: "chat", status: 429, should_retry: false }]);
    await assert.rejects(run("launch-review"), { status: 429 });
    const chat = oneSpan("chat mock-model");
    assert.equal(attr(chat, "notes.llm.will_retry"), false);
    assert.equal(exceptionEvent(chat)["exception.escaped"], true);
  });

  test("LLM timeout: retried, then fails", async (t) => {
    if (skip || !mock) return t.skip(skip || "");
    await mock.setFaults([{ id: "slow", endpoint: "chat", delay_ms: 1500 }]);
    await assert.rejects(run("launch-review", { llmTimeoutMs: 200, llmMaxRetries: 1 }));
    const chats = spansNamed("chat mock-model");
    assert.deepEqual(
      chats.map((s) => attr(s, "notes.llm.will_retry")),
      [true, false],
    );
    assert.equal(attr(chats[1] as ReadableSpan, "error.type"), "APIConnectionTimeoutError");
  });

  test("webhook down: stored, not notified, run succeeds", async (t) => {
    if (skip || !mock) return t.skip(skip || "");
    await mock.setFaults([{ id: "hook", endpoint: "stub", match: { stub: "notes-webhook" }, status: 503 }]);
    const result = await run("launch-review");
    assert.equal(result.notified, false);
    assert.equal(result.stored, true);
    const post = oneSpan("POST");
    assert.equal(post.status.code, SpanStatusCode.ERROR);
    assert.equal(attr(post, "error.type"), "503");
    assert.equal(attr(post, "http.response.status_code"), 503);
    assert.equal(oneSpan("notes.notify").status.code, SpanStatusCode.ERROR);
    const pipeline = oneSpan("notes.pipeline");
    assert.equal(pipeline.status.code, SpanStatusCode.UNSET);
    assert.equal(attr(pipeline, "notes.notified"), false);
    const err = logRecords().find((r) => r.severityText === "ERROR");
    assert.match(String(err?.body), /webhook notification for launch-review failed: HttpError: HTTP 503/);
    assert.equal(err?.spanContext?.spanId, pipeline.spanContext().spanId);
  });

  test("webhook unreachable: connection error type on the POST span", async (t) => {
    if (skip) return t.skip(skip);
    const port = await freePort(); // closed (port 1 would be refused by fetch itself: "bad port")
    const result = await run("launch-review", { webhookUrl: `http://127.0.0.1:${port}/hook?token=s3cret` });
    assert.equal(result.notified, false);
    const post = oneSpan("POST");
    assert.equal(attr(post, "error.type"), "ECONNREFUSED");
    assert.equal(attr(oneSpan("notes.notify"), "error.type"), "ECONNREFUSED");
    assert.equal(attr(post, "url.full"), `http://127.0.0.1:${port}/hook`);
    assert.ok(!JSON.stringify(finishedSpans().map((s) => s.attributes)).includes("s3cret"));
  });

  test("database down: connect span fails, run fails", async (t) => {
    if (skip) return t.skip(skip);
    await assert.rejects(run("launch-review", { databaseUrl: "postgresql://rca:rca@127.0.0.1:1/rca" }));
    const connect = oneSpan("connect postgresql");
    assert.equal(connect.status.code, SpanStatusCode.ERROR);
    assert.equal(attr(connect, "server.port"), 1);
    assert.equal(attr(connect, "error.type"), "ECONNREFUSED");
    assert.equal(attr(oneSpan("notes.store"), "error.type"), "ECONNREFUSED");
    assert.equal(parentOf(connect)?.name, "notes.store");
    assert.equal(spansNamed("notes.notify").length, 0);
  });

  test("a bad meeting date fails the insert with its SQLSTATE", async (t) => {
    if (skip) return t.skip(skip);
    const { mkdtemp, writeFile } = await import("node:fs/promises");
    const { tmpdir } = await import("node:os");
    const dir = await mkdtemp(`${tmpdir()}/notes-`);
    await writeFile(`${dir}/bad-date.txt`, "# Title: Odd meeting\n# Date: 2026-13-45\nAna: hi\n");
    await assert.rejects(run("bad-date", { transcriptsDir: dir }), { code: "22008" });
    const insert = oneSpan("INSERT notes_pipeline.notes");
    assert.equal(attr(insert, "error.type"), "22008");
    assert.equal(attr(insert, "db.response.status_code"), "22008");
    assert.equal(attr(oneSpan("notes.store"), "error.type"), "22008");
    assert.equal(exceptionEvent(insert)["exception.type"], "DatabaseError");
    assert.equal(oneSpan("ROLLBACK").status.code, SpanStatusCode.UNSET);
    assert.equal(spansNamed("COMMIT").length, 0);
  });

  test("unknown transcript content: generic summary, no actions (warned, not failed)", async (t) => {
    if (skip) return t.skip(skip);
    const { mkdtemp, writeFile } = await import("node:fs/promises");
    const { tmpdir } = await import("node:os");
    const dir = await mkdtemp(`${tmpdir()}/notes-`);
    await writeFile(`${dir}/coffee-chat.txt`, "# Title: Coffee chat\nAna: Nice weather.\nBo: Indeed.\n");
    const result = await run("coffee-chat", { transcriptsDir: dir, notify: false });
    assert.equal(result.actions.length, 0);
    assert.equal(result.notified, false);
    assert.equal(spansNamed("notes.notify").length, 0);
    const warn = logRecords().find((r) => r.severityText === "WARN");
    assert.match(String(warn?.body), /no action items extracted from coffee-chat/);
    assert.equal(warn?.spanContext?.spanId, oneSpan("notes.extract_actions").spanContext().spanId);
  });

  test("missing transcript: ENOENT on the load span", async (t) => {
    if (skip) return t.skip(skip);
    await assert.rejects(run("no-such-meeting"), { code: "ENOENT" });
    const load = oneSpan("notes.load_transcript");
    assert.equal(load.status.code, SpanStatusCode.ERROR);
    assert.equal(attr(load, "error.type"), "ENOENT");
    assert.equal(spansNamed("chat mock-model").length, 0);
  });
});
