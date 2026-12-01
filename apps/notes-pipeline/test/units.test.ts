import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";
import { ActionsParseError, parseActions } from "../src/actions.ts";
import { ConfigError, DEFAULT_TRANSCRIPTS, settingsFromEnv } from "../src/config.ts";
import { MAX_CONTENT_CHARS, messagesJson, retryAfterMs, serverAttributes } from "../src/llm.ts";
import { redact } from "../src/notify.ts";
import { summarize } from "../src/pipeline.ts";
import { callerLocation, codeAttributes, errorName, errorType, located, repoPath } from "../src/telemetry.ts";
import { parseTranscript, resolveTranscript, TranscriptError } from "../src/transcript.ts";
import "./helpers.ts"; // quiet logs, in-memory providers

/** 1-based line of the first line in `file` that starts with `prefix`. */
function lineOf(file: string, prefix: string): number {
  const lines = readFileSync(new URL(`../${file}`, import.meta.url), "utf8").split("\n");
  return lines.findIndex((l) => l.startsWith(prefix)) + 1;
}

describe("transcripts", () => {
  test("headers, speakers in order, continuation lines", () => {
    const t = parseTranscript(
      "demo",
      "# Title: Demo sync\r\n# Date: 2026-11-24\n\nAna: Hello\nthere.\nBo: Hi\nAna: Bye\n",
    );
    assert.equal(t.title, "Demo sync");
    assert.equal(t.date, "2026-11-24");
    assert.deepEqual(t.speakers, ["Ana", "Bo"]);
    assert.equal(t.utterances[0]?.text, "Hello there.");
    assert.equal(t.text, "Title: Demo sync\nDate: 2026-11-24\n\nAna: Hello there.\nBo: Hi\nAna: Bye");
  });

  test("defaults: title = id, no date", () => {
    const t = parseTranscript("x", "Ana: hi");
    assert.equal(t.title, "x");
    assert.equal(t.date, null);
  });

  test("rejects empty transcripts and text before the first speaker", () => {
    assert.throws(() => parseTranscript("e", "# Title: nothing\n"), TranscriptError);
    assert.throws(() => parseTranscript("e", "just prose\nAna: hi"), /before the first/);
  });

  test("resolves ids and .txt paths, rejects anything else", () => {
    const byId = resolveTranscript("launch-review", DEFAULT_TRANSCRIPTS);
    assert.equal(byId.id, "launch-review");
    assert.ok(byId.file.endsWith("launch-review.txt"));
    assert.equal(resolveTranscript("some/dir/Retro-1.txt", "/x").id, "retro-1");
    for (const bad of ["../secrets", "a/b", "UPPER", "x.md", ""]) {
      assert.throws(() => resolveTranscript(bad, DEFAULT_TRANSCRIPTS), TranscriptError, bad);
    }
  });

  test("bundled transcripts parse", () => {
    for (const id of ["launch-review", "support-sync", "warehouse-retro"]) {
      const raw = readFileSync(resolveTranscript(id, DEFAULT_TRANSCRIPTS).file, "utf8");
      assert.ok(parseTranscript(id, raw).speakers.length >= 2, id);
    }
  });
});

describe("action items", () => {
  const speakers = ["Mara", "Tomas"];

  test("valid items, fenced JSON, case-insensitive owners", () => {
    const content =
      '```json\n{"actions": [{"owner": "mara", "task": " Ship it ", "due": "2026-12-02"}]}\n```';
    const parsed = parseActions(content, speakers);
    assert.deepEqual(parsed.actions, [{ owner: "mara", task: "Ship it", due: "2026-12-02" }]);
    assert.deepEqual(parsed.unknownOwners, []);
  });

  test("bad items are dropped or repaired, not fatal", () => {
    const content = JSON.stringify({
      actions: [
        "just a string",
        { owner: "", task: "x" },
        { owner: "Tomas" },
        { owner: "Zoe", task: "Book room", due: "2026-02-30" },
        { owner: "Tomas", task: "Call", due: "next week" },
        { owner: "Tomas", task: "Write", due: null, extra: 1 },
      ],
    });
    const parsed = parseActions(content, speakers);
    assert.equal(parsed.dropped, 3);
    assert.equal(parsed.invalidDue, 2);
    assert.deepEqual(parsed.unknownOwners, ["Zoe"]);
    assert.deepEqual(
      parsed.actions.map((a) => a.due),
      [null, null, null],
    );
  });

  test("a numeric due date is an invalid date, not a dropped item", () => {
    const parsed = parseActions('{"actions": [{"owner": "Mara", "task": "x", "due": 20261201}]}', speakers);
    assert.equal(parsed.dropped, 0);
    assert.equal(parsed.invalidDue, 1);
    assert.equal(parsed.actions[0]?.due, null);
  });

  test("too many items has its own message", () => {
    const many = JSON.stringify({
      actions: Array.from({ length: 101 }, () => ({ owner: "Mara", task: "x" })),
    });
    assert.throws(() => parseActions(many, speakers), /101 action items \(more than 100\)/);
  });

  test("non-JSON or wrongly shaped replies fail", () => {
    for (const content of [
      "Sure! Here are the actions:",
      '{"actions": [',
      '{"items": []}',
      "[]",
      '{"actions": "none"}',
    ]) {
      assert.throws(() => parseActions(content, speakers), ActionsParseError, content);
    }
  });
});

describe("config", () => {
  test("defaults and overrides", () => {
    const s = settingsFromEnv({
      DATABASE_URL: "postgresql://x/y",
      MOCK_LLM_URL: "http://mock:9000/",
      NOTES_NOTIFY: "off",
      NOTES_LLM_MAX_RETRIES: "0",
    });
    assert.equal(s.databaseUrl, "postgresql://x/y");
    assert.equal(s.llmBaseUrl, "http://mock:9000/v1");
    assert.equal(s.webhookUrl, "http://mock:9000/stub/notes-webhook");
    assert.equal(s.notify, false);
    assert.equal(s.llmMaxRetries, 0);
    assert.equal(settingsFromEnv({}).llmBaseUrl, "http://127.0.0.1:8090/v1");
    assert.equal(settingsFromEnv({ NOTES_DATABASE_URL: "a", DATABASE_URL: "b" }).databaseUrl, "a");
  });

  for (const [name, value] of [
    ["NOTES_MAX_TOKENS", "0"],
    ["NOTES_MAX_TOKENS", "1.5"],
    ["NOTES_TEMPERATURE", "NaN"],
    ["NOTES_TEMPERATURE", "3"],
    ["NOTES_LLM_TIMEOUT_MS", "soon"],
    ["NOTES_NOTIFY", "maybe"],
  ] as const) {
    test(`rejects ${name}=${value}`, () => {
      assert.throws(
        () => settingsFromEnv({ [name]: value }),
        (err: unknown) => {
          return err instanceof ConfigError && err.message.includes(name);
        },
      );
    });
  }
});

describe("code locations", () => {
  test("located functions point at their definition line", () => {
    assert.deepEqual(codeAttributes(parseActions), {
      "code.function.name": "actions.parseActions",
      "code.file.path": "apps/notes-pipeline/src/actions.ts",
      "code.line.number": lineOf("src/actions.ts", "export const parseActions"),
    });
    assert.equal(
      codeAttributes(parseTranscript)["code.line.number"],
      lineOf("src/transcript.ts", "export const parseTranscript"),
    );
  });

  test("traced functions point at the function line, not the traced( call", () => {
    assert.equal(
      codeAttributes(summarize)["code.line.number"],
      lineOf("src/pipeline.ts", "  async function summarize("),
    );
    assert.equal(codeAttributes(summarize)["code.function.name"], "pipeline.summarize");
  });

  test("located in this file; unknown functions fall back to their name", () => {
    const here = located(function sample() {
      return 1;
    });
    const attrs = codeAttributes(here);
    assert.equal(attrs["code.file.path"], "apps/notes-pipeline/test/units.test.ts");
    assert.equal(attrs["code.function.name"], "units.test.sample");
    assert.deepEqual(
      codeAttributes(function other() {}),
      { "code.function.name": "other" },
    );
    assert.equal(callerLocation(0)?.file, "apps/notes-pipeline/test/units.test.ts");
  });

  test("paths outside the repo stay absolute", () => {
    assert.equal(
      repoPath("/elsewhere/x.ts").startsWith("/") || /^[A-Za-z]:/.test(repoPath("/elsewhere/x.ts")),
      true,
    );
  });
});

describe("error types", () => {
  class DatabaseError extends Error {
    code = "23505";
    override name = "error"; // what pg sets
  }
  class APIError extends Error {
    status = 429;
    code = "rate_limit_exceeded";
  }
  class APIConnectionTimeoutError extends Error {}

  test("status, then code, then nested codes, then class name", () => {
    assert.equal(errorType(new APIError("x")), "429");
    assert.equal(errorType(new DatabaseError("dup")), "23505");
    assert.equal(errorName(new DatabaseError("dup")), "DatabaseError");
    assert.equal(errorType(Object.assign(new Error("x"), { code: "ENOENT" })), "ENOENT");
    const refused = Object.assign(new Error("a"), { code: "ECONNREFUSED" });
    assert.equal(errorType(new AggregateError([refused], "all failed")), "ECONNREFUSED");
    assert.equal(errorType(new TypeError("fetch failed", { cause: refused })), "ECONNREFUSED");
    assert.equal(
      errorType(new TypeError("fetch failed", { cause: new AggregateError([refused]) })),
      "ECONNREFUSED",
    );
    // a specific class is better evidence than its cause
    assert.equal(
      errorType(new APIConnectionTimeoutError("t", { cause: refused })),
      "APIConnectionTimeoutError",
    );
    assert.equal(errorType(new RangeError("r")), "RangeError");
    assert.equal(errorType("boom"), "string");
  });
});

describe("helpers", () => {
  test("redact drops credentials", () => {
    assert.equal(
      redact("https://hooks.example.com/services/T000/B000/abc123def456ghi789?x=1"),
      "https://hooks.example.com/services/T000/B000/REDACTED",
    );
    assert.equal(
      redact("http://127.0.0.1:8090/stub/notes-webhook"),
      "http://127.0.0.1:8090/stub/notes-webhook",
    );
    assert.equal(
      redact("https://u:p@hooks.example.com:8443/h/1?token=s#f"),
      "https://hooks.example.com:8443/h/1",
    );
    assert.equal(redact("not a url"), "(invalid url)");
  });

  test("retry-after headers", () => {
    assert.equal(retryAfterMs(new Headers({ "retry-after": "2" })), 2000);
    assert.equal(retryAfterMs(new Headers({ "retry-after-ms": "150", "retry-after": "9" })), 150);
    assert.equal(retryAfterMs(new Headers({ "retry-after": "-1" })), null);
    assert.equal(retryAfterMs(new Headers({ "retry-after": "Wed, 21 Oct 2026 07:28:00 GMT" })), null);
    assert.equal(retryAfterMs(undefined), null);
  });

  test("server attributes", () => {
    assert.deepEqual(serverAttributes("http://mock/v1"), { "server.address": "mock", "server.port": 80 });
    assert.deepEqual(serverAttributes("https://api.example.com:8443/v1"), {
      "server.address": "api.example.com",
      "server.port": 8443,
    });
    assert.throws(() => serverAttributes("mock:8090"), ConfigError);
    assert.throws(() => serverAttributes("nope"), ConfigError);
  });

  test("captured messages are capped and stay valid JSON", () => {
    const json = messagesJson([{ role: "user", content: "y".repeat(MAX_CONTENT_CHARS + 50) }]);
    const parsed = JSON.parse(json) as { content: string }[];
    assert.equal(parsed[0]?.content.length, MAX_CONTENT_CHARS + 1);
  });
});
