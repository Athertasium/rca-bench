// Notes and action items in Postgres (schema notes_pipeline), one CLIENT span per query.

import { type Attributes, type Span, SpanKind } from "@opentelemetry/api";
import pg from "pg";
import type { ActionItem } from "./actions.ts";
import { codeAttributes, errorMessage, inSpan, located, log, traced } from "./telemetry.ts";
import type { Transcript } from "./transcript.ts";

export const SCHEMA = "notes_pipeline";

const DDL = `
CREATE SCHEMA IF NOT EXISTS notes_pipeline;
CREATE TABLE IF NOT EXISTS notes_pipeline.notes (
    transcript_id TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    meeting_date  DATE,
    summary       TEXT NOT NULL,
    speakers      TEXT[] NOT NULL,
    stored_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS notes_pipeline.actions (
    transcript_id TEXT NOT NULL REFERENCES notes_pipeline.notes ON DELETE CASCADE,
    ordinal       INT  NOT NULL,
    owner         TEXT NOT NULL,
    task          TEXT NOT NULL,
    due           DATE,
    PRIMARY KEY (transcript_id, ordinal)
);`;

const UPSERT_NOTE = `
INSERT INTO notes_pipeline.notes (transcript_id, title, meeting_date, summary, speakers)
VALUES ($1, $2, $3, $4, $5)
ON CONFLICT (transcript_id) DO UPDATE SET
    title = EXCLUDED.title, meeting_date = EXCLUDED.meeting_date,
    summary = EXCLUDED.summary, speakers = EXCLUDED.speakers, stored_at = now()`;

const DELETE_ACTIONS = "DELETE FROM notes_pipeline.actions WHERE transcript_id = $1";

const INSERT_ACTIONS = `
INSERT INTO notes_pipeline.actions (transcript_id, ordinal, owner, task, due)
SELECT $1, t.ordinal, t.owner, t.task, t.due
FROM unnest($2::int[], $3::text[], $4::text[], $5::date[]) AS t(ordinal, owner, task, due)`;

export interface StoreResult {
  readonly actions: number;
}

/** A SQLSTATE (5 chars) from a server error, else undefined (e.g. ECONNREFUSED). */
function sqlstate(err: unknown): string | undefined {
  return err instanceof pg.DatabaseError && typeof err.code === "string" ? err.code : undefined;
}

function dbAttributes(client: pg.Client | undefined, dsn: string): Attributes {
  let url: URL | undefined;
  try {
    url = new URL(dsn);
  } catch {
    url = undefined;
  }
  return {
    "db.system.name": "postgresql",
    "db.namespace": client?.database ?? url?.pathname.replace(/^\//, ""),
    "server.address": client?.host ?? url?.hostname,
    "server.port": client?.port ?? (url?.port ? Number(url.port) : 5432),
  };
}

async function dbSpan<R>(name: string, attributes: Attributes, body: (span: Span) => Promise<R>): Promise<R> {
  return inSpan(name, { kind: SpanKind.CLIENT, attributes }, async (span) => {
    try {
      return await body(span);
    } catch (err) {
      const state = sqlstate(err);
      if (state) {
        span.setAttribute("db.response.status_code", state);
        span.setAttribute("error.type", state); // kept by recordError in inSpan
      }
      throw err;
    }
  });
}

export const connect = located(async function connect(dsn: string, timeoutMs = 5_000): Promise<pg.Client> {
  if (!dsn) throw new Error("no database configured (set NOTES_DATABASE_URL)");
  const attributes = {
    ...dbAttributes(undefined, dsn),
    "db.operation.name": "connect",
    ...codeAttributes(connect),
  };
  return dbSpan("connect postgresql", attributes, async () => {
    const client = new pg.Client({ connectionString: dsn, connectionTimeoutMillis: timeoutMs });
    // a backend that dies while the client is idle emits "error": without a listener that
    // crashes the process before the trace is flushed; the next query then fails visibly
    client.on("error", (err) => log.warn(`postgres connection error: ${errorMessage(err)}`));
    try {
      await client.connect();
    } catch (err) {
      await client.end().catch(() => undefined);
      throw err;
    }
    return client;
  });
});

async function query(
  client: pg.Client,
  dsn: string,
  operation: string,
  table: string,
  sql: string,
  params: unknown[],
  caller: object,
): Promise<pg.QueryResult> {
  const summary = `${operation} ${SCHEMA}.${table}`;
  const attributes: Attributes = {
    ...dbAttributes(client, dsn),
    "db.operation.name": operation,
    "db.collection.name": `${SCHEMA}.${table}`,
    "db.query.summary": summary,
    ...codeAttributes(caller),
  };
  return dbSpan(summary, attributes, async (span) => {
    const result = await client.query(sql, params);
    if (result.rowCount !== null) span.setAttribute("db.response.returned_rows", result.rowCount);
    return result;
  });
}

/** COMMIT / ROLLBACK as their own spans: a deferred-constraint or serialization failure
 * at COMMIT gets a leaf span with its SQLSTATE. */
async function txn(client: pg.Client, dsn: string, operation: "COMMIT" | "ROLLBACK", caller: object) {
  const attributes: Attributes = {
    ...dbAttributes(client, dsn),
    "db.operation.name": operation,
    "db.query.summary": operation,
    ...codeAttributes(caller),
  };
  await dbSpan(operation, attributes, async () => {
    await client.query(operation);
  });
}

export const ensureSchema = located(async function ensureSchema(
  client: pg.Client,
  dsn: string,
): Promise<void> {
  await query(client, dsn, "CREATE", "notes", DDL, [], ensureSchema);
});

export const saveNote = located(async function saveNote(
  client: pg.Client,
  dsn: string,
  transcript: Transcript,
  summary: string,
  actions: readonly ActionItem[],
): Promise<void> {
  await client.query("BEGIN");
  try {
    await query(
      client,
      dsn,
      "INSERT",
      "notes",
      UPSERT_NOTE,
      [transcript.id, transcript.title, transcript.date, summary, [...transcript.speakers]],
      saveNote,
    );
    await query(client, dsn, "DELETE", "actions", DELETE_ACTIONS, [transcript.id], saveNote);
    if (actions.length > 0) {
      await query(
        client,
        dsn,
        "INSERT",
        "actions",
        INSERT_ACTIONS,
        [
          transcript.id,
          actions.map((_, i) => i),
          actions.map((a) => a.owner),
          actions.map((a) => a.task),
          actions.map((a) => a.due),
        ],
        saveNote,
      );
    }
    await txn(client, dsn, "COMMIT", saveNote);
  } catch (err) {
    try {
      await txn(client, dsn, "ROLLBACK", saveNote);
    } catch (rollbackErr) {
      // the original error is what failed the run; the rollback failure is evidence
      log.warn(`ROLLBACK failed after ${errorMessage(err)}: ${errorMessage(rollbackErr)}`);
    }
    throw err;
  }
});

export const storeNote = traced(
  "notes.store",
  async function storeNote(
    dsn: string,
    transcript: Transcript,
    summary: string,
    actions: readonly ActionItem[],
  ): Promise<StoreResult> {
    const client = await connect(dsn);
    try {
      await ensureSchema(client, dsn);
      await saveNote(client, dsn, transcript, summary, actions);
    } finally {
      await client.end().catch(() => undefined);
    }
    return { actions: actions.length };
  },
);
