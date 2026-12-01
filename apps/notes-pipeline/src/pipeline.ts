// The notes pipeline: transcript -> summarize -> extract actions -> store -> notify.
//
//   notes.pipeline
//   ├─ notes.load_transcript
//   ├─ notes.summarize ──────── chat mock-model            (one span per attempt)
//   ├─ notes.extract_actions ── chat mock-model            (JSON mode, then validated)
//   ├─ notes.store ──────────── connect postgresql, CREATE / INSERT / DELETE notes_pipeline.*
//   └─ notes.notify ─────────── POST                       (best effort)

import { trace } from "@opentelemetry/api";
import { type ActionItem, parseActions } from "./actions.ts";
import type { Settings } from "./config.ts";
import { chat, type Llm } from "./llm.ts";
import { notify } from "./notify.ts";
import { storeNote } from "./store.ts";
import { errorMessage, log, traced } from "./telemetry.ts";
import { loadTranscript, type Transcript } from "./transcript.ts";

export const SUMMARY_PROMPT =
  "You summarize meeting transcripts for the Lumen Robotics team. Write at most three " +
  "sentences covering the decisions taken and the open questions. Do not invent facts.";

export const ACTIONS_PROMPT =
  "You extract action items from meeting transcripts. Reply with a JSON object only, shaped as " +
  '{"actions": [{"owner": "<speaker name>", "task": "<what to do>", "due": "<YYYY-MM-DD or null>"}]}. ' +
  "Only include tasks someone agreed to do; the owner must be one of the speakers.";

export interface PipelineResult {
  readonly transcriptId: string;
  readonly title: string;
  readonly summary: string;
  readonly actions: readonly ActionItem[];
  readonly stored: boolean;
  readonly notified: boolean;
}

export const summarize = traced(
  "notes.summarize",
  async function summarize(llm: Llm, transcript: Transcript): Promise<string> {
    const reply = await chat(llm, [
      { role: "system", content: SUMMARY_PROMPT },
      { role: "user", content: transcript.text },
    ]);
    const summary = reply.content.trim();
    trace.getActiveSpan()?.setAttribute("notes.summary_chars", summary.length);
    if (!summary) log.warn(`empty summary for transcript ${transcript.id}`); // stored anyway
    return summary;
  },
);

export const extractActions = traced(
  "notes.extract_actions",
  async function extractActions(llm: Llm, transcript: Transcript): Promise<readonly ActionItem[]> {
    const reply = await chat(
      llm,
      [
        { role: "system", content: ACTIONS_PROMPT },
        { role: "user", content: transcript.text },
      ],
      { json: true },
    );
    const parsed = parseActions(reply.content, transcript.speakers); // throws on non-JSON
    const span = trace.getActiveSpan();
    span?.setAttribute("notes.actions", parsed.actions.length);
    span?.setAttribute("notes.actions_dropped", parsed.dropped);
    span?.setAttribute("notes.unknown_owners", [...parsed.unknownOwners]);
    span?.setAttribute("notes.invalid_due_dates", parsed.invalidDue);
    // Deliberately not span errors: the pipeline stores what it got (silent failures).
    if (parsed.actions.length === 0) log.warn(`no action items extracted from ${transcript.id}`);
    if (parsed.dropped) log.warn(`dropped ${parsed.dropped} action item(s) without owner or task`);
    if (parsed.unknownOwners.length) {
      log.warn(`action owners did not speak in the meeting: ${parsed.unknownOwners.join(", ")}`);
    }
    if (parsed.invalidDue) log.warn(`${parsed.invalidDue} due date(s) were not YYYY-MM-DD; stored as null`);
    return parsed.actions;
  },
);

export const runPipeline = traced(
  "notes.pipeline",
  async function runPipeline(settings: Settings, llm: Llm, ref: string): Promise<PipelineResult> {
    const transcript = await loadTranscript(ref, settings.transcriptsDir);
    const span = trace.getActiveSpan();
    span?.setAttribute("notes.transcript_id", transcript.id);
    const summary = await summarize(llm, transcript);
    const actions = await extractActions(llm, transcript);
    await storeNote(settings.databaseUrl, transcript, summary, actions);
    let notified = false;
    if (settings.notify) {
      try {
        const payload = { transcript_id: transcript.id, title: transcript.title, summary, actions };
        await notify(settings.webhookUrl, payload, settings.httpTimeoutMs);
        notified = true;
      } catch (err) {
        // Best effort: the note is stored; a failed notification does not fail the run.
        log.error(`webhook notification for ${transcript.id} failed: ${errorMessage(err)}`);
      }
    }
    span?.setAttribute("notes.notified", notified);
    log.info(`processed ${transcript.id}: ${actions.length} action item(s), notified=${notified}`);
    return { transcriptId: transcript.id, title: transcript.title, summary, actions, stored: true, notified };
  },
);
