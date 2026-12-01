// Meeting transcripts: `# Key: value` headers, then `Speaker: text` lines.
//
//   # Title: Lumen Home S2 Pro launch review
//   # Date: 2026-11-24
//   Mara: Let's start with pricing.
//   Tomas: The page still shows the old price.

import { readFile } from "node:fs/promises";
import path from "node:path";
import { trace } from "@opentelemetry/api";
import { log, located, traced } from "./telemetry.ts";

export interface Utterance {
  readonly speaker: string;
  readonly text: string;
}

export interface Transcript {
  readonly id: string;
  readonly title: string;
  readonly date: string | null;
  readonly utterances: readonly Utterance[];
  readonly speakers: readonly string[]; // in order of first appearance
  readonly text: string; // normalised body, as sent to the model
}

export class TranscriptError extends Error {
  override name = "TranscriptError";
}

const ID = /^[a-z0-9][a-z0-9-]{0,63}$/;
const HEADER = /^#\s*([A-Za-z]+)\s*:\s*(.*)$/;
const LINE = /^([A-Z][\w .'-]{0,40}?)\s*:\s*(.+)$/;
export const MAX_TRANSCRIPT_BYTES = 200_000;

export const parseTranscript = located(function parseTranscript(id: string, raw: string): Transcript {
  const headers = new Map<string, string>();
  const utterances: Utterance[] = [];
  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const header = HEADER.exec(line);
    if (header?.[1] && header[2] !== undefined && utterances.length === 0) {
      headers.set(header[1].toLowerCase(), header[2].trim());
      continue;
    }
    const said = LINE.exec(line);
    const last = utterances[utterances.length - 1];
    if (said?.[1] && said[2]) {
      utterances.push({ speaker: said[1].trim(), text: said[2].trim() });
    } else if (last) {
      utterances[utterances.length - 1] = { ...last, text: `${last.text} ${line}` }; // continuation
    } else {
      throw new TranscriptError(
        `transcript ${id}: text before the first "Speaker:" line: ${line.slice(0, 80)}`,
      );
    }
  }
  if (utterances.length === 0) throw new TranscriptError(`transcript ${id} has no utterances`);
  const speakers = [...new Set(utterances.map((u) => u.speaker))];
  const title = headers.get("title") || id;
  const date = headers.get("date") || null;
  const body = utterances.map((u) => `${u.speaker}: ${u.text}`).join("\n");
  const text = `Title: ${title}\n${date ? `Date: ${date}\n` : ""}\n${body}`;
  return { id, title, date, utterances, speakers, text };
});

/** A transcript id (file stem in the transcripts dir) or a path to a .txt file. */
export function resolveTranscript(ref: string, dir: string): { id: string; file: string } {
  if (ID.test(ref)) return { id: ref, file: path.join(dir, `${ref}.txt`) };
  if (ref.endsWith(".txt")) {
    const id = path.basename(ref, ".txt").toLowerCase();
    if (!ID.test(id))
      throw new TranscriptError(`transcript file name ${JSON.stringify(id)} is not a valid id`);
    return { id, file: path.resolve(ref) };
  }
  throw new TranscriptError(`${JSON.stringify(ref)} is neither a transcript id nor a .txt file`);
}

export const loadTranscript = traced(
  "notes.load_transcript",
  async function loadTranscript(ref: string, dir: string): Promise<Transcript> {
    const span = trace.getActiveSpan();
    const { id, file } = resolveTranscript(ref, dir);
    span?.setAttribute("notes.transcript_id", id);
    const raw = await readFile(file, "utf8");
    if (Buffer.byteLength(raw) > MAX_TRANSCRIPT_BYTES) {
      throw new TranscriptError(`transcript ${id} is larger than ${MAX_TRANSCRIPT_BYTES} bytes`);
    }
    const transcript = parseTranscript(id, raw);
    span?.setAttribute("notes.utterances", transcript.utterances.length);
    span?.setAttribute("notes.speakers", [...transcript.speakers]);
    log.info(`loaded transcript ${id} (${transcript.utterances.length} utterances)`);
    return transcript;
  },
);
