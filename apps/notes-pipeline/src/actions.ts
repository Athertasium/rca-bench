// Action items extracted by the model: parse and validate its JSON (untrusted input).
//
// A reply that is not JSON, or not shaped like {"actions": [...]}, fails the run
// (ActionsParseError). Individual bad items do not: they are dropped or repaired
// and reported as warnings (silent failures the RCA agent has to notice).

import { z } from "zod";
import { located } from "./telemetry.ts";

export interface ActionItem {
  readonly owner: string;
  readonly task: string;
  readonly due: string | null; // YYYY-MM-DD
}

export interface ParsedActions {
  readonly actions: readonly ActionItem[];
  readonly dropped: number; // items without an owner or task
  readonly unknownOwners: readonly string[]; // owners who did not speak in the meeting
  readonly invalidDue: number; // due dates that were not YYYY-MM-DD (set to null)
}

export class ActionsParseError extends Error {
  override name = "ActionsParseError";
}

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

const ItemSchema = z.object({
  owner: z.string().trim().min(1).max(80),
  task: z.string().trim().min(1).max(500),
  // a number (e.g. 20261201) is kept as text and then counted as an invalid date, not dropped
  due: z.union([z.string().trim(), z.number().transform(String)]).nullish(),
});

export const MAX_ACTIONS = 100;
const ReplySchema = z.object({ actions: z.array(z.unknown()) });

function isIsoDate(value: string): boolean {
  if (!ISO_DATE.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(date.getTime()) && date.toISOString().startsWith(value);
}

/** Strip a ```json fence some models wrap around JSON. */
function unfence(content: string): string {
  const match = /^```(?:json)?\s*([\s\S]*?)\s*```$/.exec(content.trim());
  return match?.[1] ?? content.trim();
}

export const parseActions = located(function parseActions(
  content: string,
  speakers: readonly string[],
): ParsedActions {
  let data: unknown;
  try {
    data = JSON.parse(unfence(content));
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    throw new ActionsParseError(`model reply is not JSON (${reason}): ${content.slice(0, 120)}`);
  }
  const reply = ReplySchema.safeParse(data);
  if (!reply.success) {
    throw new ActionsParseError(`model reply has no "actions" array: ${content.slice(0, 120)}`);
  }
  if (reply.data.actions.length > MAX_ACTIONS) {
    throw new ActionsParseError(
      `model reply has ${reply.data.actions.length} action items (more than ${MAX_ACTIONS})`,
    );
  }
  const known = new Set(speakers.map((s) => s.toLowerCase()));
  const actions: ActionItem[] = [];
  const unknownOwners: string[] = [];
  let dropped = 0;
  let invalidDue = 0;
  for (const raw of reply.data.actions) {
    const item = ItemSchema.safeParse(raw);
    if (!item.success) {
      dropped += 1;
      continue;
    }
    const { owner, task } = item.data;
    let due = item.data.due || null;
    if (due !== null && !isIsoDate(due)) {
      invalidDue += 1;
      due = null;
    }
    if (!known.has(owner.toLowerCase()) && !unknownOwners.includes(owner)) unknownOwners.push(owner);
    actions.push({ owner, task, due });
  }
  return { actions, dropped, unknownOwners, invalidDue };
});
