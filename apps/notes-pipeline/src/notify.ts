// Webhook notification (best effort): POST the stored note as JSON, one CLIENT span.

import { SpanKind, trace } from "@opentelemetry/api";
import type { ActionItem } from "./actions.ts";
import { codeAttributes, inSpan, located, traced } from "./telemetry.ts";

const DEFAULT_PORTS: Record<string, number> = { "http:": 80, "https:": 443 };
const MAX_ERROR_BODY = 500;

export class HttpError extends Error {
  override name = "HttpError";
  readonly status: number;
  constructor(status: number, url: string, body: string) {
    super(`HTTP ${status} from ${url}: ${body.slice(0, 200)}`);
    this.status = status;
  }
}

// A path segment that looks like a token (Slack/Teams/Zapier webhooks keep their secret
// in the path): long, or mixing letters and digits over 12+ characters.
const SECRETISH = /^(?=.{24,}$)|^(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9_-]{12,}$/;

/** `url` without userinfo, query, fragment or token-like path segments. */
export function redact(url: string): string {
  try {
    const u = new URL(url);
    const pathname = u.pathname
      .split("/")
      .map((segment) => (SECRETISH.test(decodeURIComponent(segment)) ? "REDACTED" : segment))
      .join("/");
    return `${u.protocol}//${u.host}${pathname}`;
  } catch {
    return "(invalid url)";
  }
}

export const postJson = located(async function postJson(
  url: string,
  body: unknown,
  timeoutMs: number,
): Promise<number> {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error(`webhook URL ${redact(url)} is not a URL`);
  }
  const defaultPort = DEFAULT_PORTS[parsed.protocol];
  if (defaultPort === undefined) throw new Error(`webhook URL ${redact(url)} needs an http(s) scheme`);
  const attributes = {
    "http.request.method": "POST",
    "url.full": redact(url),
    "server.address": parsed.hostname,
    "server.port": parsed.port ? Number(parsed.port) : defaultPort,
    ...codeAttributes(postJson),
  };
  return inSpan("POST", { kind: SpanKind.CLIENT, attributes }, async (span) => {
    const payload = JSON.stringify(body);
    span.setAttribute("http.request.body.size", Buffer.byteLength(payload));
    // a connection failure is fetch's TypeError with the real reason (ECONNREFUSED, ...) in
    // `cause`, a timeout a TimeoutError: errorType() reports either precisely
    const response = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/json" },
      body: payload,
      signal: AbortSignal.timeout(timeoutMs),
    });
    span.setAttribute("http.response.status_code", response.status);
    if (!response.ok) {
      span.setAttribute("error.type", String(response.status));
      const text = (await response.text()).slice(0, MAX_ERROR_BODY);
      throw new HttpError(response.status, redact(url), text);
    }
    await response.arrayBuffer(); // drain the body
    return response.status;
  });
});

export interface NotePayload {
  readonly transcript_id: string;
  readonly title: string;
  readonly summary: string;
  readonly actions: readonly ActionItem[];
}

export const notify = traced(
  "notes.notify",
  async function notify(url: string, payload: NotePayload, timeoutMs: number): Promise<number> {
    trace.getActiveSpan()?.setAttribute("notes.webhook.url", redact(url));
    return postJson(url, payload, timeoutMs);
  },
);
