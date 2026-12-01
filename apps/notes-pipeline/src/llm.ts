// OpenAI-compatible chat client with OTel GenAI spans (semconv gen_ai.*), one per attempt.
//
// The SDK's own retries are off (maxRetries: 0): this client retries, so every HTTP
// attempt is its own CLIENT span (`chat <model>`) and rate limits or timeouts are
// visible in the trace instead of hidden inside the SDK.

import { type Attributes, type Span, SpanKind } from "@opentelemetry/api";
import OpenAI, { APIConnectionError, APIError } from "openai";
import { ConfigError, type Settings } from "./config.ts";
import { codeAttributes, errorType, inSpan, located, log, recordError } from "./telemetry.ts";

export const RETRYABLE_STATUS: ReadonlySet<number> = new Set([408, 409, 429, 500, 502, 503, 504]);
export const MAX_CONTENT_CHARS = 4000;
const DEFAULT_PORTS: Record<string, number> = { "http:": 80, "https:": 443 };

export interface ChatMessage {
  readonly role: "system" | "user" | "assistant";
  readonly content: string;
}

export interface ChatResult {
  readonly content: string;
  readonly responseId: string;
  readonly responseModel: string;
  readonly finishReason: string | null;
  readonly inputTokens: number | null;
  readonly outputTokens: number | null;
}

export interface ChatOptions {
  /** Ask for a JSON object (`response_format: json_object`). */
  readonly json?: boolean;
}

export interface Llm {
  readonly settings: Settings;
  readonly client: OpenAI;
  readonly server: Attributes;
}

export function serverAttributes(baseUrl: string): Attributes {
  let url: URL;
  try {
    url = new URL(baseUrl);
  } catch {
    throw new ConfigError(`LLM base URL ${JSON.stringify(baseUrl)} is not a URL`);
  }
  const defaultPort = DEFAULT_PORTS[url.protocol];
  if (defaultPort === undefined || !url.hostname) {
    throw new ConfigError(`LLM base URL ${JSON.stringify(baseUrl)} needs an http(s) scheme and a host`);
  }
  return { "server.address": url.hostname, "server.port": url.port ? Number(url.port) : defaultPort };
}

export function createLlm(settings: Settings, client?: OpenAI): Llm {
  return {
    settings,
    server: serverAttributes(settings.llmBaseUrl),
    client:
      client ??
      new OpenAI({
        baseURL: settings.llmBaseUrl,
        apiKey: settings.llmApiKey,
        timeout: settings.llmTimeoutMs,
        maxRetries: 0,
      }),
  };
}

/** Messages as JSON with each content capped (stays valid JSON). */
export function messagesJson(messages: readonly ChatMessage[]): string {
  return JSON.stringify(
    messages.map((m) =>
      m.content.length > MAX_CONTENT_CHARS
        ? { ...m, content: `${m.content.slice(0, MAX_CONTENT_CHARS)}…` }
        : m,
    ),
  );
}

/** The server's requested delay in ms, if present and sane (finite, >= 0). */
export function retryAfterMs(headers: Headers | undefined): number | null {
  for (const [name, factor] of [
    ["retry-after-ms", 1],
    ["retry-after", 1000],
  ] as const) {
    const raw = headers?.get(name);
    if (!raw) continue;
    const value = Number(raw) * factor;
    if (Number.isFinite(value) && value >= 0) return value;
  }
  return null;
}

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

type Attempt = { readonly result: ChatResult } | { readonly retryInMs: number };

/** One chat completion, retried on 408/409/429/5xx, timeouts and connection errors. */
export const chat = located(async function chat(
  llm: Llm,
  messages: readonly ChatMessage[],
  options: ChatOptions = {},
): Promise<ChatResult> {
  const { settings } = llm;
  const attempts = settings.llmMaxRetries + 1;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    const attributes: Attributes = {
      "gen_ai.operation.name": "chat",
      "gen_ai.provider.name": settings.llmProvider,
      "gen_ai.request.model": settings.chatModel,
      "gen_ai.request.temperature": settings.temperature,
      "gen_ai.request.max_tokens": settings.maxTokens,
      ...(options.json ? { "gen_ai.output.type": "json" } : {}),
      "notes.llm.attempt": attempt,
      ...llm.server,
      ...codeAttributes(chat),
    };
    const outcome = await inSpan(
      `chat ${settings.chatModel}`,
      { kind: SpanKind.CLIENT, attributes, record: false }, // onError records precisely
      (span) => tryOnce(llm, span, messages, options, attempt, attempts),
    );
    if ("result" in outcome) return outcome.result;
    await sleep(outcome.retryInMs);
  }
  throw new Error("unreachable");
});

async function tryOnce(
  llm: Llm,
  span: Span,
  messages: readonly ChatMessage[],
  options: ChatOptions,
  attempt: number,
  attempts: number,
): Promise<Attempt> {
  const { settings } = llm;
  if (settings.captureContent) span.setAttribute("gen_ai.input.messages", messagesJson(messages));
  try {
    const res = await llm.client.chat.completions.create({
      model: settings.chatModel,
      messages: messages.map((m) => ({ role: m.role, content: m.content })),
      temperature: settings.temperature,
      max_completion_tokens: settings.maxTokens,
      ...(options.json ? { response_format: { type: "json_object" as const } } : {}),
    });
    const choice = res.choices[0];
    if (!choice) throw new Error("chat completion has no choices");
    const result: ChatResult = {
      content: choice.message.content ?? "",
      responseId: res.id,
      responseModel: res.model,
      finishReason: choice.finish_reason ?? null,
      inputTokens: res.usage?.prompt_tokens ?? null,
      outputTokens: res.usage?.completion_tokens ?? null,
    };
    recordResult(span, result, settings.captureContent);
    return { result };
  } catch (err) {
    const delay = onError(span, err, attempt, attempts, settings.llmMaxBackoffMs);
    if (delay === null) throw err;
    // logged inside the span, so the log correlates to the failed attempt
    log.warn(
      `chat ${settings.chatModel} attempt ${attempt}/${attempts} failed (${errorType(err)}); retrying in ${delay}ms`,
    );
    return { retryInMs: delay };
  }
}

/** `x-should-retry` (sent by OpenAI and mock-llm) overrides the status-based decision. */
function shouldRetryHeader(headers: Headers | undefined): boolean | null {
  const raw = headers?.get("x-should-retry")?.trim().toLowerCase();
  return raw === "true" ? true : raw === "false" ? false : null;
}

/** Record the failure on the span; return the retry delay in ms, or null to give up. */
function onError(
  span: Span,
  err: unknown,
  attempt: number,
  attempts: number,
  maxBackoffMs: number,
): number | null {
  let retryable = err instanceof APIConnectionError; // includes APIConnectionTimeoutError
  let retryAfter: number | null = null;
  if (err instanceof APIError && err.status !== undefined) {
    span.setAttribute("http.response.status_code", err.status);
    retryable = shouldRetryHeader(err.headers) ?? RETRYABLE_STATUS.has(err.status);
    retryAfter = retryAfterMs(err.headers);
  }
  const willRetry = retryable && attempt < attempts;
  recordError(span, err, !willRetry);
  span.setAttribute("notes.llm.will_retry", willRetry);
  if (!willRetry) return null;
  if (retryAfter !== null) span.setAttribute("notes.llm.retry_after_ms", retryAfter); // as asked
  const backoff = retryAfter ?? 500 * 2 ** (attempt - 1);
  const delay = Math.max(0, Math.min(backoff, maxBackoffMs));
  span.setAttribute("notes.llm.retry_delay_ms", delay);
  return delay;
}

function recordResult(span: Span, result: ChatResult, capture: boolean): void {
  span.setAttribute("gen_ai.response.id", result.responseId);
  span.setAttribute("gen_ai.response.model", result.responseModel);
  if (result.finishReason) span.setAttribute("gen_ai.response.finish_reasons", [result.finishReason]);
  if (result.inputTokens !== null) span.setAttribute("gen_ai.usage.input_tokens", result.inputTokens);
  if (result.outputTokens !== null) span.setAttribute("gen_ai.usage.output_tokens", result.outputTokens);
  if (result.finishReason === "length") {
    // not an error by itself: the caller may store a cut-off text (silent) or fail to parse it
    log.warn(`chat ${result.responseModel} output was truncated at max_tokens (finish_reason=length)`);
  }
  if (capture) {
    span.setAttribute(
      "gen_ai.output.messages",
      messagesJson([{ role: "assistant", content: result.content }]),
    );
  }
}
