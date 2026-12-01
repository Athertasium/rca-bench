// Settings from environment variables (every knob a fault might turn lives here).

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export const APP_ROOT = fileURLToPath(new URL("..", import.meta.url)); // apps/notes-pipeline/
export const DEFAULT_TRANSCRIPTS = fileURLToPath(new URL("../transcripts", import.meta.url));

export const PACKAGE_VERSION: string = (
  JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")) as {
    version: string;
  }
).version;

export class ConfigError extends Error {
  override name = "ConfigError";
}

export interface Settings {
  readonly databaseUrl: string; // "" -> the store step fails (it is part of the pipeline)
  readonly llmBaseUrl: string;
  readonly llmApiKey: string;
  readonly llmProvider: string; // gen_ai.provider.name: the API flavour spoken
  readonly chatModel: string;
  readonly temperature: number;
  readonly maxTokens: number;
  readonly llmTimeoutMs: number;
  readonly llmMaxRetries: number;
  readonly llmMaxBackoffMs: number;
  readonly webhookUrl: string;
  readonly notify: boolean;
  readonly httpTimeoutMs: number;
  readonly captureContent: boolean; // prompts/completions on GenAI spans
  readonly transcriptsDir: string;
}

// 127.0.0.1, not localhost: on Windows "localhost" tries ::1 first (+2s per connection).
const DEFAULT_MOCK_URL = "http://127.0.0.1:8090";

export function defaultSettings(overrides: Partial<Settings> = {}): Settings {
  return {
    databaseUrl: "",
    llmBaseUrl: `${DEFAULT_MOCK_URL}/v1`,
    llmApiKey: "mock-key",
    llmProvider: "openai",
    chatModel: "mock-model",
    temperature: 0,
    maxTokens: 512,
    llmTimeoutMs: 30_000,
    llmMaxRetries: 2,
    llmMaxBackoffMs: 10_000,
    webhookUrl: `${DEFAULT_MOCK_URL}/stub/notes-webhook`,
    notify: true,
    httpTimeoutMs: 5_000,
    captureContent: true,
    transcriptsDir: DEFAULT_TRANSCRIPTS,
    ...overrides,
  };
}

type Env = Record<string, string | undefined>;

function str(env: Env, name: string, fallback: string): string {
  const value = env[name]?.trim();
  return value ? value : fallback;
}

function num(
  env: Env,
  name: string,
  fallback: number,
  { min = 0, max = Number.POSITIVE_INFINITY, integer = false } = {},
): number {
  const raw = str(env, name, String(fallback));
  const value = Number(raw);
  if (!Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
    const kind = integer ? "an integer" : "a finite number";
    throw new ConfigError(`${name}=${JSON.stringify(raw)} must be ${kind} in [${min}, ${max}]`);
  }
  return value;
}

function bool(env: Env, name: string, fallback: boolean): boolean {
  const raw = str(env, name, fallback ? "true" : "false").toLowerCase();
  if (["1", "true", "yes", "on"].includes(raw)) return true;
  if (["0", "false", "no", "off"].includes(raw)) return false;
  throw new ConfigError(`${name}=${JSON.stringify(raw)} is not a boolean`);
}

export function settingsFromEnv(env: Env = process.env): Settings {
  const d = defaultSettings();
  const mock = str(env, "MOCK_LLM_URL", DEFAULT_MOCK_URL).replace(/\/+$/, "");
  return {
    databaseUrl: str(env, "NOTES_DATABASE_URL", env.DATABASE_URL?.trim() ?? ""),
    llmBaseUrl: str(env, "NOTES_LLM_BASE_URL", `${mock}/v1`),
    llmApiKey: str(env, "NOTES_LLM_API_KEY", d.llmApiKey),
    llmProvider: str(env, "NOTES_LLM_PROVIDER", d.llmProvider),
    chatModel: str(env, "NOTES_CHAT_MODEL", d.chatModel),
    temperature: num(env, "NOTES_TEMPERATURE", d.temperature, { max: 2 }),
    maxTokens: num(env, "NOTES_MAX_TOKENS", d.maxTokens, { min: 1, integer: true }),
    llmTimeoutMs: num(env, "NOTES_LLM_TIMEOUT_MS", d.llmTimeoutMs, { min: 1, integer: true }),
    llmMaxRetries: num(env, "NOTES_LLM_MAX_RETRIES", d.llmMaxRetries, { integer: true }),
    llmMaxBackoffMs: num(env, "NOTES_LLM_MAX_BACKOFF_MS", d.llmMaxBackoffMs, { integer: true }),
    webhookUrl: str(env, "NOTES_WEBHOOK_URL", `${mock}/stub/notes-webhook`),
    notify: bool(env, "NOTES_NOTIFY", d.notify),
    httpTimeoutMs: num(env, "NOTES_HTTP_TIMEOUT_MS", d.httpTimeoutMs, { min: 1, integer: true }),
    captureContent: bool(env, "NOTES_CAPTURE_CONTENT", d.captureContent),
    transcriptsDir: str(env, "NOTES_TRANSCRIPTS_DIR", d.transcriptsDir),
  };
}
