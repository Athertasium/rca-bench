// OpenTelemetry setup (traces + logs over OTLP/HTTP protobuf) and span helpers.
//
// Every app span carries code.function.name / code.file.path (repo-relative) /
// code.line.number so the RCA agent can fetch the source behind a span. JavaScript
// has no co_firstlineno, so `located(fn)` / `traced(name, fn)` read the *definition*
// site from the V8 stack when the module is loaded. Node's type stripping keeps .ts
// line numbers unchanged, so they point at the real source.

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { type Attributes, context, type Span, SpanKind, SpanStatusCode, trace } from "@opentelemetry/api";
import { AsyncLocalStorageContextManager } from "@opentelemetry/context-async-hooks";
import { OTLPLogExporter } from "@opentelemetry/exporter-logs-otlp-proto";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { type Resource, resourceFromAttributes } from "@opentelemetry/resources";
import { BatchLogRecordProcessor, LoggerProvider } from "@opentelemetry/sdk-logs";
import { BatchSpanProcessor, TracerProvider } from "@opentelemetry/sdk-trace";
import { logs } from "@opentelemetry/api";
import { PACKAGE_VERSION } from "./config.ts";

export const SERVICE_NAME = "notes-pipeline";
export const SCOPE = "rca_notes_pipeline";
export const REPO_ROOT = fileURLToPath(new URL("../../..", import.meta.url));

export const tracer = trace.getTracer(SCOPE, PACKAGE_VERSION);

// --- code location ---------------------------------------------------------------------

export interface Location {
  readonly file: string; // repo-relative POSIX path (absolute if outside the repo)
  readonly line: number;
}

const FRAME = /\(?((?:file:\/\/\/|[A-Za-z]:[\\/]|\/)[^()]*?):(\d+):\d+\)?$/;

export function repoPath(fileOrUrl: string): string {
  const file = fileOrUrl.startsWith("file:") ? fileURLToPath(fileOrUrl) : fileOrUrl;
  const rel = path.relative(REPO_ROOT, file);
  if (rel.startsWith("..") || path.isAbsolute(rel)) return file.split(path.sep).join("/");
  return rel.split(path.sep).join("/");
}

/** The source location `depth` frames above the caller of this function. */
export function callerLocation(depth = 1): Location | undefined {
  const frames = (new Error().stack ?? "").split("\n").slice(1); // drop "Error"
  const frame = frames[1 + depth]; // [0] = callerLocation, [1] = its caller
  const match = frame ? FRAME.exec(frame.trim()) : null;
  if (!match?.[1] || !match[2]) return undefined;
  return { file: repoPath(match[1]), line: Number(match[2]) };
}

function moduleOf(file: string): string {
  return path.posix.basename(file).replace(/\.[cm]?[jt]s$/, "");
}

const LOCATIONS = new WeakMap<object, Attributes>();
const SOURCE_LINES = new Map<string, readonly string[]>();
const LOOKAHEAD_LINES = 6;

/** The line of `function <name>(` at or just below `where` (a multi-line `traced(` call
 * puts the name and the function on different lines); `where` if not found. */
function definitionLine(where: Location, fnName: string): number {
  const file = path.isAbsolute(where.file) ? where.file : path.join(REPO_ROOT, where.file);
  let lines = SOURCE_LINES.get(file);
  if (!lines) {
    try {
      lines = readFileSync(file, "utf8").split("\n");
    } catch {
      return where.line;
    }
    SOURCE_LINES.set(file, lines);
  }
  const needle = new RegExp(`\\bfunction\\s+${fnName}\\s*[(<]`);
  for (let i = where.line - 1; i < Math.min(lines.length, where.line - 1 + LOOKAHEAD_LINES); i++) {
    if (needle.test(lines[i] ?? "")) return i + 1;
  }
  return where.line;
}

function codeAttrs(fnName: string, where: Location | undefined): Attributes {
  if (!where) return { "code.function.name": fnName };
  const named = /^[A-Za-z_$][\w$]*$/.test(fnName);
  return {
    "code.function.name": `${moduleOf(where.file)}.${fnName}`,
    "code.file.path": where.file,
    "code.line.number": named ? definitionLine(where, fnName) : where.line,
  };
}

/** Remember where `fn` is defined (call it as `const f = located(function f() {...})`). */
export function located<F extends (...args: never[]) => unknown>(fn: F): F {
  LOCATIONS.set(fn, codeAttrs(fn.name || "anonymous", callerLocation(1)));
  return fn;
}

export function codeAttributes(fn: object): Attributes {
  return LOCATIONS.get(fn) ?? { "code.function.name": (fn as { name?: string }).name ?? "anonymous" };
}

// --- spans -------------------------------------------------------------------------------

export function errorMessage(err: unknown): string {
  return err instanceof Error ? `${err.name}: ${err.message}` : String(err);
}

/** Mark `span` failed by `err`; keeps an `error.type` the caller already set.
 *
 * Writes the `exception` event itself: the JS SDK's recordException has no
 * `exception.escaped` flag, which tells the RCA agent whether the error left the span. */
export function recordError(span: Span, err: unknown, escaped = true, type?: string): void {
  // a type the span's own code already set (e.g. a SQLSTATE) wins over the derived one
  const existing = (span as unknown as { attributes?: Attributes }).attributes?.["error.type"];
  span.setAttribute("error.type", type ?? (existing !== undefined ? String(existing) : errorType(err)));
  span.addEvent("exception", {
    "exception.type": errorName(err),
    "exception.message": (err instanceof Error ? err.message : String(err)).slice(0, 2000),
    ...(err instanceof Error && err.stack ? { "exception.stacktrace": err.stack } : {}),
    "exception.escaped": escaped,
  });
  span.setStatus({ code: SpanStatusCode.ERROR, message: errorMessage(err).slice(0, 500) });
}

/** The error's class name (openai leaves `name` as "Error", pg sets "error"). */
export function errorName(err: unknown): string {
  if (!(err instanceof Error)) return typeof err;
  if (err.name && err.name.toLowerCase() !== "error") return err.name;
  return err.constructor.name || "Error";
}

function codeOf(value: unknown): string | undefined {
  const code = (value as { code?: unknown } | null | undefined)?.code;
  return typeof code === "string" && code ? code : undefined;
}

/** What `error.type` should say, the same on the failing leaf span and its ancestors:
 * an HTTP status (openai errors, HttpError), else a `code` (SQLSTATE for pg, ENOENT /
 * ECONNREFUSED for system errors, also inside `cause` or an AggregateError), else the
 * class name. */
export function errorType(err: unknown): string {
  if (err && typeof err === "object") {
    const status = (err as { status?: unknown }).status;
    if (typeof status === "number" && Number.isInteger(status)) return String(status);
    const own = codeOf(err);
    if (own) return own;
    const errors = (err as { errors?: unknown }).errors;
    const nested = Array.isArray(errors) ? errors.map(codeOf).find(Boolean) : undefined;
    if (nested) return nested;
    const cause = (err as { cause?: unknown }).cause;
    // only unwrap generic wrappers (fetch's TypeError): a specific class name is better
    // evidence than its cause (e.g. openai's APIConnectionTimeoutError)
    const generic = ["Error", "TypeError"].includes(errorName(err));
    if (generic && cause && cause !== err) {
      const fromCause =
        codeOf(cause) ??
        (Array.isArray((cause as { errors?: unknown }).errors)
          ? (cause as { errors: unknown[] }).errors.map(codeOf).find(Boolean)
          : undefined);
      if (fromCause) return fromCause;
    }
  }
  return errorName(err);
}

export interface SpanOptions {
  readonly kind?: SpanKind;
  readonly attributes?: Attributes;
  /** Record a thrown error on the span (default true); false when `body` already did. */
  readonly record?: boolean;
}

/** Run `body` in an active span; exceptions are recorded (escaped) and re-thrown. */
export async function inSpan<R>(
  name: string,
  options: SpanOptions,
  body: (span: Span) => Promise<R>,
): Promise<R> {
  const attributes = Object.fromEntries(
    Object.entries(options.attributes ?? {}).filter(([, v]) => v !== undefined && v !== null),
  );
  return tracer.startActiveSpan(
    name,
    { kind: options.kind ?? SpanKind.INTERNAL, attributes },
    async (span) => {
      try {
        return await body(span);
      } catch (err) {
        if (options.record !== false) recordError(span, err);
        throw err;
      } finally {
        span.end();
      }
    },
  );
}

/** `fn` run in a span named `name`, with its definition site as code.* attributes. */
export function traced<A extends unknown[], R>(
  name: string,
  fn: (...args: A) => Promise<R>,
  kind: SpanKind = SpanKind.INTERNAL,
): (...args: A) => Promise<R> {
  const attributes = codeAttrs(fn.name || "anonymous", callerLocation(1));
  const wrapper = (...args: A): Promise<R> => inSpan(name, { kind, attributes }, () => fn(...args));
  LOCATIONS.set(wrapper, attributes);
  return wrapper;
}

// --- logs ----------------------------------------------------------------------------------

type Level = "debug" | "info" | "warn" | "error";
const SEVERITY: Record<Level, [number, string]> = {
  debug: [5, "DEBUG"],
  info: [9, "INFO"],
  warn: [13, "WARN"],
  error: [17, "ERROR"],
};
const otelLogger = logs.getLogger(SCOPE, PACKAGE_VERSION);
let echo = true;

/** Log to stderr and as an OTel log record (correlated with the active span). */
function emit(level: Level, message: string, attributes: Attributes = {}): void {
  const [severityNumber, severityText] = SEVERITY[level];
  const where = callerLocation(2);
  otelLogger.emit({
    severityNumber,
    severityText,
    body: message,
    context: context.active(),
    attributes: {
      ...attributes,
      ...(where ? { "code.file.path": where.file, "code.line.number": where.line } : {}),
    },
  });
  if (echo) {
    // one record per line: escape newlines (messages can quote LLM output)
    const line = message.replace(/\r/g, "\\r").replace(/\n/g, "\\n");
    process.stderr.write(`${new Date().toISOString()} ${severityText} ${SCOPE} ${line}\n`);
  }
}

export const log = {
  debug: (m: string, a?: Attributes) => emit("debug", m, a),
  info: (m: string, a?: Attributes) => emit("info", m, a),
  warn: (m: string, a?: Attributes) => emit("warn", m, a),
  error: (m: string, a?: Attributes) => emit("error", m, a),
  /** Tests: stop echoing to stderr. */
  quiet: (value = true) => {
    echo = !value;
  },
};

// --- providers -----------------------------------------------------------------------------

let contextManagerInstalled = false;

/** Async context propagation (needed for parent/child spans across awaits). */
export function installContextManager(): void {
  if (contextManagerInstalled) return;
  context.setGlobalContextManager(new AsyncLocalStorageContextManager().enable());
  contextManagerInstalled = true;
}

export function gitRevision(env: NodeJS.ProcessEnv = process.env): string | undefined {
  const fromEnv = env.RCA_GIT_SHA?.trim();
  if (fromEnv) return fromEnv;
  try {
    const out = execFileSync("git", ["rev-parse", "HEAD"], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      timeout: 5_000,
      stdio: ["ignore", "pipe", "ignore"],
    });
    return out.trim() || undefined;
  } catch {
    return undefined;
  }
}

export function buildResource(env: NodeJS.ProcessEnv = process.env): Resource {
  const attrs: Attributes = {
    "service.name": SERVICE_NAME,
    "service.version": env.NOTES_SERVICE_VERSION?.trim() || PACKAGE_VERSION,
    "deployment.environment.name": env.DEPLOYMENT_ENVIRONMENT?.trim() || "dev",
  };
  const deploymentId = env.DEPLOYMENT_ID?.trim();
  if (deploymentId) attrs["deployment.id"] = deploymentId;
  const revision = gitRevision(env);
  if (revision) attrs["vcs.ref.head.revision"] = revision;
  return resourceFromAttributes(attrs);
}

export interface Telemetry {
  shutdown(): Promise<void>;
}

/** Export spans and logs to `endpoint` (default $OTEL_EXPORTER_OTLP_ENDPOINT). */
export function initTelemetry(endpoint?: string): Telemetry {
  installContextManager();
  const base = (endpoint ?? process.env.OTEL_EXPORTER_OTLP_ENDPOINT ?? "http://127.0.0.1:4318")
    .trim()
    .replace(/\/+$/, "");
  const resource = buildResource();
  const tracerProvider = new TracerProvider({
    resource,
    spanProcessors: [
      new BatchSpanProcessor({ exporter: new OTLPTraceExporter({ url: `${base}/v1/traces` }) }),
    ],
  });
  const loggerProvider = new LoggerProvider({
    resource,
    processors: [new BatchLogRecordProcessor({ exporter: new OTLPLogExporter({ url: `${base}/v1/logs` }) })],
  });
  trace.setGlobalTracerProvider(tracerProvider);
  logs.setGlobalLoggerProvider(loggerProvider);
  return {
    /** Flush and stop exporters. Never throws: an unreachable collector must not change
     * the run's outcome (the error is reported on stderr instead). */
    async shutdown() {
      for (const [what, provider] of [
        ["spans", tracerProvider],
        ["logs", loggerProvider],
      ] as const) {
        try {
          await provider.shutdown();
        } catch (err) {
          process.stderr.write(`telemetry: could not export ${what}: ${errorMessage(err)}
`);
        }
      }
    },
  };
}
