// Smoke emitter: a small "notes pipeline" trace + correlated logs, exported by the
// real OpenTelemetry JS SDK over OTLP/HTTP to the RCA-Bench collector.
//
//   node emit.mjs --endpoint http://127.0.0.1:4318 --protocol json|protobuf --run-id <id>
//
// Prints one JSON line on stdout: {trace_id, service, protocol, spans: {name: span_id}}.
// Deliberately uses *legacy* attribute names (code.filepath, gen_ai.system,
// gen_ai.usage.prompt_tokens, http.status_code) so the collector's alias handling is
// exercised; the Python emitter uses the current names.

import { parseArgs } from "node:util";
import { context, trace, SpanKind, SpanStatusCode, SeverityNumber } from "@opentelemetry/api";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { TracerProvider, SimpleSpanProcessor } from "@opentelemetry/sdk-trace";
import { LoggerProvider, SimpleLogRecordProcessor } from "@opentelemetry/sdk-logs";
import { OTLPTraceExporter as JsonTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { OTLPTraceExporter as ProtoTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { OTLPLogExporter as JsonLogExporter } from "@opentelemetry/exporter-logs-otlp-http";
import { OTLPLogExporter as ProtoLogExporter } from "@opentelemetry/exporter-logs-otlp-proto";

const { values: args } = parseArgs({
  options: {
    endpoint: { type: "string", default: "http://127.0.0.1:4318" },
    protocol: { type: "string", default: "json" },
    "run-id": { type: "string", default: "local" },
  },
});

const EXPORTERS = {
  json: [JsonTraceExporter, JsonLogExporter],
  protobuf: [ProtoTraceExporter, ProtoLogExporter],
};
if (!(args.protocol in EXPORTERS)) {
  console.error(`unknown --protocol ${args.protocol} (json | protobuf)`);
  process.exit(2);
}
const [TraceExporter, LogExporter] = EXPORTERS[args.protocol];
const endpoint = args.endpoint.replace(/\/+$/, "");
const service = `smoke-js-${args.protocol}-${args["run-id"]}`;
const FILE = "smoke/js/emit.mjs";

const resource = resourceFromAttributes({
  "service.name": service,
  "service.version": "1.2.3",
  "deployment.id": `deploy-${args["run-id"]}`,
  "deployment.environment": "smoke",
  "git.commit.sha": "0123456789abcdef0123456789abcdef01234567",
});

// Simple processors: export synchronously per span/log, so nothing is lost on exit.
const tracerProvider = new TracerProvider({
  resource,
  spanProcessors: [
    new SimpleSpanProcessor({ exporter: new TraceExporter({ url: `${endpoint}/v1/traces` }) }),
  ],
});
const loggerProvider = new LoggerProvider({
  resource,
  processors: [
    new SimpleLogRecordProcessor({ exporter: new LogExporter({ url: `${endpoint}/v1/logs` }) }),
  ],
});
const tracer = tracerProvider.getTracer("rca-smoke-js", "0.1.0");
const logger = loggerProvider.getLogger("rca-smoke-js", "0.1.0");

/** Start a child span of `parent` and return [span, ctx-with-span]. */
function child(name, parentCtx, options) {
  const span = tracer.startSpan(name, options, parentCtx);
  return [span, trace.setSpan(parentCtx, span)];
}

const spans = {};
const root = tracer.startSpan("notes.pipeline", {
  kind: SpanKind.SERVER,
  attributes: { "code.filepath": FILE, "code.lineno": 70, "code.function": "runPipeline" },
});
const rootCtx = trace.setSpan(context.active(), root);
spans["notes.pipeline"] = root.spanContext().spanId;
logger.emit({
  severityNumber: SeverityNumber.INFO,
  severityText: "INFO",
  body: "pipeline started",
  attributes: { "run.id": args["run-id"] },
  context: rootCtx,
});

const [chat] = child("chat mock-model", rootCtx, {
  kind: SpanKind.CLIENT,
  attributes: {
    "gen_ai.operation.name": "chat",
    "gen_ai.system": "mock",
    "gen_ai.request.model": "mock-model",
    "gen_ai.usage.prompt_tokens": 120,
    "gen_ai.usage.completion_tokens": 30,
    "gen_ai.response.finish_reasons": ["stop"],
  },
});
spans["chat mock-model"] = chat.spanContext().spanId;
chat.end();

const [tool, toolCtx] = child("execute_tool store_note", rootCtx, {
  kind: SpanKind.INTERNAL,
  attributes: {
    "gen_ai.operation.name": "execute_tool",
    "gen_ai.tool.name": "store_note",
    "code.filepath": FILE,
    "code.lineno": 108,
    "code.function": "storeNote",
    "code.namespace": "NotesStore",
  },
});
spans["execute_tool store_note"] = tool.spanContext().spanId;

const [http] = child("POST /notes", toolCtx, {
  kind: SpanKind.CLIENT,
  attributes: { "http.request.method": "POST", "http.status_code": 503 },
});
spans["POST /notes"] = http.spanContext().spanId;
http.setStatus({ code: SpanStatusCode.ERROR, message: "upstream unavailable" });
http.end();

const err = new Error("notes store returned 503");
err.name = "StoreUnavailableError";
tool.recordException(err);
tool.setStatus({ code: SpanStatusCode.ERROR, message: err.message });
logger.emit({
  severityNumber: SeverityNumber.ERROR,
  severityText: "ERROR",
  body: "failed to store note",
  attributes: { "error.type": err.name },
  context: toolCtx,
});
tool.end();

root.setStatus({ code: SpanStatusCode.ERROR, message: "pipeline failed" });
root.end();

try {
  await tracerProvider.forceFlush();
  await loggerProvider.forceFlush();
} finally {
  await tracerProvider.shutdown();
  await loggerProvider.shutdown();
}

console.log(
  JSON.stringify({
    trace_id: root.spanContext().traceId,
    service,
    protocol: args.protocol,
    spans,
  }),
);
