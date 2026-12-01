# notes-pipeline

A target app for the benchmark, written in TypeScript and run on Node. It turns a
meeting transcript into a summary and action items, stores them in Postgres and
notifies a webhook. It runs fully offline against [`mock-llm`](../mock-llm) and is
traced with the OpenTelemetry JS SDK (3.x), exporting OTLP/HTTP protobuf.

```
notes-pipeline run ─► notes.pipeline
                      ├─ notes.load_transcript
                      ├─ notes.summarize ──────── chat mock-model          (one span per attempt)
                      ├─ notes.extract_actions ── chat mock-model          (JSON mode, zod-validated)
                      ├─ notes.store ──────────── connect postgresql, CREATE / INSERT / DELETE notes_pipeline.*
                      └─ notes.notify ─────────── POST                     (best effort)
```

## Run

There is no build step. Node ≥ 22.18 runs the `.ts` sources directly (type
stripping), so line numbers in spans and stack traces are the real source lines.

```bash
npm ci --prefix apps/notes-pipeline
docker compose up -d                                   # Postgres + Redis
uv run rca-collector & uv run rca-worker &             # OTLP collector on :4318
MOCK_LLM_CONFIG="apps/mock-llm/responses;apps/notes-pipeline/mock" uv run rca-mock-llm &   # ':' on Linux/macOS
DATABASE_URL=postgresql://rca:rca@127.0.0.1:5432/rca node apps/notes-pipeline/src/cli.ts run launch-review
# {"trace_id": "…", "transcript_id": "launch-review", "summary": "…", "actions": [3 items], "stored": true, "notified": true}
```

The bundled transcripts are `launch-review` (3 actions), `support-sync` (2) and
`warehouse-retro` (1). You can also pass any `path/to/<id>.txt`. A transcript the mock
does not know gets a generic summary and no actions.

Each run is one trace. The `trace_id` is printed as JSON on stdout. The exit code is
1 if the run failed (the trace is still flushed) and 2 on bad usage. An unreachable
collector only prints a warning on stderr.

## Scenarios

`node apps/notes-pipeline/src/cli.ts run --scenario <id>` runs a named, fixed input from
[`scenarios.json`](scenarios.json); `node apps/notes-pipeline/src/cli.ts run --list` lists them. This is the
entry point the fault injector and the benchmark use. The JSON output is the
normal command's output plus `scenario`, `expectation_met` and
`expectation_failures`. A healthy run must produce the output in the scenario's
`expect` block: `contains` (case-insensitive substring, or list element),
`equals` (exact JSON) and `length`. The root span gets `notes.scenario`. Exit code 2
for an unknown scenario.

Scenarios: `launch-review`, `support-sync` and `warehouse-retro` (no setup; the
schema is created on first store). `stored` and `notified` must both be true.

`uv run python smoke/run_apps.py` runs every scenario of all 3 apps against real
collector, worker, query and mock-llm processes. It checks that each trace
arrives as one complete span tree.

Checks: `npm run lint` runs prettier and `tsc --noEmit` (TypeScript 7). `npm test`
runs `node:test` against the real mock-llm from the repo's venv and a throwaway
Postgres DB. `npm run coverage` reports coverage. `uv run pytest -m ""` runs lint
and tests too.

## Transcript format

```
# Title: Lumen Home S2 Pro launch review
# Date: 2026-11-24
Mara: Launch is still set for December 8.
Tomas: I will update the pricing page by Friday.
```

## Configuration (env)

| Variable | Default | |
|---|---|---|
| `NOTES_DATABASE_URL` | `$DATABASE_URL` | Postgres (schema `notes_pipeline`, created on first run) |
| `NOTES_LLM_BASE_URL` | `$MOCK_LLM_URL/v1` | `MOCK_LLM_URL` defaults to `http://127.0.0.1:8090` |
| `NOTES_LLM_API_KEY` / `NOTES_CHAT_MODEL` | `mock-key` / `mock-model` | |
| `NOTES_LLM_TIMEOUT_MS` / `NOTES_LLM_MAX_RETRIES` / `NOTES_LLM_MAX_BACKOFF_MS` | `30000` / `2` / `10000` | retries honour `retry-after` |
| `NOTES_TEMPERATURE` / `NOTES_MAX_TOKENS` | `0` / `512` | |
| `NOTES_WEBHOOK_URL` | `$MOCK_LLM_URL/stub/notes-webhook` | |
| `NOTES_NOTIFY` / `NOTES_HTTP_TIMEOUT_MS` | `true` / `5000` | |
| `NOTES_CAPTURE_CONTENT` | `true` | prompts/completions on chat spans |
| `NOTES_TRANSCRIPTS_DIR` | `transcripts/` | |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://127.0.0.1:4318` | |
| `NOTES_SERVICE_VERSION`, `DEPLOYMENT_ID`, `DEPLOYMENT_ENVIRONMENT`, `RCA_GIT_SHA` | | resource attributes |

## Telemetry choices (relevant for RCA)

- **`code.*` on every span and log.** JavaScript has no `co_firstlineno`, so `located(fn)` / `traced(name, fn)` read the call site from the V8 stack at module load. They then look for `function <name>(` a few lines below, so `code.line.number` is the function's own line even in a multi-line `traced(` call. `code.function.name` is `<module>.<function>`, for example `store.saveNote`.
- **Same conventions as the Python apps.**
  - Attribute names follow current semconv (`gen_ai.provider.name`, `code.file.path`, `db.system.name`).
  - There is one `chat` span per LLM attempt (the SDK's retries are off).
  - `error.type` is the same on the failing leaf span and on every ancestor that re-raises the error. In order of preference it is:
    - the HTTP status;
    - the error's `code` (a pg SQLSTATE, or a system code such as `ENOENT` / `ECONNREFUSED`, also found inside `cause` or `AggregateError`);
    - the class name.
  - `exception.type` is always the real class name (pg's `name` is `"error"`, openai's is `"Error"`).
  - `x-should-retry` is honoured.
  - `finish_reason=length` logs a WARN.
  - COMMIT and ROLLBACK are their own spans.
  - The exception event carries `exception.escaped`. The JS SDK has no such flag, so the app writes the event itself.
- **Fatal vs silent.**
  - **Fatal:** a non-JSON extraction reply (`ActionsParseError`), DB errors and LLM errors that remain after retries fail the run.
  - **Webhook failures** are best effort: the `notes.notify` and `POST` spans are ERROR, an ERROR log is written, and the result has `notified: false`, but the exit code is 0.
  - **Bad action items** are dropped or repaired with WARN logs and `notes.*` counters on `notes.extract_actions`: no owner or task, an owner who never spoke, a due date that is not `YYYY-MM-DD`. These are not span errors.
- **URLs are redacted.** `url.full` and error texts drop userinfo, query, fragment and token-like path segments (Slack-style webhook secrets become `REDACTED`).
- **Known limits:**
  - `ensureSchema` runs `CREATE … IF NOT EXISTS` on every run, so concurrent first runs can race. The benchmark runs serially.
  - A malformed `# Date:` header is not validated at load. It fails at `INSERT notes_pipeline.notes` with SQLSTATE 22008.
  - The `.txt` path form reads any file the operator names.
  - A pg connect timeout is a plain `Error` (`error.type=Error`).
  - `recordError` reads the SDK span's `attributes` to keep a leaf `error.type`.
- **Mock-rule collision.** The extraction prompt avoids the phrase "return json", which a generic rule in `mock-llm/responses/example.yaml` matches.
