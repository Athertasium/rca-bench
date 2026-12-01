# rag-qa

A target app for the benchmark: retrieval-augmented question answering over a
small fictional product handbook (`corpus/`). It runs fully offline against
[`mock-llm`](../mock-llm) and pgvector, and every step is traced with
OpenTelemetry.

```
rag-qa ask ──► rag.answer ─┬─ rag.retrieve ─┬─ embeddings mock-embed   (gen_ai.*)
                           │                └─ SELECT rag_qa.chunks    (db.*)
                           ├─ rag.build_prompt
                           ├─ chat mock-model                          (one span per attempt)
                           └─ rag.check_citations
```

## Run

```bash
docker compose up -d                                   # Postgres (pgvector) + Redis
uv run rca-collector & uv run rca-worker &             # OTLP collector on :4318
MOCK_LLM_CONFIG="apps/mock-llm/responses;apps/rag-qa/mock" uv run rca-mock-llm &   # ':' on Linux/macOS
uv run rag-qa ingest
uv run rag-qa ask "How long is the warranty on a Lumen robot?"
# {"trace_id": "…", "answer": "… [warranty#0].", "citations": ["warranty#0"], …}
```

Each command is one trace. The `trace_id` is printed as JSON on stdout, and the
exit code is 1 if the command failed (the trace is still flushed).

## Scenarios

`uv run rag-qa run --scenario <id>` runs a named, fixed input from
[`scenarios.json`](scenarios.json); `uv run rag-qa run --list` lists them. This is the
entry point the fault injector and the benchmark use. The JSON output is the
normal command's output plus `scenario`, `expectation_met` and
`expectation_failures`. A healthy run must produce the output in the scenario's
`expect` block: `contains` (case-insensitive substring, or list element),
`equals` (exact JSON) and `length`. The root span gets `rag.scenario`. Exit code 2
for an unknown scenario.

Scenarios: `ingest` (setup, run it first), then `warranty`, `warranty-exclusions`,
`battery`, `returns` and `shipping` (one cited chunk each; `context` must contain it,
so an empty retrieval is never counted as healthy).

`uv run python smoke/run_apps.py` runs every scenario of all 3 apps against real
collector, worker, query and mock-llm processes. It checks that each trace
arrives as one complete span tree.

## Configuration (env)

| Variable | Default | |
|---|---|---|
| `RAG_DATABASE_URL` | `$DATABASE_URL` | pgvector database (schema `rag_qa`) |
| `RAG_LLM_BASE_URL` | `$MOCK_LLM_URL/v1` | any OpenAI-compatible API |
| `RAG_LLM_API_KEY` | `mock-key` | |
| `RAG_CHAT_MODEL` / `RAG_EMBED_MODEL` | `mock-model` / `mock-embed` | |
| `RAG_EMBED_DIM` | `256` | must match the table (`vector(256)`) |
| `RAG_TOP_K` / `RAG_MIN_SCORE` | `3` / `0.2` | chunks below `min_score` are not used as context |
| `RAG_CHUNK_SIZE` | `300` | characters |
| `RAG_LLM_TIMEOUT_S` / `RAG_LLM_MAX_RETRIES` / `RAG_LLM_MAX_BACKOFF_S` | `30` / `2` / `10` | retries honour `retry-after` |
| `RAG_CAPTURE_CONTENT` | `true` | prompts/completions on chat spans (`gen_ai.input/output.messages`) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4318` | |
| `RAG_SERVICE_VERSION`, `DEPLOYMENT_ID`, `DEPLOYMENT_ENVIRONMENT`, `RCA_GIT_SHA` | | resource attributes (`git rev-parse HEAD` if `RCA_GIT_SHA` is unset) |

## Telemetry choices (relevant for RCA)

- **`code.*` on every span.** Every span carries `code.function.name`, `code.file.path` (repo-relative) and `code.line.number` (the function's `def` line). Logs carry `code.*` too.
- **Database spans** (`connect postgresql`, `SELECT rag_qa.chunks`, …) record the SQLSTATE as `error.type` / `db.response.status_code` on failure. Ingest has one `rag.ingest_document` span per document, carrying `rag.doc_id`.
- **One span per LLM attempt.** The app retries itself (the SDK's retries are off), so 429s and timeouts each show up as an errored `chat …` span with `error.type` and `http.response.status_code`.
- **Silent failures stay silent.** When no chunk reaches `min_score`, the app still answers, but logs a WARN and sets `rag.retrieved_count=0`. Citations of chunks the model was never shown are logged and recorded in `rag.invalid_citations`. Neither is a span error.
