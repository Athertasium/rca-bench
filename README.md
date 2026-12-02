# RCA-Bench

A root-cause-analysis agent over OpenTelemetry traces, plus a small, reproducible benchmark of seeded AI-agent failures.

- **Collector**: an OTLP/HTTP receiver for spans and logs, including the GenAI semantic conventions (`gen_ai.*`). It works with any language or framework.
- **RCA agent** *(planned)*: walks a failed trace, pulls source, git blame and recent commits, and tests hypotheses against the trace. It then drafts a GitHub issue in which every claim cites span IDs.
- **Benchmark** *(planned)*: 30–40 seeded faults across 3 in-repo target apps. It reports top-1 and top-3 root-cause accuracy, plus cost and time per investigation, against baselines.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Scaffolding: uv workspace, docker-compose (Postgres + pgvector, Redis, optional Jaeger), `llm/` provider module with cost tracking | ✅ done |
| 1 | OTLP collector: receiver → Redis stream → worker → Postgres, attribute normalization, query API, real-SDK smoke test | ✅ done |
| 2 | Target apps: mock LLM, `rag-qa` (Python), `tool-agent` (Python + LangGraph), `notes-pipeline` (TypeScript); healthy `run --scenario` entry points | ✅ done |
| 3 | Fault injector + ground truth (30–40 seeded faults, decoys, silent failures) | ✅ 38 faults (13 silent, 9 with decoys), fixture repo, injector + ground truth |
| 4 | RCA agent (hand-written tool loop, span-cited reports, issue drafter) | 🚧 tools, loop, tracing, issue drafter done |
| 5 | Benchmark harness, scorer, baselines | ⏳ |
| 6 | Packaging, results, demo | ⏳ |

### What works today

- **Ingestion end to end.** The real OTel Python SDK and JS SDK export protobuf and JSON to the collector. Traces land in Postgres as span trees with events and correlated logs, and they can be queried over HTTP (`smoke/run_smoke.py`).
- **Normalization.** Current OTel semconv names, legacy aliases, OpenInference and OpenLLMetry attributes all map onto 21 typed facts per span: model, tokens, tool name, exception, HTTP status, `code.*` source location, service version, deployment id and VCS revision.
- **Three instrumented target apps** that run fully offline against a deterministic, OpenAI-compatible mock LLM:

  | App | Stack | Healthy scenarios | Spans per trace |
  |---|---|---|---|
  | `rag-qa` | Python, pgvector | `ingest` + 5 questions with citations | 21 (ingest) / 9 |
  | `tool-agent` | Python, LangGraph, 5 tools (DB, HTTP, calculator, docs) | `seed` + 4 tool-calling questions | 3–19 |
  | `notes-pipeline` | TypeScript (Node ≥ 22.18), OTel JS SDK | 3 meeting transcripts | 16 |

- **All 14 healthy scenarios pass end to end** (`smoke/run_apps.py`). Each one runs through the real CLI against real collector, worker, query and mock-llm processes. Each run meets its expected output and arrives as one complete span tree: one root, no orphans, no error spans, and `code.function.name` on every span.
- **Tests:** 633 pytest tests (including integration tests and the Node test suite via a wrapper). ruff, mypy (strict) and `tsc` are clean.

Benchmark results (top-1 / top-3 accuracy, $ and time per investigation) will be added here after Phase 5.

## Architecture

```
Target apps (OTel SDK) ──OTLP/HTTP──► collector (FastAPI) ─► Redis stream ─► worker ─► Postgres (traces, spans, events, logs)
                                                                                      │
fault-injector ─(scenario + ground_truth.json)──► runs app ──► trace_id ─────────────┤
                                                                                      ▼
                     RCA agent (hand-written tool loop, own llm/ module) ◄── tools: get_trace, get_span, search_spans,
                                                                                      get_logs, fetch_source, git_blame,
                                                                                      recent_commits, deploy_meta
                          │
                          ├─► RCA report (JSON, every claim → span_ids) ─► draft GitHub issue (local md by default)
                          └─► scorer (vs ground truth) ─► bench results (md + JSON)
```

The collector, query API, mock LLM and target apps exist today. The fault injector, RCA agent and scorer come in Phases 3–5.

## Repository layout

```
collector/          OTLP receiver, ingest worker, migrations, normalization, query API  (rca_collector)
llm/                provider adapters (Anthropic), retries/timeouts, cost from a price table (rca_llm)
apps/mock-llm/      deterministic OpenAI-compatible mock LLM + fault injection hooks (rca_mock_llm)
apps/rag-qa/        target app: RAG question answering over a small corpus (rca_rag_qa)
apps/tool-agent/    target app: LangGraph tool-calling agent (rca_tool_agent)
apps/notes-pipeline/ target app: TypeScript transcript → summary → action items pipeline
faults/             fault catalog (ground truth), fault patches, fixture repo builder, injector (rca_faults)
agent/              RCA agent: tools, investigation loop, issue drafter (rca_agent)
smoke/              end-to-end smoke tests (real SDKs; all app scenarios)
tests/              repo-level tests and wrappers around the smoke / Node suites
```

Each package has its own README with configuration and telemetry details.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/), Docker, and Node ≥ 22.18 (for `notes-pipeline` and the JS smoke test).

```bash
uv sync                                   # Python 3.12 workspace
npm ci --prefix apps/notes-pipeline
npm ci --prefix smoke/js
cp .env.example .env                      # reference config; no API key needed with the mock LLM
docker compose up -d                      # Postgres (pgvector) :5432 + Redis :6379   (--profile jaeger for Jaeger UI)
export DATABASE_URL=postgresql://rca:rca@localhost:5432/rca   # uv does not load .env: export what you need
uv run rca-migrate                        # apply the collector schema
```

Start the pipeline, one process per terminal:

```bash
uv run rca-collector                      # OTLP/HTTP on 127.0.0.1:4318  (POST /v1/traces, /v1/logs)
uv run rca-worker                         # Redis stream → Postgres
uv run rca-query                          # query API on 127.0.0.1:8001
MOCK_LLM_CONFIG=apps/rag-qa/mock uv run rca-mock-llm   # mock LLM on :8090, loaded with ONE app's replies
```

Run a healthy scenario. Each run is one trace, and its `trace_id` is printed as JSON:

```bash
export MOCK_LLM_URL=http://127.0.0.1:8090
uv run rag-qa run --list
uv run rag-qa run --scenario ingest       # setup scenario, run it first
uv run rag-qa run --scenario warranty
# {"trace_id": "…", "answer": "… [warranty#0].", …, "scenario": "warranty", "expectation_met": true, …}

curl http://127.0.0.1:8001/api/v1/traces/<trace_id>        # the span tree
```

For `tool-agent`, restart the mock with `MOCK_LLM_CONFIG=apps/tool-agent/mock`, then run `uv run tool-agent run --scenario seed` followed by any ask scenario. For `notes-pipeline`, use `MOCK_LLM_CONFIG=apps/notes-pipeline/mock` and run `node apps/notes-pipeline/src/cli.ts run --scenario launch-review`. Load one app's mock replies at a time: the catch-all rules of different apps shadow each other.

### Query API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/traces?failed=true` | list traces (newest first, keyset pagination) |
| `GET /api/v1/traces/{trace_id}` | trace as a depth-first span tree |
| `GET /api/v1/traces/{trace_id}/spans/{span_id}` | full span: attributes, resource, events, links |
| `GET /api/v1/traces/{trace_id}/logs` | logs, optionally `?span_id=` / `?min_severity=` |
| `GET /api/v1/spans` | span search: status, exception/error type, HTTP status, model, tool, service version, deployment, attributes, time range |

### Faults and the fixture repo

`faults/catalog.yaml` lists the seeded faults and their ground truth (`uv run rca-faults validate`, `uv run rca-faults list`). During a benchmark the apps do not run from this repo. They run from a **generated fixture repo** that holds only the three target apps, without their tests or mock LLM scripts. That way the RCA agent's git tools (blame, log, diff) see a realistic history but never the ground truth.

```bash
uv run rca-faults fixture build                          # private origin in $RCA_FIXTURE_DIR (default faults/.work, gitignored)
uv run rca-faults fixture checkout                       # fresh clone of main: healthy runs, env/mock faults
uv run rca-faults fixture checkout rag-min-score-raised  # fresh clone of fault/rag-min-score-raised
```

- **`main`** follows the history in `faults/fixture.yaml`: a snapshot of the apps split into commits by fictional authors. SHAs are deterministic: fixed authors, committer and dates, and git config is isolated.
- **`fault/<id>`** is `main` plus `faults/commits/<id>.patch`, applied with `git am`. There is one such branch for every fault with `mechanism.commit: true`. The patch's first commit is the fault; any later commits are unrelated noise. The build checks that the fault commit is dated after `main` and touches the culprit file.
- **Checkouts are standalone.** `checkout` prints a path like `checkouts/<hash>/lumen-services`. Each checkout is a fresh single-branch clone, renamed to `main`, with no remote, no reflog, no other branches and no fault id in its path. The agent sees one linear history.
- **Leak guard.** The build fails if any snapshot line matches a `forbidden` pattern in `faults/fixture.yaml`, such as "fault" or "benchmark", so the apps must not talk about the benchmark that breaks them.
- **Running from a checkout.** Spans then carry fixture paths and the checkout's `vcs.ref.head.revision`. Python apps need `PYTHONPATH=<checkout>/apps/<app>/src`, which shadows the editable install. `notes-pipeline` runs as `node <checkout>/apps/notes-pipeline/src/cli.ts`, and `node_modules` is linked in automatically. For benchmark runs, set `RCA_FIXTURE_DIR` outside this repo, because absolute paths appear in stack traces.
- **Adding a commit fault:**
  1. Build the fixture and `git clone faults/.work/fixture`.
  2. Edit and commit with a realistic message, author and `GIT_AUTHOR_DATE` (after main's last commit).
  3. Run `git format-patch -1 --stdout --no-signature --zero-commit > faults/commits/<id>.patch`.
  4. Rebuild the fixture.

### Injecting faults

`rca-faults inject` runs faults against a running collector, worker and query API, and writes `ground_truth.json`:

```bash
uv run rca-faults inject --repeats 2 \
  --database-url "$DATABASE_URL" --collector http://127.0.0.1:4318 --query http://127.0.0.1:8001 \
  --redis-url redis://127.0.0.1:6379 --stream rca:otlp      # → bench/results/raw/inject-<utc>/
uv run python smoke/run_inject.py --all --repeats 2         # the same, on a throwaway stack
```

For each app, the injector starts one mock LLM process and runs every step from a fixture checkout:

1. It runs the setup scenarios and one healthy baseline per scenario. If any of these fail, the injection stops.
2. It runs every fault. Each run uses the fault's checkout, `run_env` plus the fault's env with `${VAR}` expanded, and the fault's mock faults.
3. It fetches each trace once the worker has drained the stream and checks it against the catalog: the outcome, silence, culprit spans present and decoys present.

Each entry in `ground_truth.json` records:
- the fault run's trace id and the baseline trace id, for comparison;
- the repo ref, head and fault commit;
- the culprits, with `commit: fault` resolved to the commit's SHA;
- the accepted categories and the decoys;
- what was observed, and whether the run was valid.

A run that can't finish is recorded as invalid, and the file is rewritten after every run. The app environment is sanitized: inherited app settings, `PG*`, LLM API keys and proxies are dropped. The database URL is never written to the file.

## Development

```bash
uv run pytest                     # unit tests (skips integration + live-LLM tests)
uv run pytest -m ""               # everything, incl. Postgres/Redis integration tests, smoke tests and the Node suite
uv run ruff check . && uv run ruff format --check .
uv run mypy <paths>               # strict
npm run lint --prefix apps/notes-pipeline   # prettier + tsc

uv run python smoke/run_smoke.py  # real OTel Python + JS SDKs → collector → query API
uv run python smoke/run_apps.py   # every healthy scenario of the 3 apps, end to end (~2.5 min)
```

The integration tests and the smoke runs use throwaway databases and Redis streams, so they don't touch your dev data.
