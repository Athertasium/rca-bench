# RCA-Bench

A root-cause-analysis agent over OpenTelemetry traces, plus a small, reproducible benchmark of seeded failures in AI applications.

- **Collector.** An OTLP/HTTP receiver for spans and logs, including the GenAI semantic conventions (`gen_ai.*`). It works with any language or framework.
- **RCA agent.** Given a failed trace, it walks the span tree and logs, reads the source at the failing span, and runs git blame and recent commits on the deployed revision. It then tests hypotheses against the trace and writes a report in which **every claim cites span IDs**, plus a draft GitHub issue.
- **Benchmark.** 38 seeded faults across 3 in-repo target apps (Python RAG, Python + LangGraph tool agent, TypeScript pipeline), each with known ground truth. It scores top-1 / top-3 root-cause accuracy, cost and time per investigation against two baselines.

## Results

33 held-out faults × 1 repeat ([full results and disclosures](bench/results/2026-12-04.md), [JSON](bench/results/2026-12-04.json)):

| Method | Top-1 | Top-3 | Silent faults top-1 | Cost / investigation* | Time (mean) |
|---|---|---|---|---|---|
| **RCA agent** | **31/33 (93.9 %)** | 31/33 (93.9 %) | 10/11 | $0.075 | 298 s |
| Heuristic: deepest errored span | 12/33 (36.4 %) | 13/33 (39.4 %) | 0/11 | no LLM | 0.1 s |
| Single LLM call over the raw trace | 8/33 (24.2 %) | 9/33 (27.3 %) | 2/11 | $0.009 | 43 s |

\* Token totals priced at `nvidia/nemotron-3-ultra-550b-a55b` list prices. The run used free routes, so $0 was billed, and wall time mostly reflects their load.

Read these with the [disclosures](bench/results/2026-12-04.md#disclosures) in mind:
- One repeat, so no variance; with n = 33, one fault is about 3 points.
- The agent prompt was tuned on the other 5 faults of the catalog, which are left out.
- The agent was answered by a mix of free routes and models.
- The single-call baseline gets no chance to repair a rejected report, and 16 of its 33 answers failed validation (15 of them only for a malformed `config_key`).

## Demo

One benchmark case, `rag-search-order-flipped`. A commit flips the sort order of the vector search, so the RAG app answers from irrelevant chunks. **No span errors**, and the heuristic baseline finds nothing.

**The trace** (replayed into Jaeger). Every span is green. The highlighted `rag.retrieve` span carries a warning log, not an error.

![Jaeger trace of the failing request](docs/demo/jaeger-trace.png)

**The agent's report** next to the ground truth, which the agent never saw. It read the retrieval code with `fetch_source`, saw with `deploy_meta` that the revision changed since the last healthy run, and read that commit's diff with `show_commit`. Every evidence claim cites span IDs from the trace.

![RCA report beside the ground truth](docs/demo/rca-report.png)

<details>
<summary><b>The drafted GitHub issue</b>: citations re-checked against the live trace; posting needs a flag and typed approval</summary>

![Drafted GitHub issue](docs/demo/draft-issue.png)

</details>

Regenerate with `uv run python smoke/demo.py`. It needs the benchmark run's database and Docker, and makes no LLM call.

## Reproduce

Prerequisites: [uv](https://docs.astral.sh/uv/), Docker, Node ≥ 22.18, and an LLM key. Put the LLM settings in a gitignored env file, for example `.env.local`. The settings below are the published run's:

```bash
LLM_PROVIDER=openrouter                     # or anthropic (ANTHROPIC_API_KEY)
OPENROUTER_API_KEY=…
LLM_FALLBACKS=nvidia-nemotron,nvidia-kimi   # optional; NVIDIA_NEMOTRON_API_KEY, NVIDIA_KIMI_API_KEY
LLM_TIMEOUT_S=120
LLM_TOTAL_TIMEOUT_S=900
LLM_MAX_ATTEMPTS=6
```

Then run one command:

```bash
uv run --env-file .env.local python smoke/repro.py --batch 5 --price-as nvidia/nemotron-3-ultra-550b-a55b
```

The script does each step below and skips work that is already done:
1. It starts Postgres and Redis (`docker compose up --wait`), checks Node, and runs `npm ci` for the TypeScript app when needed.
2. It injects every held-out fault into its app, with healthy baseline runs first.
3. It runs the agent on each failed trace, then both baselines on the same traces.
4. It scores the results and publishes `bench/results/<date>.md` + `.json`.

It exits 3 after each batch of 5 investigations. Run the same command again to continue: the configuration is frozen on the first run, so a resume refuses changed agent, LLM or collector code. Useful options:
- `--faults ID,ID` runs a subset.
- `--repeats N` gives variance.
- `--skip-single-call` skips the LLM baseline.
- `--out DIR` chooses the run directory (default `bench/results/raw/repro`). Use a new one for different faults or repeats.
- `--name NAME` sets the results file name. It defaults to the first run's UTC date and stays fixed on resume. Results of a different run are never overwritten.

A full run is about 500 agent model calls plus 33 single calls. On free routes it took roughly 3 hours of batches.

**Without an LLM key**, `uv run python smoke/run_bench.py` exercises the whole pipeline in about 5 minutes on 3 faults, with a scripted model instead of a real one. It covers injection, investigation, pausing and resuming, isolation, baselines and scoring.

## Architecture

```mermaid
flowchart LR
  subgraph apps["Target apps (OTel SDKs)"]
    rag["rag-qa<br/>Python, pgvector"]
    tool["tool-agent<br/>Python, LangGraph"]
    notes["notes-pipeline<br/>TypeScript"]
  end
  mock["mock LLM<br/>(deterministic, fault hooks)"]
  apps <--> mock
  apps -- "OTLP/HTTP" --> collector["collector<br/>FastAPI"] --> redis[("Redis stream")] --> worker --> pg[("Postgres<br/>traces · spans · events · logs")]
  pg --> query["query API"]

  injector["fault injector<br/>catalog.yaml + fixture repo"] -- "fault branch / env / mock faults" --> apps
  injector -- "ground_truth.json" --> scorer

  query --> agent["RCA agent<br/>hand-written tool loop"]
  repo[("fixture git repo<br/>at the trace's revision")] --> agent
  agent -- "report: every claim → span ids" --> scorer["scorer + baselines"] --> results["bench/results/*.md + .json"]
  agent --> issue["draft GitHub issue"]
```

- **Collector.** `POST /v1/traces` and `/v1/logs` accept protobuf or JSON. Payloads are validated, queued on a Redis stream, and written idempotently by a worker with a dead-letter stream. A normalization step maps current OTel semconv names, legacy aliases, OpenInference and OpenLLMetry attributes onto 21 typed span facts, such as model, tokens, tool, exception, HTTP status, `code.*`, service version, deployment and VCS revision.
- **RCA agent** (`agent/`). It is a plain loop with native tool calling and no agent framework. It has nine tools:
  - traces: `get_trace`, `get_span`, `search_spans`, `get_logs`, `deploy_meta`
  - repo: `fetch_source`, `git_blame`, `recent_commits`, `show_commit` (local git, or the GitHub API with a local fallback)

  The repo is pinned to the trace's `vcs.revision`. The final report goes through `submit_report`, whose validator rejects any span ID that is not in the trace and sends the problems back, for up to 3 attempts. Steps, tokens and cost are budgeted. The agent's own run is traced with OTel.
- **Benchmark** (`faults/`, `bench/`). The apps run from a **generated fixture repo** with a realistic commit history. Each commit fault is a real commit on its own branch, so blame and diffs find real evidence, and the repo never contains the ground truth: a leak guard fails the build if the apps mention it. Each investigation sees only the app's healthy traces plus the investigated one.
- **Scoring.** A hypothesis counts when its category is accepted and it names everything an accepted culprit sets (span, file, symbol, config key, commit), and it is not a decoy span. An LLM judge exists only as a separately reported tie-break.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Scaffolding: uv workspace, docker-compose, `llm/` provider module with retries and cost tracking | ✅ |
| 1 | OTLP collector: receiver → Redis stream → worker → Postgres, normalization, query API, real-SDK smoke test | ✅ |
| 2 | Target apps: mock LLM, `rag-qa`, `tool-agent`, `notes-pipeline`; `run --scenario` entry points | ✅ |
| 3 | Fault catalog (38 faults: 13 silent, 9 with decoys), fixture repo, injector + ground truth | ✅ |
| 4 | RCA agent: tools, loop, report validation, self-tracing, issue drafter | ✅ |
| 5 | Benchmark harness, scorer, baselines, published results | ✅ |
| 6 | Packaging: README, demo, resume line | 🚧 |

## Add a fault

1. **Pick the app and scenario.** Use a non-setup scenario from `apps/<app>/scenarios.json`.
2. **Choose the mechanism.** You can combine them:
   - **`env`**: a wrong setting, e.g. a model name or a timeout. `${VAR}` expands to values of the run.
   - **`mock_faults`**: the mock LLM or a stub API misbehaves, with a status, delay or malformed output. See `apps/mock-llm/README.md`.
   - **`commit: true`**: a code change. Build the fixture (`uv run rca-faults fixture build`), then `git clone faults/.work/fixture`. Commit the change with a realistic message, author and `GIT_AUTHOR_DATE` after main's last commit. Save it with `git format-patch -1 --stdout --no-signature --zero-commit > faults/commits/<id>.patch`.
3. **Describe it in `faults/catalog.yaml`.** List the culprit (the full canonical answer), the accepted alternatives, the outcome and any decoys:

   ```yaml
   - id: tool-fx-timeout
     app: tool-agent
     scenario: order-total-usd
     category: timeout
     title: The exchange-rate API takes 3 s, past the 2 s tool HTTP timeout
     root_cause: >-
       The exchange-rate API responds after about 3 s. The GET in get_exchange_rate times
       out after TOOL_AGENT_HTTP_TIMEOUT_S (2 s), the tool fails and the agent apologises.
     mechanism:
       mock_faults:
         - {id: fx-latency, endpoint: stub, match: {stub: fx-rates}, delay_ms: 3000}
     outcome: wrong_output        # or failed; silent: true if no span errors
     culprit: {span: GET}
     accepted:
       categories: [timeout, dependency_outage]
       culprits: [{span: execute_tool get_exchange_rate}]
   ```

   Don't accept a bare failing span when the real cause is config or code, or the heuristic baseline gets it for free.
4. **Validate it:** `uv run rca-faults validate`. This checks the schema, the mock faults, that culprit files exist, that the scenario is real, and that every commit fault has a patch.
5. **Check that it reproduces:** `uv run python smoke/run_inject.py <id> --repeats 2`. Each run must give the declared outcome and silence, and contain its culprit and decoy spans.

## Repository layout

```
collector/            OTLP receiver, ingest worker, migrations, normalization, query API  (rca_collector)
llm/                  provider adapters (Anthropic, OpenRouter + NVIDIA fallbacks), retries, cost  (rca_llm)
apps/mock-llm/        deterministic OpenAI-compatible mock LLM + fault hooks  (rca_mock_llm)
apps/rag-qa/          target app: RAG question answering  (rca_rag_qa)
apps/tool-agent/      target app: LangGraph tool-calling agent  (rca_tool_agent)
apps/notes-pipeline/  target app: TypeScript transcript → summary → action items
faults/               fault catalog, patches, fixture repo builder, injector  (rca_faults)
agent/                RCA agent: tools, loop, report schema, issue drafter  (rca_agent)
bench/                harness, scorer, baselines, publish; results/ holds published runs  (rca_bench)
smoke/                end-to-end runs on throwaway stacks, and repro.py
tests/                repo-level tests and wrappers around the smoke / Node suites
```

Each package has its own README with configuration and telemetry details.

## Running the pieces by hand

```bash
uv sync
npm ci --prefix apps/notes-pipeline && npm ci --prefix smoke/js
docker compose up -d                      # Postgres (pgvector) :5432 + Redis :6379   (--profile jaeger for Jaeger UI)
export DATABASE_URL=postgresql://rca:rca@127.0.0.1:5432/rca
uv run rca-migrate

uv run rca-collector                      # OTLP/HTTP on 127.0.0.1:4318
uv run rca-worker                         # Redis stream → Postgres
uv run rca-query                          # query API on 127.0.0.1:8001
MOCK_LLM_CONFIG=apps/rag-qa/mock uv run rca-mock-llm   # :8090, loaded with ONE app's replies
```

```bash
export MOCK_LLM_URL=http://127.0.0.1:8090
uv run rag-qa run --scenario ingest       # setup scenario first
uv run rag-qa run --scenario warranty     # prints {"trace_id": …, "expectation_met": true, …}
curl http://127.0.0.1:8001/api/v1/traces/<trace_id>

uv run rca-agent investigate <trace_id> --repo <git checkout> --out result.json
uv run rca-agent draft result.json        # → result.issue.md (posting needs a flag + typed approval)
```

Load one app's mock replies at a time: the catch-all rules of different apps shadow each other. `tool-agent` uses `MOCK_LLM_CONFIG=apps/tool-agent/mock` and the setup scenario `seed`. `notes-pipeline` uses `apps/notes-pipeline/mock` and runs as `node apps/notes-pipeline/src/cli.ts run --scenario launch-review`.

| Query API endpoint | Purpose |
|---|---|
| `GET /api/v1/traces?failed=true` | list traces (newest first, keyset pagination) |
| `GET /api/v1/traces/{trace_id}` | trace as a depth-first span tree |
| `GET /api/v1/traces/{trace_id}/spans/{span_id}` | full span: attributes, resource, events, links |
| `GET /api/v1/traces/{trace_id}/logs` | logs, optionally `?span_id=` / `?min_severity=` |
| `GET /api/v1/spans` | span search: status, exception/error type, HTTP status, model, tool, version, deployment, attributes, time range |

The benchmark commands behind `repro.py` can also run one at a time:

```bash
rca-bench run --faults … --repeats 1 --out DIR [--batch N]   # inject + investigate; exit 3 = paused
rca-bench baseline DIR heuristic|single-call
rca-bench score DIR --price-as MODEL                          # → DIR/score.json, comparison.json
rca-bench publish DIR NAME                                    # → bench/results/NAME.md + .json
rca-bench status DIR | clean DIR
```

## Development

```bash
uv run pytest                     # default suite (skips integration + live-LLM tests)
uv run pytest -m ""               # everything, incl. Postgres/Redis integration, smoke runs, Node suite
uv run ruff check . && uv run ruff format --check .
uv run mypy <paths>               # strict
npm run lint --prefix apps/notes-pipeline   # prettier + tsc

uv run python smoke/run_smoke.py  # real OTel Python + JS SDKs → collector → query API
uv run python smoke/run_apps.py   # every healthy scenario of the 3 apps (~2.5 min)
uv run python smoke/run_bench.py  # the benchmark pipeline with a scripted model (~5 min)
uv run python smoke/demo.py       # docs/demo/*.png from a scored run (Jaeger replay, report, issue)
```

The integration tests and smoke runs use throwaway databases and Redis streams, so they don't touch your dev data.
