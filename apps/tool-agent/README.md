# tool-agent

A target app for the benchmark: a LangGraph tool-calling agent for the order desk of
the fictional Lumen Robotics. It has five tools: Postgres lookups, an HTTP API, a
calculator and a policy search. It runs fully offline against [`mock-llm`](../mock-llm)
(a scripted model) and every step is traced with OpenTelemetry.

```
tool-agent ask ─► invoke_agent tool-agent
                  ├─ tool_agent.agent_step ─ chat mock-model                  (one span per attempt)
                  ├─ tool_agent.run_tools ── execute_tool lookup_order ─┬─ connect postgresql
                  │                                                      └─ SELECT tool_agent.orders
                  ├─ tool_agent.agent_step ─ chat mock-model
                  ├─ tool_agent.run_tools ── execute_tool get_exchange_rate ── GET   (http.*)
                  └─ ...
```

| Tool | Backed by | Fails with |
|---|---|---|
| `lookup_order(order_id)` | `tool_agent.orders` (Postgres) | `NotFoundError`, SQLSTATE, connection errors |
| `lookup_customer(customer_id)` | `tool_agent.customers` | same |
| `get_exchange_rate(currency)` | `GET $TOOL_AGENT_FX_URL` (mock-llm stub `fx-rates`) | `HttpError`, bad JSON, unknown currency |
| `calculator(expression)` | safe AST evaluator | `CalculatorError` |
| `search_docs(query)` | keyword search over `kb/*.md` sections | (empty result is *not* an error) |

## Run

```bash
docker compose up -d                                   # Postgres + Redis
uv run rca-collector & uv run rca-worker &             # OTLP collector on :4318
MOCK_LLM_CONFIG="apps/mock-llm/responses;apps/tool-agent/mock" uv run rca-mock-llm &   # ':' on Linux/macOS
uv run tool-agent seed                                 # schema tool_agent + 3 customers / 3 orders
uv run tool-agent ask "What is the total of order A-1001 in USD?"
# {"trace_id": "…", "answer": "… USD 1,402.92 …", "steps": 4,
#  "tool_calls": ["lookup_order", "get_exchange_rate", "calculator"], "tool_errors": 0, …}
```

Scripted questions (`mock/tool-agent.yaml`):

- **What is the total of order A-1001 in USD?** Three tool steps in sequence.
- **Has order A-1002 been delivered, and can I still return it?** Two tools in one turn.
- **Who placed order A-1003?** An order lookup, then a customer lookup.
- **What is 17.5% of 240?** Calculator only; needs no database.
- **Anything else:** an out-of-scope reply with no tools.

Each command is one trace. The `trace_id` is printed as JSON on stdout, and the
exit code is 1 if the command failed (the trace is still flushed).

## Scenarios

`uv run tool-agent run --scenario <id>` runs a named, fixed input from
[`scenarios.json`](scenarios.json); `uv run tool-agent run --list` lists them. This is the
entry point the fault injector and the benchmark use. The JSON output is the
normal command's output plus `scenario`, `expectation_met` and
`expectation_failures`. A healthy run must produce the output in the scenario's
`expect` block: `contains` (case-insensitive substring, or list element),
`equals` (exact JSON) and `length`. The root span gets `tool_agent.scenario`. Exit code 2
for an unknown scenario.

Scenarios: `seed` (setup, run it first), then `order-total-usd`,
`return-eligibility`, `order-customer` and `percent` (the exact tool sequence and
`tool_errors: 0` are part of the expectation).

`uv run python smoke/run_apps.py` runs every scenario of all 3 apps against real
collector, worker, query and mock-llm processes. It checks that each trace
arrives as one complete span tree.

## Configuration (env)

| Variable | Default | |
|---|---|---|
| `TOOL_AGENT_DATABASE_URL` | `$DATABASE_URL` | only needed by the DB tools (connects lazily) |
| `TOOL_AGENT_LLM_BASE_URL` | `$MOCK_LLM_URL/v1` | any OpenAI-compatible API (`MOCK_LLM_URL` defaults to `http://127.0.0.1:8090`) |
| `TOOL_AGENT_FX_URL` | `$MOCK_LLM_URL/stub/fx-rates` | exchange-rate API |
| `TOOL_AGENT_LLM_API_KEY` / `TOOL_AGENT_CHAT_MODEL` | `mock-key` / `mock-model` | |
| `TOOL_AGENT_MAX_STEPS` | `6` | model turns per question; exceeded → `StepLimitError` |
| `TOOL_AGENT_LLM_TIMEOUT_S` / `_LLM_MAX_RETRIES` / `_LLM_MAX_BACKOFF_S` | `30` / `2` / `10` | retries honour `retry-after` |
| `TOOL_AGENT_HTTP_TIMEOUT_S` | `5` | tool HTTP calls |
| `TOOL_AGENT_KB_DIR` / `TOOL_AGENT_KB_TOP_K` | `kb/` / `2` | |
| `TOOL_AGENT_TEMPERATURE` / `TOOL_AGENT_MAX_TOKENS` | `0` / `512` | |
| `TOOL_AGENT_CAPTURE_CONTENT` | `true` | prompts/completions and tool arguments/results on spans |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4318` | |
| `TOOL_AGENT_SERVICE_VERSION`, `DEPLOYMENT_ID`, `DEPLOYMENT_ENVIRONMENT`, `RCA_GIT_SHA` | | resource attributes |

Use `127.0.0.1` rather than `localhost` in URLs on Windows: `localhost` tries `::1`
first and adds about 2 s to every new connection, which shows up as a slow span.

## Telemetry choices (relevant for RCA)

- **`code.*` on every span.** Every span carries `code.function.name`, `code.file.path` (repo-relative) and `code.line.number`. A tool span points at the tool's own method.
- **One `execute_tool <name>` span per tool call.** It carries `gen_ai.tool.name`, `gen_ai.tool.call.id` and, when content capture is on, `gen_ai.tool.call.arguments` / `gen_ai.tool.call.result`.
- **Tool failures are handled, not fatal.** As with LangGraph's `ToolNode(handle_tool_errors=True)`, the error goes back to the model as `Tool error: <Type>: <message>`. The tool span is ERROR with `error.type` and an exception event with `exception.escaped=False`, plus a WARN log. The model then apologises and the run exits 0, so `invoke_agent` stays UNSET with `tool_agent.tool_errors > 0`.
- **Unparseable tool arguments** (`invalid_tool_calls`) get an `execute_tool` span with `error.type=invalid_tool_arguments`.
- **Schema mismatches** surface as `ValidationError`.
- **One `chat` span per LLM attempt.** The app retries itself (LangChain's retries are off). `error.type` is the HTTP status or the openai SDK class name (`APITimeoutError`, not LangChain's `OpenAITimeoutError` wrapper).
- **Silent failures.** An empty `search_docs` result is a successful tool call with `tool_agent.kb.hits=0` and a WARN log.
- **Token usage lives on the `chat` spans only** (`gen_ai.usage.*`), so summing over a trace is correct. The `invoke_agent` span carries the run totals as `tool_agent.usage.*`, plus `tool_agent.steps`, `tool_calls` and `tool_errors`. These are set even when the run fails, for example on `StepLimitError`.
- **URLs are redacted.** `url.full` and HTTP error texts drop userinfo, query and fragment.
- **Known limits:**
  - An unknown (hallucinated) tool name gets `code.*` of the dispatcher (`Toolbox.execute`).
  - Tool results are ordered valid calls first, then unparseable ones.
  - The `retry-after` delay is capped by `TOOL_AGENT_LLM_MAX_BACKOFF_S`. The raw value is kept in `tool_agent.llm.retry_after_s`.
  - The HTTP timeout is per socket operation.
  - The calculator refuses numbers beyond 2^53 rather than round them.
