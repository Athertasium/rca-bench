# mock-llm

A deterministic, OpenAI-compatible mock LLM and HTTP stub server. The target apps
run fully offline against it, and the fault injector uses it to inject LLM-side
failures.

```bash
MOCK_LLM_CONFIG=apps/mock-llm/responses uv run rca-mock-llm   # http://127.0.0.1:8090
```

Point any OpenAI client at `http://127.0.0.1:8090/v1` with any non-empty API key.
That covers the `openai` Python/JS SDKs and LangChain `ChatOpenAI(base_url=...)`.

## Endpoints

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | Tool calls supported. `stream=true` and `n>1` → 400 |
| `POST /v1/embeddings` | Strings or token arrays; `float`/`base64`; `dimensions` |
| `GET /v1/models[/{id}]` | Unknown model → 404 `model_not_found` (also on chat/embeddings) |
| `GET/POST /stub/{name}` | Canned JSON for tool HTTP APIs (no auth) |
| `GET /_admin/calls?since_seq=&fault=` | Call log (bounded, 1000; `dropped` = evicted). `status: null` = in flight |
| `GET /_admin/faults/stats` | Per fault: `matched` / `fired` / `applied` (never evicted) |
| `GET`/`PUT /_admin/faults` | Read/replace faults at runtime (JSON list; `[]` clears) |
| `POST /_admin/reset` | New run: clears counters, stats and the log |

A missing or non-Bearer `Authorization` header gets a 401 unless
`MOCK_LLM_REQUIRE_AUTH=false`.

## Config (YAML)

See [`responses/example.yaml`](responses/example.yaml). Each app adds its own file.

- **`chat` rules:** the first match wins.
  - Matchers: `model`, `contains` (last user message), `system_contains`, `tool` (the request offers it), `last_role`, `tool_results` (tool messages since the last user message), `tool_results_contain` (substring of any of those tool messages, e.g. a tool error).
  - Text matches are case-insensitive substrings.
  - If nothing matches, the reply is visibly a mock: `[mock-llm] no recorded reply for: …` (`rule: "default"` in the log).
- **Embeddings:** feature-hashed bag of words, L2-normalised. Texts that share words are similar, so retrieval works offline.
- **`faults`:** the first one that *triggers* wins, but every matching fault counts the call.
  - Scope: `endpoint` (`chat` | `embeddings` | `stub` | `any`) and `match`.
  - When: `on_calls: [2, 3]` (1-based) and/or `times: N`.
  - What:
    - `status` (+ `message`, `code`, `retry_after_s`, `should_retry`)
    - `delay_ms` (timeouts)
    - `malformed`: `truncate`, `empty`, `not_json`, `bad_tool_args`, `drop_tool_calls` (chat only), or `invalid_body`.
  - A malformed fault that changes nothing (e.g. `bad_tool_args` on a plain-text reply) is logged with `fault_applied: false`.

## Determinism

- Fixed `created` timestamp.
- Ids are derived from (model, prompt, how often that prompt has been seen since the last reset). Unrelated concurrent calls don't change them.
- Fault `on_calls` / `times` count matching calls in arrival order. Run benchmark scenarios serially and `POST /_admin/reset` between runs.
- The openai SDKs retry 408/409/429/5xx (2 retries by default), so one logical request can be several calls. Use `should_retry: false` to make the SDK give up at once.
