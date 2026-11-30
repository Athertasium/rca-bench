-- 002_span_facts: typed columns extracted from span attributes/events/resource by
-- rca_collector.normalize at ingest time (OTel semconv 0.66b2 + legacy aliases +
-- OpenInference / OpenLLMetry names). Rows ingested before this migration keep
-- NULLs here; the raw attributes/resource_attributes JSONB remain the source of truth.
-- Text facts (and service_name) are length-capped by the worker so they are safe to index.

ALTER TABLE spans
    ADD COLUMN gen_ai_operation       TEXT,
    ADD COLUMN gen_ai_provider        TEXT,
    ADD COLUMN gen_ai_request_model   TEXT,
    ADD COLUMN gen_ai_response_model  TEXT,
    ADD COLUMN gen_ai_input_tokens    INTEGER CHECK (gen_ai_input_tokens >= 0),
    ADD COLUMN gen_ai_output_tokens   INTEGER CHECK (gen_ai_output_tokens >= 0),
    ADD COLUMN gen_ai_finish_reasons  TEXT[],
    ADD COLUMN gen_ai_tool_name       TEXT,
    ADD COLUMN gen_ai_tool_call_id    TEXT,
    ADD COLUMN http_status_code       INTEGER CHECK (http_status_code BETWEEN 100 AND 599),
    ADD COLUMN error_type             TEXT,
    ADD COLUMN exception_type         TEXT,
    ADD COLUMN exception_message      TEXT,
    ADD COLUMN code_filepath          TEXT,
    ADD COLUMN code_lineno            INTEGER CHECK (code_lineno >= 0),
    ADD COLUMN code_function          TEXT,
    ADD COLUMN db_system              TEXT,
    ADD COLUMN service_version        TEXT,
    ADD COLUMN deployment_id          TEXT,
    ADD COLUMN deployment_environment TEXT,
    ADD COLUMN vcs_revision           TEXT;

-- RCA questions are time-bounded ("in the last hour / this run"), so every index
-- ends in start_ns DESC: "which spans raised X", "which calls got 4xx/5xx",
-- "which model/tool failed", "what changed between versions / deploys".
CREATE INDEX spans_exception_type_idx ON spans (exception_type, start_ns DESC)
    WHERE exception_type IS NOT NULL;
CREATE INDEX spans_error_type_idx     ON spans (error_type, start_ns DESC)
    WHERE error_type IS NOT NULL;
CREATE INDEX spans_http_error_idx     ON spans (http_status_code, start_ns DESC)
    WHERE http_status_code >= 400;
CREATE INDEX spans_model_idx          ON spans (gen_ai_request_model, start_ns DESC)
    WHERE gen_ai_request_model IS NOT NULL;
CREATE INDEX spans_tool_idx           ON spans (gen_ai_tool_name, start_ns DESC)
    WHERE gen_ai_tool_name IS NOT NULL;
CREATE INDEX spans_service_version_idx ON spans (service_name, service_version, start_ns DESC)
    WHERE service_version IS NOT NULL;
CREATE INDEX spans_deployment_idx     ON spans (deployment_id, start_ns DESC)
    WHERE deployment_id IS NOT NULL;
