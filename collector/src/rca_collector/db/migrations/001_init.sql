-- 001_init: core trace storage for OTLP spans, span events and logs.
--
-- IDs are stored as lowercase hex (trace 32 chars, span 16 chars) so the RCA agent
-- can cite them verbatim. Timestamps keep OTel's nanosecond precision (BIGINT
-- unix-nano); the query API converts to datetimes on read (no float rounding here).

CREATE DOMAIN trace_id_hex AS TEXT
    CHECK (VALUE ~ '^[0-9a-f]{32}$' AND VALUE <> repeat('0', 32));

CREATE DOMAIN span_id_hex AS TEXT
    CHECK (VALUE ~ '^[0-9a-f]{16}$' AND VALUE <> repeat('0', 16));

-- One row per trace; maintained (upserted) by the ingest worker.
CREATE TABLE traces (
    trace_id          trace_id_hex PRIMARY KEY,
    service_name      TEXT,
    root_span_id      span_id_hex,
    root_span_name    TEXT,
    start_ns          BIGINT,
    end_ns            BIGINT,
    span_count        INTEGER     NOT NULL DEFAULT 0 CHECK (span_count >= 0),
    error_count       INTEGER     NOT NULL DEFAULT 0 CHECK (error_count >= 0),
    first_ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (end_ns IS NULL OR start_ns IS NULL OR end_ns >= start_ns)
);

CREATE INDEX traces_start_idx  ON traces (start_ns DESC);
CREATE INDEX traces_errors_idx ON traces (start_ns DESC) WHERE error_count > 0;

CREATE TABLE spans (
    trace_id                 trace_id_hex NOT NULL REFERENCES traces (trace_id) ON DELETE CASCADE,
    span_id                  span_id_hex  NOT NULL,
    parent_span_id           span_id_hex,
    name                     TEXT         NOT NULL,
    kind                     TEXT         NOT NULL DEFAULT 'unspecified'
        CHECK (kind IN ('unspecified', 'internal', 'server', 'client', 'producer', 'consumer')),
    status_code              TEXT         NOT NULL DEFAULT 'unset'
        CHECK (status_code IN ('unset', 'ok', 'error')),
    status_message           TEXT,
    start_ns                 BIGINT       NOT NULL,
    end_ns                   BIGINT       NOT NULL,
    duration_ns              BIGINT GENERATED ALWAYS AS (end_ns - start_ns) STORED,
    service_name             TEXT         NOT NULL DEFAULT 'unknown_service',
    scope_name               TEXT,
    scope_version            TEXT,
    trace_state              TEXT,
    attributes               JSONB        NOT NULL DEFAULT '{}'::jsonb,
    resource_attributes      JSONB        NOT NULL DEFAULT '{}'::jsonb,
    links                    JSONB        NOT NULL DEFAULT '[]'::jsonb,
    dropped_attributes_count INTEGER      NOT NULL DEFAULT 0,
    dropped_events_count     INTEGER      NOT NULL DEFAULT 0,
    dropped_links_count      INTEGER      NOT NULL DEFAULT 0,
    ingested_at              TIMESTAMPTZ  NOT NULL DEFAULT now(),
    PRIMARY KEY (trace_id, span_id),          -- idempotent re-ingest
    CHECK (end_ns >= start_ns)
);

CREATE INDEX spans_errors_idx        ON spans (start_ns DESC) WHERE status_code = 'error';
CREATE INDEX spans_service_start_idx ON spans (service_name, start_ns DESC);
CREATE INDEX spans_name_idx          ON spans (name);
CREATE INDEX spans_attributes_gin    ON spans USING GIN (attributes jsonb_path_ops);

CREATE TABLE span_events (
    trace_id                 trace_id_hex NOT NULL,
    span_id                  span_id_hex  NOT NULL,
    event_index              INTEGER      NOT NULL CHECK (event_index >= 0),
    name                     TEXT         NOT NULL,
    time_ns                  BIGINT       NOT NULL,
    attributes               JSONB        NOT NULL DEFAULT '{}'::jsonb,
    dropped_attributes_count INTEGER      NOT NULL DEFAULT 0,
    PRIMARY KEY (trace_id, span_id, event_index),
    FOREIGN KEY (trace_id, span_id) REFERENCES spans (trace_id, span_id) ON DELETE CASCADE
);

-- Events are always read per trace/span, which the primary key serves.

-- Logs may arrive before/without their spans, so trace/span links are not FKs.
-- dedup_key = sha256 hex of the identifying fields (computed by the ingest worker).
CREATE TABLE logs (
    id                       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dedup_key                TEXT         NOT NULL UNIQUE CHECK (dedup_key ~ '^[0-9a-f]{64}$'),
    time_ns                  BIGINT,
    observed_time_ns         BIGINT,
    severity_number          SMALLINT     CHECK (severity_number BETWEEN 0 AND 24),
    severity_text            TEXT,
    body                     JSONB,
    trace_id                 trace_id_hex,
    span_id                  span_id_hex,
    service_name             TEXT         NOT NULL DEFAULT 'unknown_service',
    scope_name               TEXT,
    attributes               JSONB        NOT NULL DEFAULT '{}'::jsonb,
    resource_attributes      JSONB        NOT NULL DEFAULT '{}'::jsonb,
    dropped_attributes_count INTEGER      NOT NULL DEFAULT 0,
    flags                    INTEGER      NOT NULL DEFAULT 0,
    ingested_at              TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX logs_trace_span_idx   ON logs (trace_id, span_id) WHERE trace_id IS NOT NULL;
CREATE INDEX logs_service_time_idx ON logs (service_name, time_ns DESC);
CREATE INDEX logs_errors_idx       ON logs (time_ns DESC) WHERE severity_number >= 17;  -- ERROR+
