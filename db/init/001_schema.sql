-- Database schema for the water plant project (Milestone 2, section 3.4).
-- Runs once, when the TimescaleDB volume is first created.
-- To re-run it: docker compose down -v && docker compose up -d

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ---------------------------------------------------------------------------
-- Raw events (validated by the ingestion layer)
-- ---------------------------------------------------------------------------

CREATE TABLE telemetry_raw (
    ts              TIMESTAMPTZ      NOT NULL,
    seq             BIGINT           NOT NULL,
    stage           TEXT             NOT NULL CHECK (stage IN ('intake', 'dosing', 'storage')),
    plc_id          TEXT             NOT NULL,
    tank_level_m    DOUBLE PRECISION,
    inflow_lps      DOUBLE PRECISION,
    outflow_lps     DOUBLE PRECISION,
    pump_on         BOOLEAN          NOT NULL,
    chlorine_mg_l   DOUBLE PRECISION,
    ph              DOUBLE PRECISION,
    pressure_bar    DOUBLE PRECISION,
    schema_version  SMALLINT         NOT NULL,
    run_id          TEXT             NOT NULL,
    received_at     TIMESTAMPTZ      NOT NULL DEFAULT now(),
    is_late         BOOLEAN          NOT NULL DEFAULT false,
    PRIMARY KEY (run_id, stage, seq, ts)
);
SELECT create_hypertable('telemetry_raw', by_range('ts'));

CREATE TABLE modbus_raw (
    ts              TIMESTAMPTZ      NOT NULL,
    txn_id          TEXT             NOT NULL,
    src_ip          INET             NOT NULL,
    dst_plc         TEXT             NOT NULL,
    function_code   SMALLINT         NOT NULL,
    register        INTEGER          NOT NULL,
    value           INTEGER,
    status          TEXT             NOT NULL CHECK (status IN ('ok', 'exception')),
    schema_version  SMALLINT         NOT NULL,
    run_id          TEXT             NOT NULL,
    received_at     TIMESTAMPTZ      NOT NULL DEFAULT now(),
    is_late         BOOLEAN          NOT NULL DEFAULT false,
    PRIMARY KEY (run_id, txn_id, ts)
);
SELECT create_hypertable('modbus_raw', by_range('ts'));
CREATE INDEX ON modbus_raw (dst_plc, ts DESC);

CREATE TABLE quarantine (
    id              BIGSERIAL        PRIMARY KEY,
    stream          TEXT             NOT NULL,
    payload         JSONB            NOT NULL,
    reason          TEXT             NOT NULL,
    run_id          TEXT,
    received_at     TIMESTAMPTZ      NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Features, detection and decisions
-- ---------------------------------------------------------------------------

CREATE TABLE window_features (
    window_start    TIMESTAMPTZ      NOT NULL,
    window_end      TIMESTAMPTZ      NOT NULL,
    plc_id          TEXT             NOT NULL,
    run_id          TEXT             NOT NULL,
    feature_version SMALLINT         NOT NULL,
    features        JSONB            NOT NULL,
    computed_online BOOLEAN          NOT NULL,
    PRIMARY KEY (run_id, plc_id, window_start, computed_online)
);
SELECT create_hypertable('window_features', by_range('window_start'));

CREATE TABLE incidents (
    incident_id     BIGSERIAL        PRIMARY KEY,
    run_id          TEXT             NOT NULL,
    plc_id          TEXT             NOT NULL,
    opened_at       TIMESTAMPTZ      NOT NULL,
    closed_at       TIMESTAMPTZ,
    status          TEXT             NOT NULL DEFAULT 'open'
);

CREATE TABLE alerts (
    alert_id        BIGSERIAL        PRIMARY KEY,
    run_id          TEXT             NOT NULL,
    plc_id          TEXT             NOT NULL,
    window_start    TIMESTAMPTZ      NOT NULL,
    m1_score        DOUBLE PRECISION,
    m2_residual     DOUBLE PRECISION,
    incident_id     BIGINT           REFERENCES incidents (incident_id),
    created_at      TIMESTAMPTZ      NOT NULL DEFAULT now()
);

CREATE TABLE decisions (
    decision_id     BIGSERIAL        PRIMARY KEY,
    incident_id     BIGINT           NOT NULL REFERENCES incidents (incident_id),
    policy          TEXT             NOT NULL,
    tool_trace      JSONB            NOT NULL,
    proposed_action TEXT             NOT NULL,
    confidence      DOUBLE PRECISION,
    latency_ms      INTEGER,
    model_versions  JSONB            NOT NULL,
    explanation     TEXT,
    created_at      TIMESTAMPTZ      NOT NULL DEFAULT now()
);

CREATE TABLE actions (
    action_id       BIGSERIAL        PRIMARY KEY,
    decision_id     BIGINT           REFERENCES decisions (decision_id),
    action          TEXT             NOT NULL CHECK (action IN
                        ('no_action', 'raise_alert', 'block_source', 'set_plc_safe_mode')),
    target          TEXT,
    executed_at     TIMESTAMPTZ      NOT NULL DEFAULT now(),
    approved_by     TEXT
);

CREATE TABLE operator_feedback (
    feedback_id     BIGSERIAL        PRIMARY KEY,
    decision_id     BIGINT           NOT NULL REFERENCES decisions (decision_id),
    verdict         TEXT             NOT NULL CHECK (verdict IN ('approved', 'rejected', 'true_positive', 'false_positive')),
    comment         TEXT,
    created_at      TIMESTAMPTZ      NOT NULL DEFAULT now()
);

CREATE TABLE drift_events (
    drift_id        BIGSERIAL        PRIMARY KEY,
    run_id          TEXT             NOT NULL,
    plc_id          TEXT             NOT NULL,
    feature         TEXT             NOT NULL,
    psi             DOUBLE PRECISION NOT NULL,
    flagged_at      TIMESTAMPTZ      NOT NULL,
    cleared_at      TIMESTAMPTZ
);

-- ---------------------------------------------------------------------------
-- Ground truth: kept in its own schema so online services cannot read it
-- ---------------------------------------------------------------------------

CREATE SCHEMA ground_truth;

CREATE TABLE ground_truth.attack_registry (
    attack_id       TEXT             PRIMARY KEY,
    run_id          TEXT             NOT NULL,
    attack_type     TEXT             NOT NULL CHECK (attack_type IN
                        ('reconnaissance', 'malicious_setpoint', 'sensor_spoofing', 'command_flood')),
    start_ts        TIMESTAMPTZ      NOT NULL,
    end_ts          TIMESTAMPTZ      NOT NULL CHECK (end_ts > start_ts),
    target_plc      TEXT             NOT NULL,
    src_ip          INET,
    parameters      JSONB            NOT NULL DEFAULT '{}'
);
