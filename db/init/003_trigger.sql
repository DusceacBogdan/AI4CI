-- What the online trigger stores, on top of 001_schema.sql. It runs by itself on a new volume.
-- On an older database, run it by hand (README, "Live alerts"). It can be repeated, and existing rows stay.

ALTER TABLE incidents
    ADD COLUMN IF NOT EXISTS inputs         TEXT[]  NOT NULL DEFAULT '{}',  -- all that fired so far
    ADD COLUMN IF NOT EXISTS last_alert_at  TIMESTAMPTZ,                    -- start of the window
    ADD COLUMN IF NOT EXISTS quiet_windows  INTEGER NOT NULL DEFAULT 0;     -- since the last alert
CREATE UNIQUE INDEX IF NOT EXISTS incidents_one_open ON incidents (run_id, plc_id) WHERE status = 'open';

ALTER TABLE alerts
    ADD COLUMN IF NOT EXISTS inputs         TEXT[]  NOT NULL DEFAULT '{}',  -- those that fired in this window
    ADD COLUMN IF NOT EXISTS model_versions JSONB;                          -- null if the models were silent
CREATE UNIQUE INDEX IF NOT EXISTS alerts_once ON alerts (run_id, plc_id, window_start);

-- One row per checked window. The last one of a run is where the trigger goes on after a restart.
CREATE TABLE IF NOT EXISTS trigger_windows (
    run_id          TEXT             NOT NULL,
    window_start    TIMESTAMPTZ      NOT NULL,
    unknown         TEXT[]           NOT NULL,  -- inputs without an answer, e.g. 'PLC-2 m2'. Not the same as quiet
    problem         TEXT,                       -- why the models were silent, null if they answered
    model_versions  JSONB,
    latency_ms      REAL             NOT NULL,  -- until the commit
    checked_at      TIMESTAMPTZ      NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, window_start)
);
GRANT SELECT, INSERT, UPDATE ON trigger_windows TO app_role;
GRANT SELECT ON trigger_windows TO etl_role;
