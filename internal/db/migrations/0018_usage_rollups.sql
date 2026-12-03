-- migration 18: stored daily usage totals
  CREATE TABLE native_usage_days (
    day           TEXT NOT NULL,
    project       TEXT NOT NULL,
    agent         TEXT NOT NULL,
    model         TEXT NOT NULL,
    cost_currency TEXT NOT NULL,
    cost_present  INTEGER NOT NULL CHECK (cost_present IN (0, 1)),
    items         INTEGER NOT NULL,
    all_input     INTEGER NOT NULL,
    all_output    INTEGER NOT NULL,
    cache_read    INTEGER,
    cache_write   INTEGER,
    reasoning     INTEGER,
    cost_sum      REAL,
    identity_conflict INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, project, agent, model, cost_currency, cost_present)
  ) WITHOUT ROWID;

  CREATE TABLE native_usage_session_days (
    day           TEXT NOT NULL,
    harness       TEXT NOT NULL,
    session_id    TEXT NOT NULL,
    child_id      TEXT NOT NULL,
    is_child      INTEGER NOT NULL,
    canonical     INTEGER NOT NULL CHECK (canonical IN (0, 1)),
    project       TEXT NOT NULL,
    agent         TEXT NOT NULL,
    model         TEXT NOT NULL,
    v1_gap_items  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, harness, session_id, child_id, project, agent, model)
  ) WITHOUT ROWID;

  -- The per-source tables can lack rows and cockpit_prefs is an unrelated singleton;
  -- one row with two nullable columns is the smallest always-writable marker.
  CREATE TABLE native_usage_rollup_state (
    id                 INTEGER PRIMARY KEY CHECK (id = 1),
    full_refresh_day   TEXT,
    frozen_through_day TEXT
  );