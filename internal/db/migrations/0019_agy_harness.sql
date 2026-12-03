-- migration 19: admit the agy harness. SQLite cannot alter a CHECK constraint, so the
  -- table is rebuilt with all 32 columns, every existing row and all six indexes preserved.
  CREATE TABLE native_usage_items_new (
    id              INTEGER PRIMARY KEY,
    harness         TEXT NOT NULL CHECK (harness IN ('claude', 'codex', 'opencode', 'agy')),
    item_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    child_id        TEXT NOT NULL DEFAULT '',
    parent_id       TEXT,
    is_child        INTEGER NOT NULL DEFAULT 0,
    provenance      TEXT NOT NULL,
    agent           TEXT NOT NULL,
    model           TEXT,
    model_conflict  INTEGER NOT NULL DEFAULT 0,
    identity_conflict INTEGER NOT NULL DEFAULT 0,
    ts              INTEGER NOT NULL,
    updated_ts      INTEGER NOT NULL,
    day             TEXT NOT NULL,
    all_input       INTEGER NOT NULL CHECK (all_input >= 0),
    all_output      INTEGER NOT NULL CHECK (all_output >= 0),
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    cache_read      INTEGER,
    cache_write     INTEGER,
    reasoning       INTEGER,
    cost_amount     REAL,
    cost_provenance TEXT,
    cost_currency   TEXT,
    projection      TEXT,
    file_identity   TEXT,
    turn_id         TEXT,
    root_turn_id    TEXT,
    cwd             TEXT,
    raw_model       TEXT,
    project         TEXT,
    UNIQUE (harness, item_id)
  );
  INSERT INTO native_usage_items_new (
    id, harness, item_id, session_id, child_id, parent_id, is_child, provenance, agent,
    model, model_conflict, identity_conflict, ts, updated_ts, day, all_input, all_output,
    input_tokens, output_tokens, cache_read, cache_write, reasoning, cost_amount,
    cost_provenance, cost_currency, projection, file_identity, turn_id, root_turn_id,
    cwd, raw_model, project
  ) SELECT
    id, harness, item_id, session_id, child_id, parent_id, is_child, provenance, agent,
    model, model_conflict, identity_conflict, ts, updated_ts, day, all_input, all_output,
    input_tokens, output_tokens, cache_read, cache_write, reasoning, cost_amount,
    cost_provenance, cost_currency, projection, file_identity, turn_id, root_turn_id,
    cwd, raw_model, project
  FROM native_usage_items;
  DROP TABLE native_usage_items;
  ALTER TABLE native_usage_items_new RENAME TO native_usage_items;
  CREATE INDEX native_usage_items_day ON native_usage_items (day, harness);
  CREATE INDEX native_usage_items_session ON native_usage_items (harness, session_id);
  CREATE INDEX native_usage_items_model ON native_usage_items (model);
  CREATE INDEX native_usage_items_agent ON native_usage_items (agent);
  CREATE INDEX native_usage_items_context_ref ON native_usage_items (file_identity, turn_id, root_turn_id);
  CREATE INDEX native_usage_items_project ON native_usage_items (day, project);