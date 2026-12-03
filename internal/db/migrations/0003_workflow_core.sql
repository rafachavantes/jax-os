CREATE TABLE workflow_events (
    id           INTEGER PRIMARY KEY,
    ts           TEXT NOT NULL,
    run_id       TEXT,
    project      TEXT NOT NULL,
    role         TEXT,
    type         TEXT NOT NULL,
    source       TEXT NOT NULL,
    emitter      TEXT NOT NULL,
    payload      TEXT,
    delivery     TEXT NOT NULL,
    forwarded_at TEXT
  );
  CREATE INDEX workflow_events_ts ON workflow_events (ts);
  CREATE TABLE workflow_sessions (
    project       TEXT PRIMARY KEY,
    tmux_target   TEXT NOT NULL,
    registered_at TEXT NOT NULL
  );
  CREATE TABLE workflow_answer_claims (
    tool_use_id       TEXT PRIMARY KEY,
    question_event_id INTEGER NOT NULL,
    claimed_at        TEXT NOT NULL,
    status            TEXT NOT NULL,
    mutation_id       INTEGER NOT NULL
  );