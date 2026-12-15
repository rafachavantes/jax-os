CREATE TABLE workflow_run_state (
  project            TEXT NOT NULL,
  run_id             TEXT NOT NULL,
  first_start_id     INTEGER,
  latest_start_id    INTEGER,
  latest_finish_id   INTEGER,
  first_start_ts     TEXT,
  latest_finish_ts   TEXT,
  role               TEXT,
  caller             TEXT,
  harness_session    TEXT,
  kind               TEXT,
  branch             TEXT,
  status             TEXT,
  outcome            TEXT NOT NULL,
  PRIMARY KEY (project, run_id)
);

CREATE INDEX workflow_run_state_run_id ON workflow_run_state (run_id);

CREATE TABLE workflow_session_state (
  transport                  TEXT NOT NULL CHECK (transport IN ('pane', 'codex')),
  project                    TEXT NOT NULL,
  session_key                TEXT NOT NULL,
  pane                       TEXT,
  tmux_incarnation           TEXT,
  last_event_id              INTEGER,
  last_event_ts              TEXT,
  newest_session             TEXT,
  newest_session_event_id    INTEGER,
  last_session               TEXT,
  last_session_event_id      INTEGER,
  last_turn_start_id         INTEGER,
  last_turn_stop_id          INTEGER,
  last_attention_id          INTEGER,
  stop_status                TEXT,
  stop_rule                  TEXT,
  pending_question_id        INTEGER,
  answer_source_id           INTEGER,
  claim_status               TEXT,
  successful_answer_event_id INTEGER,
  registration_session       TEXT,
  registered_at              TEXT,
  PRIMARY KEY (transport, project, session_key)
);

CREATE INDEX workflow_sessions_pane_key ON workflow_sessions (pane_key);

CREATE INDEX workflow_events_question_answered
  ON workflow_events (json_extract(payload, '$.question_event_id'), id)
  WHERE type = 'question-answered' AND json_valid(payload);

CREATE INDEX workflow_events_run_finished_by_run_id
  ON workflow_events (run_id)
  WHERE type = 'run-finished';

CREATE INDEX workflow_events_started_by_harness ON workflow_events (harness_session) WHERE type = 'run-started';
