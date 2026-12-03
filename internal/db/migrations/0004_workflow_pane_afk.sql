-- (a) workflow_events gains pane + tmux_incarnation (spec §3.1a)
  ALTER TABLE workflow_events ADD COLUMN pane TEXT;
  ALTER TABLE workflow_events ADD COLUMN tmux_incarnation TEXT;
  CREATE INDEX workflow_events_pane ON workflow_events (pane, id);

  -- (b) workflow_sessions re-keyed: PK synthetic id, UNIQUE(pane, tmux_incarnation) (spec §3.1b)
  CREATE TABLE workflow_sessions_v2 (
    id                INTEGER PRIMARY KEY,
    session           TEXT NOT NULL,
    pane              TEXT NOT NULL,
    tmux_incarnation  TEXT NOT NULL,
    project           TEXT NOT NULL,
    role              TEXT NOT NULL CHECK (role IN ('lead', 'adhoc')),
    registered_at     TEXT NOT NULL,
    UNIQUE (pane, tmux_incarnation)
  );
  DROP TABLE workflow_sessions;
  ALTER TABLE workflow_sessions_v2 RENAME TO workflow_sessions;
  CREATE INDEX workflow_sessions_session ON workflow_sessions (session);
  CREATE INDEX workflow_sessions_project ON workflow_sessions (project);

  -- (c) workflow_answer_claims generalized: PK synthetic id, UNIQUE(source_event_id),
  -- deduped on copy to the most-recently-claimed row per question_event_id (finding 7)
  CREATE TABLE workflow_answer_claims_v2 (
    id              INTEGER PRIMARY KEY,
    source_event_id INTEGER NOT NULL,
    kind            TEXT NOT NULL,
    tool_use_id     TEXT,
    claimed_at      TEXT NOT NULL,
    status          TEXT NOT NULL,
    mutation_id     INTEGER NOT NULL,
    UNIQUE (source_event_id)
  );
  INSERT INTO workflow_answer_claims_v2 (source_event_id, kind, tool_use_id, claimed_at, status, mutation_id)
    SELECT c.question_event_id, 'structured', c.tool_use_id, c.claimed_at, c.status, c.mutation_id
    FROM workflow_answer_claims c
    WHERE c.rowid = (
      SELECT c2.rowid FROM workflow_answer_claims c2
      WHERE c2.question_event_id = c.question_event_id
      ORDER BY c2.claimed_at DESC, c2.rowid DESC
      LIMIT 1
    );
  DROP TABLE workflow_answer_claims;
  ALTER TABLE workflow_answer_claims_v2 RENAME TO workflow_answer_claims;

  -- (d) a pre-existing unanswered question has no pane; expire it, don't fabricate a claim (finding 23/27/33/42)
  UPDATE workflow_events
    SET delivery = 'local'
    WHERE type = 'question'
      AND NOT EXISTS (SELECT 1 FROM workflow_answer_claims c WHERE c.source_event_id = workflow_events.id)
      AND NOT EXISTS (
        SELECT 1 FROM workflow_events r
        WHERE r.type = 'question-resolved' AND r.project = workflow_events.project
          AND (CASE WHEN json_valid(r.payload) THEN json_extract(r.payload, '$.tool_use_id') END)
              = (CASE WHEN json_valid(workflow_events.payload) THEN json_extract(workflow_events.payload, '$.tool_use_id') END)
      );

  INSERT INTO mutations (ts, kind, ok, error, payload)
    SELECT strftime('%Y-%m-%dT%H:%M:%fZ','now'), 'workflow-question-expired', 1, NULL,
      json_object('question_event_id', e.id,
                   'reason', 'pre-migration question has no pane; cannot be answered post-migration, must be re-asked')
    FROM workflow_events e
    WHERE e.type = 'question'
      AND NOT EXISTS (SELECT 1 FROM workflow_answer_claims c WHERE c.source_event_id = e.id)
      AND NOT EXISTS (
        SELECT 1 FROM workflow_events r
        WHERE r.type = 'question-resolved' AND r.project = e.project
          AND (CASE WHEN json_valid(r.payload) THEN json_extract(r.payload, '$.tool_use_id') END)
              = (CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.tool_use_id') END)
      );

  -- (e) AFK switch singleton — no seed row; "absent" IS the off default
  CREATE TABLE workflow_afk (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    enabled    INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
  );