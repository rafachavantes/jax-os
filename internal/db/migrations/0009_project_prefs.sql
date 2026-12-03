-- Phase 3 (migration 9): manual hide/pin per project (spec §10, Decision 15). hidden_at is a
  -- TIMESTAMP, not a boolean — NULL = not hidden; a value is WHEN it was hidden, the only thing the
  -- un-hide-on-activity rule compares against, so toggling pinned can never disturb it (F6). The
  -- auto-hide threshold is a column on the EXISTING workflow_afk singleton, not a second settings
  -- table (F9). The (project, ts) index backs the per-minute heartbeat query (spec §6, Decision 5)
  -- so a 10s poll stays a range scan.
  CREATE TABLE project_prefs (
    project   TEXT PRIMARY KEY,
    pinned    INTEGER NOT NULL DEFAULT 0,
    hidden_at TEXT NULL
  );
  ALTER TABLE workflow_afk ADD COLUMN archive_after_days INTEGER NOT NULL DEFAULT 14;
  CREATE INDEX workflow_events_project_ts ON workflow_events (project, ts);