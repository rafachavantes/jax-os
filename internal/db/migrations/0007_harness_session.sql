-- Phase 4 (migration 7): the harness's own session id, carried by both Claude Code and Codex
  -- on every hook event. Rules 4 and 5 of the stop-state ladder pair a turn-stopped with the
  -- jaxflow run dispatched from the same session, so this is a lookup key, not payload data —
  -- a json_extract predicate here would scan the table on every turn.
  ALTER TABLE workflow_events ADD COLUMN harness_session TEXT;
  CREATE INDEX workflow_events_harness_session ON workflow_events (harness_session, id);