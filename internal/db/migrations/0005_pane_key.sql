-- Spec B §4.1 (migration 5): a generated pane_key column replaces the bare "pane = ?" SQL
  -- predicate as the enforcement point for per-pane identity — see the recurrence ledger
  -- (.local/docs/plans/2026-08-27-spec-b-recurrence-ledger.md, R1: seven prior occurrences of
  -- this exact defect class). A pane id is reused after a tmux server restart; deriving pane_key
  -- from BOTH columns makes the correct predicate the SHORTEST one to write, which removes the
  -- incentive to write an unscoped query instead of policing it after the fact. NULL
  -- tmux_incarnation yields NULL pane_key (SQLite's || operator propagates NULL), so a row that
  -- never had an incarnation can never be matched by accident.
  ALTER TABLE workflow_events   ADD COLUMN pane_key TEXT
    GENERATED ALWAYS AS (pane || ':' || tmux_incarnation) VIRTUAL;
  ALTER TABLE workflow_sessions ADD COLUMN pane_key TEXT
    GENERATED ALWAYS AS (pane || ':' || tmux_incarnation) VIRTUAL;
  CREATE INDEX workflow_events_pane_key ON workflow_events (pane_key, id);