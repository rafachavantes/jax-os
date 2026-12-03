-- Migration 13: singleton cockpit preferences. layout_revision gates optimistic
  -- saves (a stale expected revision conflicts without writing); layout is a bounded ordered
  -- JSON list of {project,width} or NULL for "no override" (automatic urgency/time/dir ranking).
  -- pr_scope persists the Mine/All selection without bumping the layout revision. No seed row:
  -- an absent row IS the documented default (revision 1, no layout, mine).
  CREATE TABLE cockpit_prefs (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    layout_revision INTEGER NOT NULL DEFAULT 1,
    layout          TEXT NULL,
    pr_scope        TEXT NOT NULL DEFAULT 'mine' CHECK (pr_scope IN ('mine', 'all'))
  );