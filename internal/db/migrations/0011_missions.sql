-- Migration 11: jaxflow mission tracking (spec §6). ONE table, no join --
  -- 'milestones' is a whole JSON array (Decision 1/2): at up to 12 items a join table buys
  -- nothing and forces mark <title> to run a second query. The partial unique index is the
  -- DB-level backstop for "exactly one active mission" (Decision 3) -- the route's own
  -- pre-check (Task 5) is the primary refusal path; this index only catches a race.
  CREATE TABLE missions (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    goal        TEXT NOT NULL,
    status_line TEXT NOT NULL,
    state       TEXT NOT NULL CHECK (state IN ('active', 'done', 'cancelled')),
    started_at  TEXT NOT NULL,
    ended_at    TEXT NULL,
    milestones  TEXT NOT NULL
  );
  CREATE UNIQUE INDEX missions_one_active ON missions (state) WHERE state = 'active';