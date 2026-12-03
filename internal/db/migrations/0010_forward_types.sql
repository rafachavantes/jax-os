-- Migration 10: per-type forward options (spec §5 Decision 1). One new
  -- column on the existing workflow_afk singleton — this literal MUST equal lib/workflow.ts's
  -- DEFAULT_FORWARD_TYPES exactly; index.test.ts's migration-10 test asserts it.
  ALTER TABLE workflow_afk ADD COLUMN forward_types TEXT NOT NULL DEFAULT '["question","attention-needed","mission-finished"]';