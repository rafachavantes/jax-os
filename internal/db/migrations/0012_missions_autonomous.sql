-- Migration 12: missions.autonomous -- the owner's opt-in to the autonomous mission
  -- mode (spec §6 #1). One bit; existing rows read 0 (normal mission).
  ALTER TABLE missions ADD COLUMN autonomous INTEGER NOT NULL DEFAULT 0;