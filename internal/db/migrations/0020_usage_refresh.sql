-- migration 20: durable pending-day marker for usage rollups and the OpenCode
  -- v2 partial index used by session/mirror existence checks.
  ALTER TABLE native_usage_rollup_state ADD COLUMN dirty_from_day TEXT;
  INSERT OR IGNORE INTO native_usage_rollup_state (id) VALUES (1);
  UPDATE native_usage_rollup_state SET full_refresh_day = NULL WHERE id = 1;

  CREATE INDEX idx_native_usage_items_opencode_v2_session_item
  ON native_usage_items (session_id, item_id)
  WHERE harness = 'opencode' AND projection = 'v2';

  -- Any inserted item affects its own day. An inserted OpenCode v2 mirror also
  -- affects the day of its matching v1 row, closing an older gap even when a
  -- v2 session fact already exists.
  CREATE TRIGGER native_usage_items_rollup_insert
  AFTER INSERT ON native_usage_items
  BEGIN
    UPDATE native_usage_rollup_state
       SET dirty_from_day = NEW.day
     WHERE id = 1
       AND NEW.day IS NOT NULL
       AND (dirty_from_day IS NULL OR dirty_from_day > NEW.day);

    UPDATE native_usage_rollup_state
       SET dirty_from_day = v1.day
      FROM native_usage_items AS v1
     WHERE native_usage_rollup_state.id = 1
       AND NEW.harness = 'opencode'
       AND NEW.projection = 'v2'
       AND substr(NEW.item_id, -3) = '|v2'
       AND v1.harness = NEW.harness
       AND v1.item_id = substr(NEW.item_id, 1, length(NEW.item_id) - 3) || '|v1'
       AND v1.session_id = NEW.session_id
       AND v1.day IS NOT NULL
       AND (native_usage_rollup_state.dirty_from_day IS NULL
            OR native_usage_rollup_state.dirty_from_day > v1.day);
  END;

  -- A new OpenCode v2 session fact suppresses every v1 row of that session, so
  -- the earliest v1 day covers the whole affected suffix.
  CREATE TRIGGER native_usage_session_facts_rollup_insert
  AFTER INSERT ON native_usage_session_facts
  WHEN NEW.projection = 'v2'
  BEGIN
    UPDATE native_usage_rollup_state
       SET dirty_from_day = e.day
      FROM (
        SELECT MIN(day) AS day FROM native_usage_items
         WHERE harness = NEW.harness
           AND session_id = NEW.session_id
           AND projection = 'v1'
      ) AS e
     WHERE native_usage_rollup_state.id = 1
       AND e.day IS NOT NULL
       AND (native_usage_rollup_state.dirty_from_day IS NULL
            OR native_usage_rollup_state.dirty_from_day > e.day);
  END;

  -- Only material changes move the pending day; metadata-only replays keep the
  -- marker untouched. Moving a day affects the earlier of OLD.day and NEW.day.
  -- An OpenCode session/projection change can affect any day, so it uses the
  -- 0000-00-00 sentinel that refresh clamps to the frozen lower bound.
  CREATE TRIGGER native_usage_items_rollup_update
  AFTER UPDATE ON native_usage_items
  WHEN
    OLD.day IS NOT NEW.day
    OR OLD.project IS NOT NEW.project
    OR OLD.agent IS NOT NEW.agent
    OR OLD.model IS NOT NEW.model
    OR OLD.cost_currency IS NOT NEW.cost_currency
    OR OLD.cost_amount IS NOT NEW.cost_amount
    OR OLD.all_input IS NOT NEW.all_input
    OR OLD.all_output IS NOT NEW.all_output
    OR OLD.cache_read IS NOT NEW.cache_read
    OR OLD.cache_write IS NOT NEW.cache_write
    OR OLD.reasoning IS NOT NEW.reasoning
    OR OLD.identity_conflict IS NOT NEW.identity_conflict
    OR OLD.is_child IS NOT NEW.is_child
    OR OLD.child_id IS NOT NEW.child_id
    OR OLD.projection IS NOT NEW.projection
    OR OLD.session_id IS NOT NEW.session_id
  BEGIN
    UPDATE native_usage_rollup_state
       SET dirty_from_day = '0000-00-00'
     WHERE id = 1
       AND OLD.harness = 'opencode'
       AND (OLD.session_id IS NOT NEW.session_id OR OLD.projection IS NOT NEW.projection);

    UPDATE native_usage_rollup_state
       SET dirty_from_day = COALESCE(MIN(OLD.day, NEW.day), OLD.day, NEW.day)
     WHERE id = 1
       AND (OLD.day IS NOT NULL OR NEW.day IS NOT NULL)
       AND (dirty_from_day IS NULL
            OR dirty_from_day > COALESCE(MIN(OLD.day, NEW.day), OLD.day, NEW.day));
  END;
