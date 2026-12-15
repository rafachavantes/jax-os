package db

import (
	"context"
	"database/sql"
)

const usageHasOpenCodeV2 = `(EXISTS (
  SELECT 1 FROM native_usage_items v2
   WHERE v2.harness = 'opencode' AND v2.projection = 'v2' AND v2.session_id = i.session_id
) OR EXISTS (
  SELECT 1 FROM native_usage_session_facts sf
   WHERE sf.harness = 'opencode' AND sf.session_id = i.session_id AND sf.projection = 'v2'
))`

const usageCanonicalPredicate = `(i.harness <> 'opencode' OR i.projection = 'v2' OR NOT ` + usageHasOpenCodeV2 + `)`

const usageV1GapPredicate = `(i.harness = 'opencode' AND i.projection = 'v1'
  AND substr(i.item_id, -3) = '|v1'
  AND ` + usageHasOpenCodeV2 + `
  AND NOT EXISTS (
    SELECT 1 FROM native_usage_items mirror
     WHERE mirror.harness = 'opencode' AND mirror.projection = 'v2'
       AND mirror.session_id = i.session_id
       AND mirror.item_id = substr(i.item_id, 1, length(i.item_id) - 3) || '|v2'
  ))`

func recomputeUsageRangeTx(ctx context.Context, tx *Tx, fromDay, toDay string) error {
	if fromDay > toDay {
		return nil
	}
	if _, err := tx.ExecContext(ctx,
		"DELETE FROM native_usage_days WHERE day >= ? AND day <= ?", fromDay, toDay); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx,
		"DELETE FROM native_usage_session_days WHERE day >= ? AND day <= ?", fromDay, toDay); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_days
		   (day, project, agent, model, cost_currency, cost_present, items,
		    all_input, all_output, cache_read, cache_write, reasoning, cost_sum, identity_conflict)
		 SELECT i.day, COALESCE(i.project, ''), i.agent, COALESCE(i.model, ''), COALESCE(i.cost_currency, ''),
		        CASE WHEN i.cost_amount IS NULL THEN 0 ELSE 1 END,
		        COUNT(*), SUM(i.all_input), SUM(i.all_output),
		        SUM(i.cache_read), SUM(i.cache_write), SUM(i.reasoning),
		        SUM(i.cost_amount),
		        MAX(i.identity_conflict)
		   FROM native_usage_items i
		  WHERE i.day >= ? AND i.day <= ? AND `+usageCanonicalPredicate+`
		  GROUP BY 1, 2, 3, 4, 5, 6`, fromDay, toDay); err != nil {
		return err
	}
	_, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_session_days
		   (day, harness, session_id, child_id, is_child, canonical, project, agent, model, v1_gap_items)
		 SELECT day, harness, session_id, child_id, MAX(is_child), MAX(canonical), project, agent, model, SUM(gap)
		   FROM (
		     SELECT i.day AS day, i.harness AS harness, i.session_id AS session_id, i.child_id AS child_id,
		            i.is_child AS is_child, COALESCE(i.project, '') AS project, i.agent AS agent,
		            COALESCE(i.model, '') AS model,
		            CASE WHEN `+usageCanonicalPredicate+` THEN 1 ELSE 0 END AS canonical,
		            CASE WHEN `+usageV1GapPredicate+` THEN 1 ELSE 0 END AS gap
		       FROM native_usage_items i
		      WHERE i.day >= ? AND i.day <= ?
		   )
		  WHERE canonical = 1 OR gap = 1
		  GROUP BY day, harness, session_id, child_id, project, agent, model`, fromDay, toDay)
	return err
}

// RecomputeUsageRange deletes and rebuilds both roll-up tables for an inclusive
// day range.
func RecomputeUsageRange(ctx context.Context, writer *DbWriter, fromDay, toDay string) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		return recomputeUsageRangeTx(ctx, tx, fromDay, toDay)
	})
}

// PruneNativeUsage freezes history and deletes raw rows older than 90 days.
func PruneNativeUsage(ctx context.Context, writer *DbWriter, now int64) (int64, error) {
	cutoffDay := dayOf(now - 90*86400)
	var itemsDeleted int64
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var frozen sql.NullString
		err := tx.QueryRowContext(ctx,
			"SELECT frozen_through_day FROM native_usage_rollup_state WHERE id = 1").Scan(&frozen)
		if err != nil && err != sql.ErrNoRows {
			return err
		}
		if !frozen.Valid || frozen.String < cutoffDay {
			fromDay := "0000-00-00"
			if frozen.Valid {
				fromDay = frozen.String
			}
			if err := recomputeUsageRangeTx(ctx, tx, fromDay, dayOf(now-91*86400)); err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx,
				`INSERT INTO native_usage_rollup_state (id, frozen_through_day) VALUES (1, ?)
				 ON CONFLICT (id) DO UPDATE SET frozen_through_day = excluded.frozen_through_day`,
				cutoffDay); err != nil {
				return err
			}
		}
		result, err := tx.ExecContext(ctx, "DELETE FROM native_usage_items WHERE day < ?", cutoffDay)
		if err != nil {
			return err
		}
		itemsDeleted, err = result.RowsAffected()
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			`DELETE FROM native_usage_contexts
			  WHERE created_at < ? AND NOT EXISTS (
			    SELECT 1 FROM native_usage_items i
			     WHERE i.file_identity = native_usage_contexts.file_identity
			       AND i.turn_id = native_usage_contexts.turn_id
			       AND i.root_turn_id = native_usage_contexts.root_turn_id
			  )`, now-90*86400); err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx,
			`DELETE FROM native_usage_session_facts
			  WHERE NOT EXISTS (
			    SELECT 1 FROM native_usage_items i
			     WHERE i.harness = native_usage_session_facts.harness
			       AND i.session_id = native_usage_session_facts.session_id
			  )`)
		return err
	})
	return itemsDeleted, err
}

// RefreshUsageRollups recomputes the full retention window on the first pass
// of a UTC day (repeating while any source is indexing) and otherwise only the
// pending dirty suffix, clamped to the frozen marker. A future-only marker is
// preserved until its day arrives and never forces a summary write.
func RefreshUsageRollups(ctx context.Context, writer *DbWriter, now int64) error {
	today := dayOf(now)
	cutoff := dayOf(now - 90*86400)
	return writer.WriteTx(ctx, func(tx *Tx) error {
		var fullRefreshDay, frozen, dirty sql.NullString
		if err := tx.QueryRowContext(ctx,
			"SELECT full_refresh_day, frozen_through_day, dirty_from_day FROM native_usage_rollup_state WHERE id = 1").
			Scan(&fullRefreshDay, &frozen, &dirty); err != nil {
			return err
		}
		full := !fullRefreshDay.Valid || fullRefreshDay.String != today
		dirtyDue := dirty.Valid && dirty.String <= today
		if !full && !dirtyDue {
			return nil
		}
		start := cutoff
		if !full {
			start = dirty.String
		}
		if frozen.Valid && start < frozen.String {
			start = frozen.String
		}
		if err := recomputeUsageRangeTx(ctx, tx, start, today); err != nil {
			return err
		}
		setFull := false
		if full {
			var indexingCount int64
			if err := tx.QueryRowContext(ctx,
				"SELECT COUNT(*) FROM native_usage_sources WHERE state = 'indexing'").Scan(&indexingCount); err != nil {
				return err
			}
			setFull = indexingCount == 0
		}
		if setFull || dirtyDue {
			if _, err := tx.ExecContext(ctx,
				`UPDATE native_usage_rollup_state
				    SET full_refresh_day = CASE WHEN ? THEN ? ELSE full_refresh_day END,
				        dirty_from_day = CASE WHEN ? THEN NULL ELSE dirty_from_day END
				  WHERE id = 1`, boolInt(setFull), today, boolInt(dirtyDue)); err != nil {
				return err
			}
		}
		return nil
	})
}
