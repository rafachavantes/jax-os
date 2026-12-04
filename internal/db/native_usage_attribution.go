package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"sort"
	"time"
)

type launchRecord struct {
	worktree     string
	runtimeModel string
	model        string
	seconds      int64
}

// AttributeOpenCodeModels rewrites alias-labelled OpenCode rows from the latest
// launch at or before their timestamp.
func AttributeOpenCodeModels(ctx context.Context, writer *DbWriter) (int64, error) {
	var changed int64
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		launches := map[string][]launchRecord{}
		rows, err := tx.QueryContext(ctx, "SELECT payload FROM workflow_events WHERE type = 'builder-launched'")
		if err != nil {
			return err
		}
		for rows.Next() {
			var payload sql.NullString
			if err := rows.Scan(&payload); err != nil {
				_ = rows.Close()
				return err
			}
			if !payload.Valid {
				continue
			}
			var raw map[string]any
			if json.Unmarshal([]byte(payload.String), &raw) != nil {
				continue
			}
			worktree, _ := raw["worktree"].(string)
			runtimeModel, _ := raw["runtime_model"].(string)
			model, _ := raw["model"].(string)
			launchedAt, _ := raw["launched_at"].(string)
			if worktree == "" || runtimeModel == "" || model == "" || launchedAt == "" {
				continue
			}
			parsed, err := time.Parse(time.RFC3339Nano, launchedAt)
			if err != nil {
				continue
			}
			key := worktree + "\x00" + runtimeModel
			launches[key] = append(launches[key], launchRecord{
				worktree: worktree, runtimeModel: runtimeModel, model: model, seconds: parsed.Unix(),
			})
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		_ = rows.Close()
		for key := range launches {
			list := launches[key]
			sort.SliceStable(list, func(i, j int) bool { return list[i].seconds < list[j].seconds })
			launches[key] = list
		}
		type itemRow struct {
			itemID   string
			ts       int64
			cwd      string
			rawModel string
			model    sql.NullString
		}
		candidates := []itemRow{}
		rows, err = tx.QueryContext(ctx,
			`SELECT item_id, ts, cwd, raw_model, model FROM native_usage_items
			  WHERE harness = 'opencode' AND cwd IS NOT NULL AND raw_model LIKE '%/jaxflow-builder-%'`)
		if err != nil {
			return err
		}
		for rows.Next() {
			var row itemRow
			if err := rows.Scan(&row.itemID, &row.ts, &row.cwd, &row.rawModel, &row.model); err != nil {
				_ = rows.Close()
				return err
			}
			candidates = append(candidates, row)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		_ = rows.Close()
		for _, row := range candidates {
			list, ok := launches[row.cwd+"\x00"+row.rawModel]
			if !ok {
				continue
			}
			next := row.rawModel
			for _, launch := range list {
				if launch.seconds <= row.ts {
					next = launch.model
				} else {
					break
				}
			}
			if row.model.Valid && next == row.model.String {
				continue
			}
			if _, err := tx.ExecContext(ctx,
				"UPDATE native_usage_items SET model = ? WHERE harness = 'opencode' AND item_id = ?", next, row.itemID); err != nil {
				return err
			}
			changed++
		}
		return nil
	})
	return changed, err
}

// LookupWorkflowEventProjectBySession names the project with the most events
// for a harness session.
func LookupWorkflowEventProjectBySession(ctx context.Context, reader *DbReader, sessionID string) (*string, error) {
	var project *string
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var value string
		var count int64
		err := conn.QueryRowContext(ctx,
			`SELECT project, COUNT(*) AS n FROM workflow_events
			  WHERE harness_session = ? AND project <> ''
			  GROUP BY project ORDER BY n DESC, project ASC LIMIT 1`, sessionID).Scan(&value, &count)
		if err == sql.ErrNoRows {
			return nil
		}
		if err != nil {
			return err
		}
		project = &value
		return nil
	})
	return project, err
}

// UnresolvedGroup identifies a group of usage items lacking project attribution.
type UnresolvedGroup struct {
	Harness   string
	SessionID string
	ParentID  *string
	Cwd       *string
}

// ListUnresolvedUsageProjectGroups lists items whose project is still NULL.
func ListUnresolvedUsageProjectGroups(ctx context.Context, reader *DbReader) ([]UnresolvedGroup, error) {
	out := []UnresolvedGroup{}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			`SELECT harness, session_id, parent_id, cwd FROM native_usage_items
			  WHERE project IS NULL
			  GROUP BY harness, session_id, parent_id, cwd`)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var group UnresolvedGroup
			var parentID, cwd sql.NullString
			if err := rows.Scan(&group.Harness, &group.SessionID, &parentID, &cwd); err != nil {
				return err
			}
			group.ParentID = stringPtr(parentID)
			group.Cwd = stringPtr(cwd)
			out = append(out, group)
		}
		return rows.Err()
	})
	return out, err
}

// UpdateUsageProjectGroup sets the project for one unresolved group.
func UpdateUsageProjectGroup(ctx context.Context, writer *DbWriter, group UnresolvedGroup, project string) (int64, error) {
	var changed int64
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		result, err := tx.ExecContext(ctx,
			`UPDATE native_usage_items SET project = ?
			  WHERE harness = ? AND session_id = ? AND project IS NULL
			    AND cwd IS ? AND parent_id IS ?`,
			project, group.Harness, group.SessionID, nullableString(group.Cwd), nullableString(group.ParentID))
		if err != nil {
			return err
		}
		changed, err = result.RowsAffected()
		return err
	})
	return changed, err
}
