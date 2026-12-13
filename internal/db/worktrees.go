package db

import (
	"context"
	"database/sql"
)

// WorktreeLedgerRow is one builder run-started row joined with its finished
// event, mirroring src/server/db/workflows.ts:1963-1977.
type WorktreeLedgerRow struct {
	ID              int64
	RunID           string
	StartedPayload  *string
	StartedAt       string
	FinishedPayload *string
	FinishedAt      *string
}

const worktreeLedgerQuery = `SELECT s.id AS id, s.run_id AS runId, s.payload AS startedPayload, s.ts AS startedAt,
       f.payload AS finishedPayload, f.ts AS finishedAt
  FROM workflow_events s
  LEFT JOIN workflow_events f
    ON f.project = s.project
   AND f.run_id = s.run_id
   AND f.run_id IS NOT NULL
   AND f.type = 'run-finished'
   AND f.type IN ('run-started', 'run-finished')
 WHERE s.project = ?
   AND s.run_id IS NOT NULL
   AND s.type = 'run-started'
   AND s.type IN ('run-started', 'run-finished')
   AND s.role = 'builder'
 ORDER BY s.id`

// QueryWorktreeLedgerRows returns every builder run-started row for a project,
// with its finished event when present.
func QueryWorktreeLedgerRows(ctx context.Context, reader *DbReader, project string) ([]WorktreeLedgerRow, error) {
	out := make([]WorktreeLedgerRow, 0)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, worktreeLedgerQuery, project)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var row WorktreeLedgerRow
			var startedPayload, finishedPayload, finishedAt sql.NullString
			if err := rows.Scan(&row.ID, &row.RunID, &startedPayload, &row.StartedAt, &finishedPayload, &finishedAt); err != nil {
				return err
			}
			if startedPayload.Valid {
				v := startedPayload.String
				row.StartedPayload = &v
			}
			if finishedPayload.Valid {
				v := finishedPayload.String
				row.FinishedPayload = &v
			}
			if finishedAt.Valid {
				v := finishedAt.String
				row.FinishedAt = &v
			}
			out = append(out, row)
		}
		return rows.Err()
	})
	return out, err
}

const buildRunSessionsQuery = `SELECT s.run_id AS runId, s.harness_session AS session FROM workflow_events s
  WHERE s.id IN (SELECT MAX(id) FROM workflow_events
      WHERE project = ?
        AND type = 'run-started'
        AND type IN ('run-started', 'run-finished')
        AND emitter != 'jaxos'
        AND run_id IS NOT NULL
      GROUP BY run_id)
    AND s.role = 'builder'`

// QueryBuildRunSessions maps each builder run_id to its latest recorded
// harness session (nil when the column is NULL), mirroring
// src/server/db/workflows.ts:1954-1961.
func QueryBuildRunSessions(ctx context.Context, reader *DbReader, project string) (map[string]*string, error) {
	out := make(map[string]*string)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, buildRunSessionsQuery, project)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var runID string
			var session sql.NullString
			if err := rows.Scan(&runID, &session); err != nil {
				return err
			}
			var value *string
			if session.Valid {
				v := session.String
				value = &v
			}
			out[runID] = value
		}
		return rows.Err()
	})
	return out, err
}
