package db

import (
	"context"
	"database/sql"
	"errors"
)

// PaneContextRow mirrors src/server/db/environment.ts: nullable columns stay
// pointers so SQL NULL is never collapsed into an empty string.
type PaneContextRow struct {
	Project        *string
	Role           *string
	HarnessSession *string
	Ts             string
}

// CheckDatabaseHealth runs SELECT 1 then PRAGMA user_version, returning the
// schema version like src/server/db/environment.ts:51-83.
func CheckDatabaseHealth(ctx context.Context, reader *DbReader) (int, error) {
	version := 0
	err := reader.query(ctx, func(conn *sql.Conn) error {
		if err := conn.QueryRowContext(ctx, "SELECT 1").Scan(new(int)); err != nil {
			return err
		}
		return conn.QueryRowContext(ctx, "PRAGMA user_version").Scan(&version)
	})
	if err != nil {
		return 0, err
	}
	return version, nil
}

// LatestMetricTimestamp returns the newest metric row's timestamp, or
// (nil, nil) when the metrics table is empty.
func LatestMetricTimestamp(ctx context.Context, reader *DbReader) (*string, error) {
	var ts string
	err := reader.query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, "SELECT ts FROM metrics ORDER BY ts DESC, id DESC LIMIT 1").Scan(&ts)
	})
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &ts, nil
}

const paneContextQuery = `SELECT project, role, harness_session, ts FROM workflow_events
  WHERE pane_key = ? AND pane IS NOT NULL AND emitter NOT IN
  ('jaxos', 'codex-stop', 'codex-permission', 'codex-userprompt', 'codex-toolused', 'codex-subagentstart', 'codex-subagentstop')
  ORDER BY id DESC LIMIT 1`

// QueryPaneContext returns the latest agent-attributed event context for a
// pane key, or (nil, nil) when the pane has no qualifying row.
func QueryPaneContext(ctx context.Context, reader *DbReader, paneKey string) (*PaneContextRow, error) {
	var project, role, harnessSession sql.NullString
	var ts string
	err := reader.query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, paneContextQuery, paneKey).Scan(&project, &role, &harnessSession, &ts)
	})
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	row := &PaneContextRow{Ts: ts}
	if project.Valid {
		v := project.String
		row.Project = &v
	}
	if role.Valid {
		v := role.String
		row.Role = &v
	}
	if harnessSession.Valid {
		v := harnessSession.String
		row.HarnessSession = &v
	}
	return row, nil
}
