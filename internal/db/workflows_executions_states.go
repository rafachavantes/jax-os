package db

import (
	"context"
	"database/sql"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

type ExecutionSelector struct {
	Destination string
	RunID       string
}

type CurrentExecutionState struct {
	Destination      string
	RunID            string
	Row              *ExecutionRow
	StartEventID     *int64
	FinishEventID    *int64
	AttemptStartedAt *string
	AttemptSession   *string
}

// GetCurrentRunStates resolves at most 20 selectors through one bounded statement.
func GetCurrentRunStates(ctx context.Context, reader *DbReader, selectors []ExecutionSelector) ([]CurrentExecutionState, error) {
	bounded := make([]ExecutionSelector, 0, len(selectors))
	for _, selector := range selectors {
		if len(bounded) >= 20 {
			break
		}
		if projectLabelRe.MatchString(selector.Destination) && core.RunIDRe.MatchString(selector.RunID) {
			bounded = append(bounded, selector)
		}
	}
	if len(bounded) == 0 {
		return []CurrentExecutionState{}, nil
	}
	unique := make([]ExecutionSelector, 0, len(bounded))
	seen := make(map[ExecutionSelector]struct{}, len(bounded))
	for _, selector := range bounded {
		if _, ok := seen[selector]; ok {
			continue
		}
		seen[selector] = struct{}{}
		unique = append(unique, selector)
	}
	values := make([]string, len(unique))
	params := make([]any, 0, len(unique)*2)
	for i, selector := range unique {
		values[i] = "(?, ?)"
		params = append(params, selector.Destination, selector.RunID)
	}
	sqlText := `WITH raw_sel(project, run_id) AS (VALUES ` + strings.Join(values, ", ") + `),
    uniq AS (SELECT DISTINCT project, run_id FROM raw_sel),
    ev AS (
      SELECT e.id, e.project, e.run_id, e.type, e.role, e.emitter, e.ts, ` + executionScalarColumns("e.") + `
      FROM uniq u
      JOIN workflow_events e ON e.project = u.project AND e.run_id = u.run_id
      WHERE ` + executionEventBase("e.") + `
    ),
    fc AS (
      SELECT ev.project, ev.run_id,
        COUNT(DISTINCT ev.role || '|' || ev.contract || '|' ||
          COALESCE(ev.result, '') || '|' || COALESCE(ev.verdict, '')) AS conflicts
      FROM ev
      JOIN workflow_run_state r ON r.project = ev.project AND r.run_id = ev.run_id
      WHERE ev.type = 'run-finished' AND ev.role IN ('builder','reviewer')
        AND (r.latest_start_id IS NULL OR ev.id > r.latest_start_id)
      GROUP BY ev.project, ev.run_id
    )
    SELECT k.project AS destination, k.run_id AS runId,
      MAX(COALESCE(s.id, 0), COALESCE(f.id, 0)) AS latestId,
      s.id AS startId, s.role AS startRole, s.ts AS startTs, s.payload AS startPayload,
      f.id AS finishId, f.role AS finishRole, f.ts AS finishTs, f.payload AS finishPayload,
      r.first_start_ts AS firstStartTs, r.latest_finish_ts AS lastFinishTs,
      CASE WHEN COALESCE(fc.conflicts, 0) > 1 THEN 1 ELSE 0 END AS finishConflict
    FROM raw_sel k
    JOIN workflow_run_state r ON r.project = k.project AND r.run_id = k.run_id
    LEFT JOIN workflow_events s ON s.id = r.latest_start_id
    LEFT JOIN workflow_events f ON f.id = r.latest_finish_id
    LEFT JOIN fc ON fc.project = k.project AND fc.run_id = k.run_id`
	type stateRow struct {
		destination    string
		runID          string
		latestID       sql.NullInt64
		startID        sql.NullInt64
		startRole      sql.NullString
		startTs        sql.NullString
		startPayload   sql.NullString
		finishID       sql.NullInt64
		finishRole     sql.NullString
		finishTs       sql.NullString
		finishPayload  sql.NullString
		firstStartTs   sql.NullString
		lastFinishTs   sql.NullString
		finishConflict int
	}
	bySelector := make(map[ExecutionSelector]stateRow, len(unique))
	err := queryRows(ctx, reader, sqlText, params, func(qr *sql.Rows) error {
		for qr.Next() {
			var row stateRow
			if err := qr.Scan(
				&row.destination, &row.runID, &row.latestID, &row.startID, &row.startRole,
				&row.startTs, &row.startPayload, &row.finishID, &row.finishRole, &row.finishTs,
				&row.finishPayload, &row.firstStartTs, &row.lastFinishTs, &row.finishConflict,
			); err != nil {
				return err
			}
			bySelector[ExecutionSelector{Destination: row.destination, RunID: row.runID}] = row
		}
		return qr.Err()
	})
	if err != nil {
		return nil, err
	}
	out := make([]CurrentExecutionState, 0, len(bounded))
	for _, selector := range bounded {
		row, ok := bySelector[selector]
		if !ok {
			out = append(out, CurrentExecutionState{Destination: selector.Destination, RunID: selector.RunID})
			continue
		}
		var start, finish *ExecutionEventFact
		if row.startID.Valid {
			start = &ExecutionEventFact{
				ID: row.startID.Int64, Role: nullableStringPtr(row.startRole), Ts: row.startTs.String,
				Payload: projectStoredPayload("run-started", row.startPayload),
			}
		}
		if row.finishID.Valid {
			finish = &ExecutionEventFact{
				ID: row.finishID.Int64, Role: nullableStringPtr(row.finishRole), Ts: row.finishTs.String,
				Payload: projectStoredPayload("run-finished", row.finishPayload),
			}
		}
		facts := ExecutionFacts{
			Project: row.destination, RunID: row.runID, LatestEventID: row.latestID.Int64,
			Start: start, Finish: finish,
			FirstStartTs: nullableStringPtr(row.firstStartTs), LastFinishTs: nullableStringPtr(row.lastFinishTs),
			FinishConflict: row.finishConflict == 1,
		}
		built := BuildExecutionRow(facts)
		state := CurrentExecutionState{Destination: row.destination, RunID: row.runID, Row: built}
		if start != nil {
			id := start.ID
			state.StartEventID = &id
		}
		if finish != nil {
			id := finish.ID
			state.FinishEventID = &id
		}
		if built != nil {
			state.AttemptStartedAt = built.AttemptStartedAt
		}
		if start != nil {
			if session, ok := start.Payload["session"].(string); ok && session != "" &&
				len(session) <= core.WorkflowLimitSession && !core.ControlCharsRe.MatchString(session) {
				value := session
				state.AttemptSession = &value
			}
		}
		out = append(out, state)
	}
	return out, nil
}
