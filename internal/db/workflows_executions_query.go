package db

import (
	"context"
	"database/sql"
	"errors"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

func executionEventBase(prefix string) string {
	return prefix + "run_id IS NOT NULL AND " + prefix + "type IN ('run-started', 'run-finished') " +
		"AND length(" + prefix + "project) BETWEEN 1 AND 64 AND " + prefix + "project NOT GLOB '*[^ -~]*' " +
		"AND length(" + prefix + "run_id) = 12 AND " + prefix + "run_id NOT GLOB '*[^0-9a-f]*'"
}

func executionScalarColumns(prefix string) string {
	payload := prefix + "payload"
	return "CASE WHEN " + prefix + "type = 'run-started' THEN " +
		"CASE WHEN json_valid(" + payload + ") THEN " +
		"CASE WHEN json_extract(" + payload + ", '$.kind') IN ('build','spec','plan','diff','merge') " +
		"THEN json_extract(" + payload + ", '$.kind') END END END AS kind, " +
		"CASE WHEN " + prefix + "type = 'run-finished' THEN " +
		"CASE WHEN json_valid(" + payload + ") THEN " +
		"CASE WHEN json_extract(" + payload + ", '$.contract_status') IN ('ok','missing','invalid','cancelled','interrupted') " +
		"THEN json_extract(" + payload + ", '$.contract_status') ELSE 'invalid' END " +
		"ELSE 'invalid' END END AS contract, " +
		"CASE WHEN " + prefix + "type = 'run-finished' THEN " +
		"CASE WHEN json_valid(" + payload + ") THEN " +
		"CASE WHEN json_extract(" + payload + ", '$.result') IN ('success','failure','blocked') " +
		"THEN json_extract(" + payload + ", '$.result') END END END AS result, " +
		"CASE WHEN " + prefix + "type = 'run-finished' THEN " +
		"CASE WHEN json_valid(" + payload + ") THEN " +
		"CASE WHEN json_extract(" + payload + ", '$.verdict') IN ('approve','approve-with-changes','reject') " +
		"THEN json_extract(" + payload + ", '$.verdict') END END END AS verdict"
}

func executionEventCTE(window, restriction string) string {
	return "ev AS (SELECT id, project, run_id, type, role, emitter, ts, " + executionScalarColumns("") +
		" FROM workflow_events WHERE " + window + " AND " + executionEventBase("") + restriction + ")"
}

const executionGrouped = `s AS (
  SELECT project, run_id, MAX(id) AS id FROM ev
  WHERE type = 'run-started' AND role IN ('builder','reviewer') AND emitter != 'jaxos'
  GROUP BY project, run_id
), f AS (
  SELECT project, run_id, MAX(id) AS id FROM ev
  WHERE type = 'run-finished' AND role IN ('builder','reviewer')
  GROUP BY project, run_id
), fs AS (
  SELECT project, run_id, MIN(id) AS id FROM ev
  WHERE type = 'run-started' AND role IN ('builder','reviewer') AND emitter != 'jaxos'
    AND jaxos_ts_ms(ts) IS NOT NULL
  GROUP BY project, run_id
), ff AS (
  SELECT project, run_id, MAX(id) AS id FROM ev
  WHERE type = 'run-finished' AND role IN ('builder','reviewer') AND jaxos_ts_ms(ts) IS NOT NULL
  GROUP BY project, run_id
), g AS (
  SELECT project, run_id, MAX(id) AS latest_id FROM ev
  WHERE (type = 'run-started' AND role IN ('builder','reviewer') AND emitter != 'jaxos')
     OR (type = 'run-finished' AND role IN ('builder','reviewer'))
  GROUP BY project, run_id
), fc AS (
  SELECT ev.project, ev.run_id,
    COUNT(DISTINCT ev.role || '|' || ev.contract || '|' ||
      COALESCE(ev.result, '') || '|' || COALESCE(ev.verdict, '')) AS conflicts
  FROM ev LEFT JOIN s ON s.project = ev.project AND s.run_id = ev.run_id
  WHERE ev.type = 'run-finished' AND ev.role IN ('builder','reviewer')
    AND (s.id IS NULL OR ev.id > s.id)
  GROUP BY ev.project, ev.run_id
), q AS (
  SELECT g.project AS project, g.run_id AS run_id, g.latest_id AS latest_id,
    s.id AS start_id, f.id AS finish_id, fs.id AS first_start_id, ff.id AS last_finish_id,
    COALESCE(evs.role, evf.role) AS role,
    evs.kind AS kind,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN 1 ELSE 0 END AS terminal,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN evf.contract ELSE NULL END AS contract,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN evf.result ELSE NULL END AS result,
    CASE WHEN f.id IS NOT NULL AND (s.id IS NULL OR f.id > s.id) THEN evf.verdict ELSE NULL END AS verdict,
    CASE WHEN s.id IS NOT NULL AND f.id IS NOT NULL AND evs.role != evf.role THEN 1 ELSE 0 END AS role_conflict
  FROM g
  LEFT JOIN s ON s.project = g.project AND s.run_id = g.run_id
  LEFT JOIN f ON f.project = g.project AND f.run_id = g.run_id
  LEFT JOIN ev evs ON evs.id = s.id
  LEFT JOIN ev evf ON evf.id = f.id
  LEFT JOIN fs ON fs.project = g.project AND fs.run_id = g.run_id
  LEFT JOIN ff ON ff.project = g.project AND ff.run_id = g.run_id
), r AS (
  SELECT q.*,
    CASE
      WHEN q.terminal = 0 THEN 'open'
      WHEN q.contract IN ('cancelled','interrupted') THEN q.contract
      WHEN q.role = 'builder' AND q.contract IN ('ok','missing','invalid') THEN COALESCE(q.result, 'unknown')
      WHEN q.role = 'reviewer' AND q.contract = 'ok' THEN COALESCE(q.verdict, 'unknown')
      ELSE 'unknown' END AS outcome,
    CASE
      WHEN q.kind = 'merge' THEN 1
      WHEN q.kind = 'build' AND COALESCE(q.role, '') != 'builder' THEN 1
      WHEN q.kind IN ('spec','plan','diff') AND COALESCE(q.role, '') != 'reviewer' THEN 1
      WHEN q.role_conflict = 1 THEN 1
      ELSE 0 END AS conflict
  FROM q
)`

type executionQueryRow struct {
	destination    string
	runID          string
	latestID       int64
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

func executionCursorCutoff(ctx context.Context, reader *DbReader, filters ExecutionFilters, cursor *ExecutionCursor, nowMs int64) (any, int64, error) {
	var maxID int64
	if err := queryRowScan(ctx, reader, "SELECT COALESCE(MAX(id), 0) FROM workflow_events", nil, &maxID); err != nil {
		return nil, 0, err
	}
	identity := filters.identity()
	if cursor == nil {
		cutoff := executionPeriodCutoff(filters.Period, nowMs)
		if cutoff == nil {
			return nil, maxID, nil
		}
		ms, ok := ParseWorkflowTs(*cutoff)
		if !ok {
			return nil, 0, errors.New("invalid period cutoff")
		}
		return ms, maxID, nil
	}
	if cursor.Identity != identity || cursor.LastID > cursor.Fence || cursor.Fence > maxID {
		return nil, 0, errors.New("invalid cursor")
	}
	if filters.Period != "all" && cursor.Cutoff == nil {
		return nil, 0, errors.New("invalid cursor")
	}
	if cursor.Cutoff == nil {
		return nil, cursor.Fence, nil
	}
	ms, ok := ParseWorkflowTs(*cursor.Cutoff)
	if !ok {
		return nil, 0, errors.New("invalid cursor")
	}
	return ms, cursor.Fence, nil
}

func buildExecutionQuery(filters ExecutionFilters, cursor *ExecutionCursor, fence int64, cutoffMs any) (string, []any) {
	where := []string{"(r.kind IS NULL OR r.kind != 'merge')"}
	params := []any{fence}
	restriction := ""
	if filters.Run != nil {
		restriction = " AND project = ? AND run_id = ?"
		params = append(params, filters.Run.Project, filters.Run.RunID)
	} else if filters.Project != "" {
		restriction = " AND project = ?"
		params = append(params, filters.Project)
	}
	if filters.Kind == "build" || filters.Kind == "review" {
		role := "reviewer"
		if filters.Kind == "build" {
			role = "builder"
		}
		where = append(where, "r.role = ?", "r.conflict = 0")
		params = append(params, role)
	} else if filters.Kind != "all" {
		where = append(where, "r.kind = ?", "r.conflict = 0")
		params = append(params, filters.Kind)
	}
	if filters.State == "open" || filters.State == "finished" {
		terminal := 1
		if filters.State == "open" {
			terminal = 0
		}
		where = append(where, "r.terminal = ?")
		params = append(params, terminal)
	} else if filters.State != "all" {
		where = append(where, "r.terminal = 1 AND r.outcome = ?")
		params = append(params, filters.State)
	}
	if cutoffMs != nil {
		where = append(where, "jaxos_ts_ms(COALESCE(fsr.ts, ffr.ts)) >= ?")
		params = append(params, cutoffMs)
	}
	if cursor != nil {
		where = append(where, `(r.latest_id < ? OR (r.latest_id = ? AND (r.project > ? OR (r.project = ? AND r.run_id > ?))))`)
		params = append(params, cursor.LastID, cursor.LastID, cursor.Project, cursor.Project, cursor.RunID)
	}
	sqlText := `WITH ` + executionEventCTE("id <= ?", restriction) + `, ` + executionGrouped + `, page AS (
    SELECT r.project AS destination, r.run_id AS runId, r.latest_id AS latestId,
      r.start_id AS startId, evs.role AS startRole, evs.ts AS startTs,
      r.finish_id AS finishId, evf.role AS finishRole, evf.ts AS finishTs,
      fsr.ts AS firstStartTs, ffr.ts AS lastFinishTs,
      CASE WHEN COALESCE(fc.conflicts, 0) > 1 THEN 1 ELSE 0 END AS finishConflict
    FROM r
    LEFT JOIN ev evs ON evs.id = r.start_id
    LEFT JOIN ev evf ON evf.id = r.finish_id
    LEFT JOIN ev fsr ON fsr.id = r.first_start_id
    LEFT JOIN ev ffr ON ffr.id = r.last_finish_id
    LEFT JOIN fc ON fc.project = r.project AND fc.run_id = r.run_id
    WHERE ` + strings.Join(where, " AND ") + `
    ORDER BY r.latest_id DESC, r.project ASC, r.run_id ASC
    LIMIT ?
  )
  SELECT page.destination, page.runId, page.latestId, page.startId, page.startRole, page.startTs,
    sr.payload AS startPayload, page.finishId, page.finishRole, page.finishTs,
    fr.payload AS finishPayload, page.firstStartTs, page.lastFinishTs, page.finishConflict
  FROM page
  LEFT JOIN workflow_events sr ON sr.id = page.startId
  LEFT JOIN workflow_events fr ON fr.id = page.finishId
  ORDER BY page.latestId DESC, page.destination ASC, page.runId ASC`
	params = append(params, filters.Limit+1)
	return sqlText, params
}

func scanExecutionQueryRows(rows *sql.Rows) ([]executionQueryRow, error) {
	out := make([]executionQueryRow, 0)
	for rows.Next() {
		var row executionQueryRow
		if err := rows.Scan(
			&row.destination, &row.runID, &row.latestID, &row.startID, &row.startRole, &row.startTs,
			&row.startPayload, &row.finishID, &row.finishRole, &row.finishTs, &row.finishPayload,
			&row.firstStartTs, &row.lastFinishTs, &row.finishConflict,
		); err != nil {
			return nil, err
		}
		out = append(out, row)
	}
	return out, rows.Err()
}

func nullableStringPtr(value sql.NullString) *string {
	if !value.Valid {
		return nil
	}
	v := value.String
	return &v
}

func executionFacts(row executionQueryRow) ExecutionFacts {
	facts := ExecutionFacts{
		Project: row.destination, RunID: row.runID, LatestEventID: row.latestID,
		FirstStartTs: nullableStringPtr(row.firstStartTs), LastFinishTs: nullableStringPtr(row.lastFinishTs),
		FinishConflict: row.finishConflict == 1,
	}
	if row.startID.Valid {
		facts.Start = &ExecutionEventFact{
			ID: row.startID.Int64, Role: nullableStringPtr(row.startRole), Ts: row.startTs.String,
			Payload: projectStoredPayload("run-started", row.startPayload),
		}
	}
	if row.finishID.Valid {
		facts.Finish = &ExecutionEventFact{
			ID: row.finishID.Int64, Role: nullableStringPtr(row.finishRole), Ts: row.finishTs.String,
			Payload: projectStoredPayload("run-finished", row.finishPayload),
		}
	}
	return facts
}

// QueryExecutions runs the durable execution history keyset query.
func QueryExecutions(ctx context.Context, reader *DbReader, filters ExecutionFilters, cursor *ExecutionCursor, nowMs int64) (ExecutionPage, error) {
	cutoffMs, fence, err := executionCursorCutoff(ctx, reader, filters, cursor, nowMs)
	if err != nil {
		return ExecutionPage{}, err
	}
	sqlText, params := buildExecutionQuery(filters, cursor, fence, cutoffMs)
	rows := make([]executionQueryRow, 0)
	err = queryRows(ctx, reader, sqlText, params, func(qr *sql.Rows) error {
		scanned, err := scanExecutionQueryRows(qr)
		if err != nil {
			return err
		}
		rows = append(rows, scanned...)
		return nil
	})
	if err != nil {
		return ExecutionPage{}, err
	}
	pageRows := rows
	if len(pageRows) > filters.Limit {
		pageRows = pageRows[:filters.Limit]
	}
	mapped := make([]ExecutionRow, 0, len(pageRows))
	for _, row := range pageRows {
		built := BuildExecutionRow(executionFacts(row))
		if built != nil {
			mapped = append(mapped, *built)
		}
	}
	var nextCursor *string
	if len(rows) > filters.Limit && len(pageRows) > 0 {
		last := pageRows[len(pageRows)-1]
		cursorValue := ExecutionCursor{
			V: 1, Fence: fence, LastID: last.latestID, Project: last.destination, RunID: last.runID,
			Identity: filters.identity(),
		}
		if filters.Period != "all" && cutoffMs != nil {
			if ms, ok := cutoffMs.(int64); ok {
				value := core.FormatTS(timeFromMs(ms))
				cursorValue.Cutoff = &value
			}
		}
		encoded := EncodeExecutionCursor(cursorValue)
		nextCursor = &encoded
	}
	return ExecutionPage{Rows: mapped, NextCursor: nextCursor}, nil
}
