package db

import (
	"database/sql"
	"encoding/json"
)

type runRow struct {
	ID             int64
	RunID          *string
	Ts             string
	Role           string
	Type           string
	Emitter        string
	HarnessSession *string
	Payload        map[string]any
}

func fillRunRow(row *runRow, runID, harness, payload sql.NullString) {
	if runID.Valid {
		v := runID.String
		row.RunID = &v
	}
	if harness.Valid {
		v := harness.String
		row.HarnessSession = &v
	}
	if payload.Valid {
		row.Payload = parseStoredPayload(payload.String)
	}
}

func scanRunRow(scanner interface{ Scan(...any) error }, project *string) (runRow, error) {
	var row runRow
	var runID, harness, payload sql.NullString
	dest := []any{&row.ID, &runID, &row.Ts, &row.Role, &row.Type, &row.Emitter, &harness, &payload}
	if project != nil {
		dest = append([]any{project}, dest...)
	}
	if err := scanner.Scan(dest...); err != nil {
		return runRow{}, err
	}
	fillRunRow(&row, runID, harness, payload)
	return row, nil
}

func (sel *hubRunSelection) loadActiveRows(s *hubSnapshot, projectsJSON string) error {
	return s.queryRows(
		`SELECT r.project, s.id, s.run_id, s.ts, s.role, s.type, s.emitter, s.harness_session, s.payload
		 FROM workflow_run_state r
		 JOIN workflow_events s ON s.id = r.latest_start_id
		 WHERE r.project IN (SELECT value FROM json_each(?))
		   AND r.latest_start_id IS NOT NULL AND r.latest_finish_id IS NULL
		 ORDER BY s.id DESC`, []any{projectsJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project string
				row, err := scanRunRow(rows, &project)
				if err != nil {
					return err
				}
				sel.activeByProject[project] = append(sel.activeByProject[project], row)
				sel.runRows[row.ID] = row
				if row.RunID != nil {
					sel.runState[hubRunStateKey{project: project, runID: *row.RunID}] = hubRunStateInfo{startID: row.ID}
				}
			}
			return nil
		})
}

func (sel *hubRunSelection) loadBindingCandidates(s *hubSnapshot, projectsJSON, sessionsJSON, callersJSON string) ([]hubBindingCandidate, error) {
	if sessionsJSON == "" || callersJSON == "" {
		return nil, nil
	}
	pending := make([]hubBindingCandidate, 0)
	err := s.queryRows(
		`SELECT project, run_id, latest_start_id, latest_finish_id, session, caller
		 FROM (
		   SELECT r.project, r.run_id, r.latest_start_id, r.latest_finish_id,
		          s.harness_session AS session, r.caller AS caller,
		          ROW_NUMBER() OVER (
		            PARTITION BY r.project, s.harness_session, r.caller
		            ORDER BY r.latest_finish_id DESC, r.run_id DESC
		          ) AS rn
		   FROM workflow_run_state r
		   JOIN workflow_events s ON s.id = r.latest_start_id
		   WHERE r.project IN (SELECT value FROM json_each(?))
		     AND r.latest_finish_id IS NOT NULL
		     AND s.harness_session IN (SELECT value FROM json_each(?))
		     AND r.caller IN (SELECT value FROM json_each(?))
		 ) ranked WHERE rn = 1`, []any{projectsJSON, sessionsJSON, callersJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var candidate hubBindingCandidate
				var session, caller sql.NullString
				if err := rows.Scan(
					&candidate.Project, &candidate.RunID, &candidate.StartID, &candidate.FinishID, &session, &caller,
				); err != nil {
					return err
				}
				if !session.Valid || !caller.Valid {
					continue
				}
				candidate.Session = session.String
				candidate.Caller = caller.String
				pending = append(pending, candidate)
			}
			return nil
		})
	return pending, err
}

type rawSessionStats struct {
	project           string
	session           string
	maxStartID        int64
	maxFinishID       int64
	candidateRunID    sql.NullString
	candidateStartID  sql.NullInt64
	candidateFinishID sql.NullInt64
}

func (sel *hubRunSelection) loadSessionStats(s *hubSnapshot, projectsJSON, sessionsJSON string) ([]rawSessionStats, error) {
	if sessionsJSON == "" {
		return nil, nil
	}
	stats := make([]rawSessionStats, 0)
	err := s.queryRows(
		`WITH scoped AS (
		   SELECT r.project, r.run_id, r.latest_start_id, r.latest_finish_id, s.harness_session AS session
		   FROM workflow_run_state r
		   JOIN workflow_events s ON s.id = r.latest_start_id
		   WHERE r.project IN (SELECT value FROM json_each(?))
		     AND s.harness_session IN (SELECT value FROM json_each(?))
		 ),
		 agg AS (
		   SELECT project, session, MAX(latest_start_id) AS max_start_id, MAX(latest_finish_id) AS max_finish_id
		   FROM scoped GROUP BY project, session
		 )
		 SELECT a.project, a.session, COALESCE(a.max_start_id, 0), a.max_finish_id,
		        r.run_id, r.latest_start_id, r.latest_finish_id
		 FROM agg a
		 LEFT JOIN scoped r
		   ON r.project = a.project AND r.session = a.session AND r.latest_finish_id = a.max_finish_id`,
		[]any{projectsJSON, sessionsJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row rawSessionStats
				var maxFinish sql.NullInt64
				if err := rows.Scan(
					&row.project, &row.session, &row.maxStartID, &maxFinish,
					&row.candidateRunID, &row.candidateStartID, &row.candidateFinishID,
				); err != nil {
					return err
				}
				if maxFinish.Valid {
					row.maxFinishID = maxFinish.Int64
				}
				stats = append(stats, row)
			}
			return nil
		})
	return stats, err
}

func scopeRecordsJSON(scopes []hubLastRunScope) (string, error) {
	records := make([]map[string]any, 0, len(scopes))
	for _, scope := range scopes {
		owners := make([]map[string]any, 0, len(scope.BoundOwners))
		for _, owner := range scope.BoundOwners {
			owners = append(owners, map[string]any{"session": owner.session, "callers": owner.callers})
		}
		open := scope.OpenSessions
		if open == nil {
			open = []string{}
		}
		records = append(records, map[string]any{
			"project": scope.Project, "openSessions": open, "boundOwners": owners,
		})
	}
	encoded, err := json.Marshal(records)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

func (s *hubSnapshot) loadScopeLastRunCandidates(scopes []hubLastRunScope) (map[string]*hubLastRunCandidate, error) {
	result := make(map[string]*hubLastRunCandidate)
	if len(scopes) == 0 {
		return result, nil
	}
	records, err := scopeRecordsJSON(scopes)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`WITH scopes AS MATERIALIZED (
		   SELECT json_extract(value, '$.project') AS project,
		          json_extract(value, '$.openSessions') AS open_sessions,
		          json_extract(value, '$.boundOwners') AS bound_owners
		   FROM json_each(?)
		 ),
		 open_sessions AS MATERIALIZED (
		   SELECT sc.project AS project, json_each.value AS session
		   FROM scopes sc, json_each(sc.open_sessions)
		 ),
		 bound_calls AS MATERIALIZED (
		   SELECT sc.project AS project,
		          json_extract(bo.value, '$.session') AS session,
		          callers.value AS caller
		   FROM scopes sc, json_each(sc.bound_owners) bo,
		        json_each(json_extract(bo.value, '$.callers')) callers
		 ),
		 eligible AS MATERIALIZED (
		   SELECT r.project, r.run_id, r.latest_start_id, r.latest_finish_id
		   FROM scopes sc
		   JOIN workflow_run_state r ON r.project = sc.project
		   LEFT JOIN workflow_events s ON s.id = r.latest_start_id
		   WHERE NOT EXISTS (
		           SELECT 1 FROM open_sessions os
		           WHERE os.project = sc.project AND os.session = s.harness_session
		         )
		     AND NOT EXISTS (
		           SELECT 1 FROM bound_calls bc
		           WHERE bc.project = sc.project
		             AND bc.session = COALESCE(s.harness_session, '')
		             AND bc.caller = COALESCE(r.caller, '')
		         )
		 ),
		 agg AS (
		   SELECT project, MAX(latest_start_id) AS max_start_id, MAX(latest_finish_id) AS max_finish_id
		   FROM eligible GROUP BY project
		 )
		 SELECT a.project, COALESCE(a.max_start_id, 0), a.max_finish_id, r.run_id, r.latest_start_id, r.latest_finish_id
		 FROM agg a
		 LEFT JOIN eligible r
		   ON r.project = a.project AND r.latest_finish_id = a.max_finish_id
		 ORDER BY a.project, r.run_id`,
		[]any{records}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project string
				var maxStart int64
				var maxFinish, startID, finishID sql.NullInt64
				var runID sql.NullString
				if err := rows.Scan(&project, &maxStart, &maxFinish, &runID, &startID, &finishID); err != nil {
					return err
				}
				if !maxFinish.Valid || !runID.Valid || !finishID.Valid || finishID.Int64 != maxFinish.Int64 || finishID.Int64 <= maxStart {
					continue
				}
				candidate := &hubLastRunCandidate{RunID: runID.String, FinishID: finishID.Int64}
				if startID.Valid {
					candidate.StartID = startID.Int64
				}
				result[project] = candidate
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadRunRowsByIDs(ids []int64) (map[int64]runRow, error) {
	result := make(map[int64]runRow)
	if len(ids) == 0 {
		return result, nil
	}
	list, err := hubJSONList(ids)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT id, run_id, ts, role, type, emitter, harness_session, payload
		 FROM workflow_events WHERE id IN (SELECT value FROM json_each(?))`, []any{list}, func(rows *sql.Rows) error {
			for rows.Next() {
				row, err := scanRunRow(rows, nil)
				if err != nil {
					return err
				}
				result[row.ID] = row
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}
