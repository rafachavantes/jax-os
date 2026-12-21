package db

import (
	"database/sql"
)

func (s *hubSnapshot) loadHubTelemetry(projectsJSON string) ([]hubTelemetryRow, error) {
	rows := make([]hubTelemetryRow, 0)
	err := s.queryRows(
		`SELECT id, ts, project, type, emitter, pane_key, harness_session,
		        CASE WHEN type IN ('subagent-started', 'subagent-stopped') AND json_valid(payload)
		             THEN json_extract(payload, '$.agent_id') END
		 FROM workflow_events
		 WHERE project IN (SELECT value FROM json_each(?))
		   AND (
		     (type = 'tool-used' AND pane_key IS NOT NULL AND pane_key <> '')
		     OR (type IN ('subagent-started', 'subagent-stopped')
		         AND (pane_key IS NOT NULL OR harness_session IS NOT NULL))
		   )`,
		[]any{projectsJSON}, func(qr *sql.Rows) error {
			for qr.Next() {
				var row hubTelemetryRow
				if err := qr.Scan(
					&row.ID, &row.Ts, &row.Project, &row.Type, &row.Emitter,
					&row.PaneKey, &row.Harness, &row.AgentID,
				); err != nil {
					return err
				}
				rows = append(rows, row)
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return rows, nil
}

func (s *hubSnapshot) loadHubStateRows(projectsJSON string) (map[hubSessionKey]*workflowSessionStateRow, map[hubSessionKey]*workflowSessionStateRow, error) {
	paneState := make(map[hubSessionKey]*workflowSessionStateRow)
	codexState := make(map[hubSessionKey]*workflowSessionStateRow)
	err := s.queryRows(
		"SELECT "+workflowSessionStateColumns+" FROM workflow_session_state WHERE project IN (SELECT value FROM json_each(?))",
		[]any{projectsJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				row, err := scanWorkflowSessionStateRow(rows)
				if err != nil {
					return err
				}
				key := hubSessionKey{project: row.Project, key: row.SessionKey}
				switch row.Transport {
				case "pane":
					paneState[key] = row
				case "codex":
					codexState[key] = row
				}
			}
			return nil
		})
	if err != nil {
		return nil, nil, err
	}
	return paneState, codexState, nil
}

func (s *hubSnapshot) loadAllPaneRegistrations() (map[string]hubPaneRegistration, map[string][]hubPaneRegistration, error) {
	byKey := make(map[string]hubPaneRegistration)
	byProject := make(map[string][]hubPaneRegistration)
	err := s.queryRows(
		"SELECT session, pane, tmux_incarnation, project, role, registered_at FROM workflow_sessions",
		nil, func(rows *sql.Rows) error {
			for rows.Next() {
				var row hubPaneRegistration
				if err := rows.Scan(&row.Session, &row.Pane, &row.Incarnation, &row.Project, &row.Role, &row.RegisteredAt); err != nil {
					return err
				}
				byKey[row.key()] = row
				byProject[row.Project] = append(byProject[row.Project], row)
			}
			return nil
		})
	if err != nil {
		return nil, nil, err
	}
	return byKey, byProject, nil
}

func (s *hubSnapshot) loadPaneDisplayRows(projectsJSON string, keys []string) (map[string][]hubPaneDisplayRow, error) {
	result := make(map[string][]hubPaneDisplayRow)
	if len(keys) == 0 {
		return result, nil
	}
	keysJSON, err := hubJSONList(keys)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT project, pane, tmux_incarnation, MAX(ts) AS lastEventTs, emitter
		 FROM workflow_events INDEXED BY workflow_events_pane_key
		 WHERE project IN (SELECT value FROM json_each(?))
		   AND pane_key IN (SELECT value FROM json_each(?))
		   AND pane IS NOT NULL AND tmux_incarnation IS NOT NULL
		   AND `+paneAgentFilter+`
		 GROUP BY project, pane, tmux_incarnation
		 ORDER BY lastEventTs DESC`, []any{projectsJSON, keysJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project string
				var row hubPaneDisplayRow
				if err := rows.Scan(&project, &row.Pane, &row.Incarnation, &row.LastEventTs, &row.Emitter); err != nil {
					return err
				}
				result[project] = append(result[project], row)
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadCodexDisplayRows(projectsJSON string, keys []string) (map[string][]hubCodexDisplayRow, error) {
	result := make(map[string][]hubCodexDisplayRow)
	if len(keys) == 0 {
		return result, nil
	}
	keysJSON, err := hubJSONList(keys)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT project, harness_session AS session, MAX(ts) AS lastTs
		 FROM workflow_events INDEXED BY workflow_events_harness_session
		 WHERE project IN (SELECT value FROM json_each(?))
		   AND harness_session IN (SELECT value FROM json_each(?))
		   AND emitter IN ('codex-stop', 'codex-permission', 'codex-userprompt')
		   AND harness_session IS NOT NULL
		 GROUP BY project, harness_session
		 ORDER BY lastTs DESC, harness_session DESC`, []any{projectsJSON, keysJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project string
				var row hubCodexDisplayRow
				if err := rows.Scan(&project, &row.ThreadID, &row.LastTs); err != nil {
					return err
				}
				result[project] = append(result[project], row)
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadEventsByIDs(ids []int64) (map[int64]hubStoredEvent, error) {
	result := make(map[int64]hubStoredEvent)
	if len(ids) == 0 {
		return result, nil
	}
	list, err := hubJSONList(ids)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT id, ts, type, emitter, payload, harness_session FROM workflow_events
		 WHERE id IN (SELECT value FROM json_each(?))`, []any{list}, func(rows *sql.Rows) error {
			for rows.Next() {
				var event hubStoredEvent
				var payload sql.NullString
				if err := rows.Scan(&event.ID, &event.Ts, &event.Type, &event.Emitter, &payload, &event.Harness); err != nil {
					return err
				}
				if payload.Valid {
					event.Payload = payload.String
					event.PayloadValid = true
				}
				result[event.ID] = event
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadAnsweredStops(ids []int64) (map[int64]bool, error) {
	result := make(map[int64]bool)
	if len(ids) == 0 {
		return result, nil
	}
	list, err := hubJSONList(ids)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT DISTINCT json_extract(payload, '$.question_event_id')
		 FROM workflow_events INDEXED BY workflow_events_question_answered
		 WHERE type = 'question-answered' AND json_valid(payload)
		   AND json_extract(payload, '$.question_event_id') IN (SELECT value FROM json_each(?))
		   AND json_extract(payload, '$.ok') = 1`, []any{list}, func(rows *sql.Rows) error {
			for rows.Next() {
				var id sql.NullInt64
				if err := rows.Scan(&id); err != nil {
					return err
				}
				if id.Valid {
					result[id.Int64] = true
				}
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadWaitingRuns(recordsJSON string) (map[int64]hubWaitingRun, error) {
	result := make(map[int64]hubWaitingRun)
	if recordsJSON == "" {
		return result, nil
	}
	err := s.queryRows(
		`WITH stops AS (
		   SELECT CAST(json_extract(value, '$.stopId') AS INTEGER) AS stop_id,
		          json_extract(value, '$.project') AS project,
		          json_extract(value, '$.harness') AS harness,
		          json_extract(value, '$.caller') AS caller
		   FROM json_each(?)
		 ),
		 ranked AS (
		   SELECT stops.stop_id, s.ts,
		     CASE WHEN EXISTS (
		       SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id
		     ) THEN 1 ELSE 0 END AS finished,
		     ROW_NUMBER() OVER (
		       PARTITION BY stops.stop_id
		       ORDER BY CASE WHEN EXISTS (
		         SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id
		       ) THEN 1 ELSE 0 END ASC, s.id DESC
		     ) AS rn
		   FROM stops
		   JOIN workflow_events s
		     ON s.project = stops.project
		    AND s.harness_session = stops.harness
		    AND s.type = 'run-started'
		    AND s.run_id IS NOT NULL
		    AND s.id > stops.stop_id
		    AND json_extract(s.payload, '$.caller') = stops.caller
		 )
		 SELECT stop_id, ts, finished FROM ranked WHERE rn = 1`, []any{recordsJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var stopID, finished int64
				var ts string
				if err := rows.Scan(&stopID, &ts, &finished); err != nil {
					return err
				}
				result[stopID] = hubWaitingRun{Ts: ts, Finished: finished == 1}
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadCodexTurnStarts(projectsJSON, keysJSON string) (map[hubSessionKey]int64, error) {
	result := make(map[hubSessionKey]int64)
	err := s.queryRows(
		`SELECT project, harness_session, MAX(id)
		 FROM workflow_events INDEXED BY workflow_events_harness_session
		 WHERE project IN (SELECT value FROM json_each(?))
		   AND harness_session IN (SELECT value FROM json_each(?))
		   AND type = 'turn-started'
		 GROUP BY project, harness_session`, []any{projectsJSON, keysJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project, thread string
				var maxID sql.NullInt64
				if err := rows.Scan(&project, &thread, &maxID); err != nil {
					return err
				}
				if maxID.Valid {
					result[hubSessionKey{project: project, key: thread}] = maxID.Int64
				}
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadCodexInFlight(projectsJSON, keysJSON string) (map[hubSessionKey]bool, error) {
	result := make(map[hubSessionKey]bool)
	err := s.queryRows(
		`SELECT DISTINCT s.project, s.harness_session
		 FROM workflow_events s INDEXED BY workflow_events_harness_session
		 WHERE s.project IN (SELECT value FROM json_each(?))
		   AND s.harness_session IN (SELECT value FROM json_each(?))
		   AND s.type = 'run-started'
		   AND json_extract(s.payload, '$.caller') = 'codex'
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id
		   )`, []any{projectsJSON, keysJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project, thread string
				if err := rows.Scan(&project, &thread); err != nil {
					return err
				}
				result[hubSessionKey{project: project, key: thread}] = true
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadWorkingEvidence(keys []string) (map[string]hubWorkingStart, map[string]int64, error) {
	starts := make(map[string]hubWorkingStart)
	stops := make(map[string]int64)
	if len(keys) == 0 {
		return starts, stops, nil
	}
	keysJSON, err := hubJSONList(keys)
	if err != nil {
		return nil, nil, err
	}
	err = s.queryRows(
		`SELECT pane_key, id, emitter FROM workflow_events
		 WHERE pane_key IN (SELECT value FROM json_each(?))
		   AND type = 'turn-started' AND `+paneAgentFilter+`
		 ORDER BY id DESC`, []any{keysJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var key, emitter string
				var id int64
				if err := rows.Scan(&key, &id, &emitter); err != nil {
					return err
				}
				if _, seen := starts[key]; !seen {
					starts[key] = hubWorkingStart{ID: id, Emitter: emitter}
				}
			}
			return nil
		})
	if err != nil {
		return nil, nil, err
	}
	err = s.queryRows(
		`SELECT pane_key, MAX(id) FROM workflow_events
		 WHERE pane_key IN (SELECT value FROM json_each(?))
		   AND type = 'turn-stopped' AND `+paneAgentFilter+`
		 GROUP BY pane_key`, []any{keysJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var key string
				var id sql.NullInt64
				if err := rows.Scan(&key, &id); err != nil {
					return err
				}
				if id.Valid {
					stops[key] = id.Int64
				}
			}
			return nil
		})
	if err != nil {
		return nil, nil, err
	}
	return starts, stops, nil
}
