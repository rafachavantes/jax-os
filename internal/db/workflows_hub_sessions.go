package db

import (
	"database/sql"
	"sort"

	"github.com/rafachavantes/jax-os/internal/core"
)

type hubSessionKey struct {
	project string
	key     string
}

type hubPaneDisplayRow struct {
	Pane        string
	Incarnation string
	LastEventTs string
	Emitter     string
}

type hubCodexDisplayRow struct {
	ThreadID string
	LastTs   string
}

type hubWorkingStart struct {
	ID      int64
	Emitter string
}

type hubStoredEvent struct {
	ID           int64
	Ts           string
	Type         string
	Emitter      string
	Payload      string
	PayloadValid bool
	Harness      sql.NullString
}

type hubWaitingRun struct {
	Ts       string
	Finished bool
}

type hubSessionEvidence struct {
	projects      []string
	live          LiveSnapshot
	codexSnapshot *core.CodexSnapshot
	nowMs         int64

	statePane  map[hubSessionKey]*workflowSessionStateRow
	stateCodex map[hubSessionKey]*workflowSessionStateRow

	paneRows  map[string][]hubPaneDisplayRow
	codexRows map[string][]hubCodexDisplayRow

	registrationsByKey map[string]hubPaneRegistration
	events             map[int64]hubStoredEvent
	answeredStops      map[int64]bool
	waitingRuns        map[int64]hubWaitingRun

	latestPaneEvents map[string]latestPaneEvent
	currentProjects  map[string]string
	liveCurrent      map[string]string
	latestSession    map[hubSessionKey]string
	workingStart     map[string]hubWorkingStart
	workingStop      map[string]int64

	codexTurnStart map[hubSessionKey]int64
	codexInFlight  map[hubSessionKey]bool

	subagentCounts hubSubagentCounts
}

func sortedUniqueKeys(values map[string]struct{}) []string {
	out := make([]string, 0, len(values))
	for value := range values {
		out = append(out, value)
	}
	sort.Strings(out)
	return out
}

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

func loadHubSessionEvidence(
	s *hubSnapshot,
	projects []string,
	live LiveSnapshot,
	codexSnapshot *core.CodexSnapshot,
	nowMs int64,
	currentByPaneKey map[string]string,
	needPanes, needCodex bool,
) (*hubSessionEvidence, error) {
	evidence := &hubSessionEvidence{
		projects:           projects,
		live:               live,
		codexSnapshot:      codexSnapshot,
		nowMs:              nowMs,
		statePane:          make(map[hubSessionKey]*workflowSessionStateRow),
		stateCodex:         make(map[hubSessionKey]*workflowSessionStateRow),
		paneRows:           make(map[string][]hubPaneDisplayRow),
		codexRows:          make(map[string][]hubCodexDisplayRow),
		registrationsByKey: make(map[string]hubPaneRegistration),
		events:             make(map[int64]hubStoredEvent),
		answeredStops:      make(map[int64]bool),
		waitingRuns:        make(map[int64]hubWaitingRun),
		latestPaneEvents:   make(map[string]latestPaneEvent),
		currentProjects:    make(map[string]string),
		liveCurrent:        make(map[string]string),
		latestSession:      make(map[hubSessionKey]string),
		workingStart:       make(map[string]hubWorkingStart),
		workingStop:        make(map[string]int64),
		codexTurnStart:     make(map[hubSessionKey]int64),
		codexInFlight:      make(map[hubSessionKey]bool),
	}
	if len(projects) == 0 {
		return evidence, nil
	}
	projectsJSON, err := hubJSONList(projects)
	if err != nil {
		return nil, err
	}
	projectSet := make(map[string]struct{}, len(projects))
	for _, project := range projects {
		projectSet[project] = struct{}{}
	}
	evidence.statePane, evidence.stateCodex, err = s.loadHubStateRows(projectsJSON)
	if err != nil {
		return nil, err
	}
	telemetry, err := s.loadHubTelemetry(projectsJSON)
	if err != nil {
		return nil, err
	}
	evidence.subagentCounts = computeHubSubagentCounts(telemetry, nowMs)

	if needPanes {
		keys := make(map[string]struct{})
		for key, row := range evidence.statePane {
			if row.LastEventID.Valid && row.Pane.Valid && row.TmuxIncarnation.Valid {
				keys[core.PaneKey(row.Pane.String, row.TmuxIncarnation.String)] = struct{}{}
			}
			_ = key
		}
		for _, row := range telemetry {
			if !row.PaneKey.Valid || row.PaneKey.String == "" {
				continue
			}
			if row.Emitter == "jaxos" || core.IsCodexEmitter(row.Emitter) {
				continue
			}
			if _, selected := projectSet[row.Project]; !selected {
				continue
			}
			keys[row.PaneKey.String] = struct{}{}
		}
		keyList := sortedUniqueKeys(keys)
		evidence.paneRows, err = s.loadPaneDisplayRows(projectsJSON, keyList)
		if err != nil {
			return nil, err
		}
		var byProject map[string][]hubPaneRegistration
		evidence.registrationsByKey, byProject, err = s.loadAllPaneRegistrations()
		if err != nil {
			return nil, err
		}
		existing := make(map[string]map[string]struct{}, len(projects))
		for _, project := range projects {
			present := make(map[string]struct{})
			for _, row := range evidence.paneRows[project] {
				present[core.PaneKey(row.Pane, row.Incarnation)] = struct{}{}
			}
			existing[project] = present
		}
		if live.Incarnation != nil {
			for _, project := range projects {
				for _, registration := range byProject[project] {
					if registration.Incarnation != *live.Incarnation {
						continue
					}
					if _, present := live.PaneIDs[registration.Pane]; !present {
						continue
					}
					key := registration.key()
					if _, exists := existing[project][key]; exists {
						continue
					}
					existing[project][key] = struct{}{}
					evidence.paneRows[project] = append(evidence.paneRows[project], hubPaneDisplayRow{
						Pane: registration.Pane, Incarnation: registration.Incarnation,
						LastEventTs: registration.RegisteredAt, Emitter: "",
					})
				}
			}
		}
		for _, project := range projects {
			rows := evidence.paneRows[project]
			sort.SliceStable(rows, func(i, j int) bool { return rows[i].LastEventTs > rows[j].LastEventTs })
			evidence.paneRows[project] = rows
		}

		allKeys := make(map[string]struct{})
		for _, project := range projects {
			for _, row := range evidence.paneRows[project] {
				allKeys[core.PaneKey(row.Pane, row.Incarnation)] = struct{}{}
			}
		}
		liveKeys := livePaneKeys(live)
		for _, key := range liveKeys {
			allKeys[key] = struct{}{}
		}
		allKeyList := sortedUniqueKeys(allKeys)
		if len(allKeyList) > 0 {
			evidence.latestPaneEvents, err = s.latestPaneEventsForKeys(allKeyList)
			if err != nil {
				return nil, err
			}
			evidence.currentProjects = resolveCurrentProjects(allKeyList, evidence.latestPaneEvents, evidence.registrationsByKey)
		}
		if currentByPaneKey != nil {
			evidence.liveCurrent = currentByPaneKey
		} else {
			for _, key := range liveKeys {
				if project, ok := evidence.currentProjects[key]; ok {
					evidence.liveCurrent[key] = project
				}
			}
		}

		latestIDs := make(map[hubSessionKey]int64)
		for key, row := range evidence.statePane {
			if row.LastSession.Valid && row.LastSession.String != "" {
				evidence.latestSession[key] = row.LastSession.String
				if row.LastSessionEventID.Valid {
					latestIDs[key] = row.LastSessionEventID.Int64
				}
			}
		}
		for _, row := range telemetry {
			if !row.PaneKey.Valid || row.PaneKey.String == "" || !row.Harness.Valid || row.Harness.String == "" {
				continue
			}
			if row.Emitter == "jaxos" || core.IsCodexEmitter(row.Emitter) {
				continue
			}
			if _, selected := projectSet[row.Project]; !selected {
				continue
			}
			key := hubSessionKey{project: row.Project, key: row.PaneKey.String}
			if row.ID > latestIDs[key] {
				latestIDs[key] = row.ID
				evidence.latestSession[key] = row.Harness.String
			}
		}

		liveMatches := make(map[string]struct{})
		if live.Incarnation != nil {
			for _, project := range projects {
				for _, row := range evidence.paneRows[project] {
					if row.Incarnation != *live.Incarnation {
						continue
					}
					if _, present := live.PaneIDs[row.Pane]; !present {
						continue
					}
					liveMatches[core.PaneKey(row.Pane, row.Incarnation)] = struct{}{}
				}
			}
		}
		evidence.workingStart, evidence.workingStop, err = s.loadWorkingEvidence(sortedUniqueKeys(liveMatches))
		if err != nil {
			return nil, err
		}
	}

	if needCodex {
		keys := make(map[string]struct{})
		for _, row := range evidence.stateCodex {
			if row.SessionKey != "" {
				keys[row.SessionKey] = struct{}{}
			}
		}
		keyList := sortedUniqueKeys(keys)
		evidence.codexRows, err = s.loadCodexDisplayRows(projectsJSON, keyList)
		if err != nil {
			return nil, err
		}
		if len(keyList) > 0 {
			keysJSON, err := hubJSONList(keyList)
			if err != nil {
				return nil, err
			}
			evidence.codexTurnStart, err = s.loadCodexTurnStarts(projectsJSON, keysJSON)
			if err != nil {
				return nil, err
			}
			evidence.codexInFlight, err = s.loadCodexInFlight(projectsJSON, keysJSON)
			if err != nil {
				return nil, err
			}
		}
	}

	eventIDs := make(map[int64]struct{})
	addState := func(rows map[hubSessionKey]*workflowSessionStateRow) {
		for _, row := range rows {
			if row == nil {
				continue
			}
			if row.LastTurnStopID.Valid {
				eventIDs[row.LastTurnStopID.Int64] = struct{}{}
			}
			if row.PendingQuestionID.Valid {
				eventIDs[row.PendingQuestionID.Int64] = struct{}{}
			}
		}
	}
	if needPanes {
		addState(evidence.statePane)
	}
	if needCodex {
		addState(evidence.stateCodex)
	}
	eventIDList := make([]int64, 0, len(eventIDs))
	for id := range eventIDs {
		eventIDList = append(eventIDList, id)
	}
	sort.Slice(eventIDList, func(i, j int) bool { return eventIDList[i] < eventIDList[j] })
	evidence.events, err = s.loadEventsByIDs(eventIDList)
	if err != nil {
		return nil, err
	}

	needAnswered := make(map[int64]struct{})
	collectStops := func(rows map[hubSessionKey]*workflowSessionStateRow) {
		for _, row := range rows {
			if row == nil || !row.LastTurnStopID.Valid {
				continue
			}
			stopID := row.LastTurnStopID.Int64
			if row.AnswerSourceID.Valid && row.AnswerSourceID.Int64 == stopID {
				evidence.answeredStops[stopID] = row.SuccessfulAnswerEventID.Valid && row.SuccessfulAnswerEventID.Int64 > 0
				continue
			}
			needAnswered[stopID] = struct{}{}
		}
	}
	if needPanes {
		collectStops(evidence.statePane)
	}
	if needCodex {
		collectStops(evidence.stateCodex)
	}
	answeredIDs := make([]int64, 0, len(needAnswered))
	for id := range needAnswered {
		answeredIDs = append(answeredIDs, id)
	}
	sort.Slice(answeredIDs, func(i, j int) bool { return answeredIDs[i] < answeredIDs[j] })
	answered, err := s.loadAnsweredStops(answeredIDs)
	if err != nil {
		return nil, err
	}
	for id := range answered {
		evidence.answeredStops[id] = true
	}

	if needPanes {
		records := make([]map[string]any, 0)
		for key, row := range evidence.statePane {
			if row == nil || !row.LastTurnStopID.Valid || !row.Pane.Valid {
				continue
			}
			stopID := row.LastTurnStopID.Int64
			event, ok := evidence.events[stopID]
			if !ok || !event.PayloadValid || event.Payload == "" {
				continue
			}
			pane := row.Pane.String
			paneKey := core.PaneKey(pane, row.TmuxIncarnation.String)
			isCurrent := evidence.liveCurrent[paneKey] == key.project
			if isCurrent && paneAgentChanged(event.Emitter, live.PaneCommands[pane]) {
				continue
			}
			p := parseStoredPayload(event.Payload)
			status, _ := p["capsule_status"].(string)
			rule, _ := p["capsule_rule"].(string)
			if status == "" || (status != "needs_input" && status != "blocked") {
				continue
			}
			if rule != "classified" && rule != "trailing_question" && rule != "merge-question" {
				continue
			}
			if row.LastTurnStartID.Valid && row.LastTurnStartID.Int64 > stopID {
				continue
			}
			caller := ""
			switch event.Emitter {
			case "claude-stop":
				caller = "claude"
			case "agy-stop":
				caller = "agy"
			}
			if !isCurrent || !event.Harness.Valid || caller == "" {
				continue
			}
			records = append(records, map[string]any{
				"stopId": stopID, "project": key.project, "harness": event.Harness.String, "caller": caller,
			})
		}
		if len(records) > 0 {
			recordsJSON, err := hubJSONRecords(records)
			if err != nil {
				return nil, err
			}
			evidence.waitingRuns, err = s.loadWaitingRuns(recordsJSON)
			if err != nil {
				return nil, err
			}
		}
	}
	return evidence, nil
}

func (e *hubSessionEvidence) stopAnswered(stopID int64) bool {
	return e.answeredStops[stopID]
}

func (e *hubSessionEvidence) questionOwns(project, key string, harness *string) bool {
	if harness == nil {
		return true
	}
	event, ok := e.latestPaneEvents[key]
	if !ok {
		return false
	}
	if !event.Harness.Valid || event.Harness.String != *harness {
		return false
	}
	current, ok := e.currentProjects[key]
	return ok && current == project
}

func (e *hubSessionEvidence) paneWorking(key, pane, incarnation string) bool {
	if _, ok := e.live.PaneIDs[pane]; !ok || e.live.Incarnation == nil || *e.live.Incarnation != incarnation {
		return false
	}
	start, ok := e.workingStart[key]
	if !ok {
		return false
	}
	if stop, hasStop := e.workingStop[key]; hasStop && stop > start.ID {
		return false
	}
	return !paneAgentChanged(start.Emitter, e.live.PaneCommands[pane])
}

func (e *hubSessionEvidence) capsuleForPane(
	project, key string,
	row hubPaneDisplayRow,
	state *workflowSessionStateRow,
	isCurrent bool,
	isAlive func(session string, eventID int64) bool,
) *Capsule {
	if state == nil || !state.LastTurnStopID.Valid {
		return nil
	}
	stopID := state.LastTurnStopID.Int64
	event, ok := e.events[stopID]
	if !ok || !event.PayloadValid || event.Payload == "" {
		return nil
	}
	if isCurrent && paneAgentChanged(event.Emitter, e.live.PaneCommands[row.Pane]) {
		return nil
	}
	if e.stopAnswered(stopID) {
		return nil
	}
	p := parseStoredPayload(event.Payload)
	status, _ := p["capsule_status"].(string)
	if status == "" {
		return nil
	}
	rule, _ := p["capsule_rule"].(string)
	isAgy := event.Emitter == "agy-stop"
	agyAnswerable := isAgy && event.Harness.Valid && e.live.Incarnation != nil &&
		*e.live.Incarnation == row.Incarnation && !e.live.PaneDead[row.Pane] &&
		isAgyCommand(e.live.PaneCommands[row.Pane])
	if agyAnswerable {
		harness := event.Harness.String
		agyAnswerable = e.questionOwns(project, key, &harness)
	}
	if (status == "needs_input" || status == "blocked") &&
		(rule == "classified" || rule == "trailing_question" || rule == "merge-question") {
		if state.LastTurnStartID.Valid && state.LastTurnStartID.Int64 > stopID {
			return nil
		}
		caller := ""
		switch event.Emitter {
		case "claude-stop":
			caller = "claude"
		case "agy-stop":
			caller = "agy"
		}
		if isCurrent && event.Harness.Valid && caller != "" {
			if run, found := e.waitingRuns[stopID]; found {
				if run.Finished {
					return nil
				}
				answerable := isAgy && agyAnswerable
				if !isAgy {
					answerable = true
				}
				return &Capsule{Status: "waiting", DeclaredAt: run.Ts, EventID: stopID, Answerable: answerable}
			}
		}
	}
	answerable := true
	if status == "needs_input" || status == "blocked" {
		if isAgy {
			answerable = agyAnswerable
		} else {
			answerable = event.Harness.Valid && isAlive != nil && isAlive(event.Harness.String, stopID)
		}
	}
	return capsuleFrom(status, p, stopID, event.Ts, answerable)
}

func (e *hubSessionEvidence) pendingQuestionFor(
	project, key string,
	row hubPaneDisplayRow,
	state *workflowSessionStateRow,
) (*PendingQuestion, *string, *bool) {
	if state == nil || !state.PendingQuestionID.Valid {
		return nil, nil, nil
	}
	eventID := state.PendingQuestionID.Int64
	event, ok := e.events[eventID]
	if !ok {
		return nil, nil, nil
	}
	parsed := map[string]any{}
	if event.PayloadValid {
		parsed = core.ProjectPayload("question", parseStoredPayload(event.Payload))
	}
	question := &PendingQuestion{
		EventID: eventID, Pane: row.Pane, TmuxIncarnation: row.Incarnation, Payload: parsed,
	}
	var questionSession *string
	if event.Harness.Valid {
		value := event.Harness.String
		questionSession = &value
	}
	owns := e.questionOwns(project, key, questionSession)
	return question, questionSession, &owns
}

func (e *hubSessionEvidence) panesForProject(project string, isAlive func(session string, eventID int64) bool) []HubPane {
	rows := e.paneRows[project]
	panes := make([]HubPane, 0, len(rows))
	for _, row := range rows {
		key := core.PaneKey(row.Pane, row.Incarnation)
		isCurrent := e.liveCurrent[key] == project
		if command := e.live.PaneCommands[row.Pane]; isCurrent && isCodexCommand(command) && paneAgentChanged(row.Emitter, command) {
			continue
		}
		state := e.statePane[hubSessionKey{project: project, key: key}]
		capsule := e.capsuleForPane(project, key, row, state, isCurrent, isAlive)
		question, questionSession, questionAnswerable := e.pendingQuestionFor(project, key, row, state)
		var capsuleSession *string
		if capsule != nil && state != nil && state.LastTurnStopID.Valid {
			if event, ok := e.events[state.LastTurnStopID.Int64]; ok && event.Harness.Valid {
				value := event.Harness.String
				capsuleSession = &value
			}
		}
		var harness *string
		if session, ok := e.latestSession[hubSessionKey{project: project, key: key}]; ok {
			value := session
			harness = &value
		}
		ref := PaneRef{Pane: row.Pane, TmuxIncarnation: row.Incarnation}
		var subagentCount int
		if nativeCount, ok := nativeAgyCount(e.live, project, ref, isCurrent); ok {
			subagentCount = nativeCount
		} else {
			subagentCount = e.subagentCounts.forPane(project, key, harness)
		}
		working := false
		if isCurrent {
			working = e.paneWorking(key, row.Pane, row.Incarnation)
		}
		pane := HubPane{
			Pane: ref.Pane, TmuxIncarnation: ref.TmuxIncarnation,
			Live: isCurrent, Working: working, Capsule: capsule, PendingQuestion: question,
			LastEventTs: row.LastEventTs, SubagentCount: subagentCount,
			Runtime: runtimeFromEmitter(row.Emitter), HarnessSession: harness,
			CapsuleSession: capsuleSession, QuestionSession: questionSession,
			QuestionAnswerable: questionAnswerable,
		}
		if registration, ok := e.registrationsByKey[key]; ok {
			session := registration.Session
			role := registration.Role
			pane.Session = &session
			pane.Role = &role
		}
		panes = append(panes, pane)
	}
	return panes
}

func (e *hubSessionEvidence) codexResultForProject(project string) CodexSessionsResult {
	sourceOk := e.codexSnapshot != nil && e.codexSnapshot.Ok
	byID := make(map[string]core.CodexThread)
	if e.codexSnapshot != nil && e.codexSnapshot.Ok {
		for _, thread := range e.codexSnapshot.Threads {
			byID[thread.ThreadID] = thread
		}
	}
	rows := e.codexRows[project]
	sessions := make([]HubCodexSession, 0, len(rows))
	tracked := make(map[string]struct{}, len(rows))
	for _, row := range rows {
		threadID := row.ThreadID
		tracked[threadID] = struct{}{}
		thread, hasThread := byID[threadID]
		state := e.stateCodex[hubSessionKey{project: project, key: threadID}]
		var capsule *Capsule
		if state != nil && state.LastTurnStopID.Valid {
			stopID := state.LastTurnStopID.Int64
			if event, ok := e.events[stopID]; ok && event.PayloadValid && event.Payload != "" && !e.stopAnswered(stopID) {
				p := parseStoredPayload(event.Payload)
				if status, _ := p["capsule_status"].(string); status != "" {
					capsule = capsuleFrom(status, p, stopID, event.Ts, true)
				}
			}
		}
		pendingAttention := false
		if state != nil && state.LastAttentionID.Valid {
			pendingAttention = state.LastAttentionID.Int64 > e.codexTurnStart[hubSessionKey{project: project, key: threadID}]
		}
		runInFlight := e.codexInFlight[hubSessionKey{project: project, key: threadID}]
		status := "unknown"
		activeFlags := []string{}
		attention := false
		working := false
		if hasThread {
			status = thread.Status
			if thread.ActiveFlags != nil {
				activeFlags = thread.ActiveFlags
			}
			if thread.Status == "active" {
				for _, flag := range thread.ActiveFlags {
					if flag == "waitingOnApproval" || flag == "waitingOnUserInput" {
						attention = true
						break
					}
				}
				working = !attention
			}
		}
		lastTs := row.LastTs
		sessions = append(sessions, HubCodexSession{
			ThreadID: threadID, Status: status, ActiveFlags: activeFlags, SourceOk: sourceOk,
			Working: working, Attention: attention, PendingAttention: pendingAttention,
			RunInFlight: runInFlight, Capsule: capsule, LastEventTs: &lastTs,
			SubagentCount: e.subagentCounts.forThread(project, threadID),
		})
	}
	untracked := false
	if e.codexSnapshot != nil && e.codexSnapshot.Ok {
		for _, thread := range e.codexSnapshot.Threads {
			if thread.Owner != nil && *thread.Owner == project {
				if _, ok := tracked[thread.ThreadID]; !ok {
					untracked = true
					break
				}
			}
		}
	}
	return CodexSessionsResult{Sessions: sessions, SourceOk: sourceOk, Untracked: untracked}
}
