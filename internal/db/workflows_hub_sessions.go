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
		for _, row := range evidence.statePane {
			if row.LastEventID.Valid && row.Pane.Valid && row.TmuxIncarnation.Valid {
				keys[core.PaneKey(row.Pane.String, row.TmuxIncarnation.String)] = struct{}{}
			}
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
