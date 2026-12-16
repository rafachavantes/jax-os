package db

import (
	"database/sql"
	"encoding/json"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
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

func boundedRunFields(p map[string]any) (kind, runtime, target *string) {
	if raw, ok := p["kind"].(string); ok {
		for _, candidate := range core.RunKinds {
			if raw == candidate {
				kind = &candidate
				break
			}
		}
	}
	if raw, ok := p["runtime"].(string); ok {
		for _, candidate := range core.Runtimes {
			if raw == candidate {
				runtime = &candidate
				break
			}
		}
	}
	if raw, ok := p["target"].(string); ok && raw != "" && len(raw) <= core.WorkflowLimitTarget && !hasControlChars(raw) {
		if kind != nil && (*kind == "spec" || *kind == "plan") {
			parts := strings.Split(raw, "/")
			last := parts[len(parts)-1]
			if last != "" {
				target = &last
			}
		} else if kind != nil {
			target = &raw
		}
	}
	return kind, runtime, target
}

func activeRunFields(row runRow) (runID string, startedAt *string, kind, runtime, target *string) {
	runID = ""
	if row.RunID != nil {
		runID = *row.RunID
	}
	if _, ok := ParseWorkflowTs(row.Ts); ok {
		ts := row.Ts
		startedAt = &ts
	}
	kind, runtime, target = boundedRunFields(core.ProjectPayload("run-started", row.Payload))
	return runID, startedAt, kind, runtime, target
}

func activeRunLastStep(childLogTail ChildLogTailFn, row runRow, kind *string, runID string) *string {
	p := core.ProjectPayload("run-started", row.Payload)
	repo, _ := p["repo"].(string)
	if childLogTail == nil || kind == nil || *kind != "build" || repo == "" {
		return nil
	}
	return childLogTail(repo, runID)
}

func sessionMatchesUnlinked(session *string, openSessions []string) bool {
	if len(openSessions) == 0 {
		return true
	}
	if session == nil {
		return true
	}
	return !containsString(openSessions, *session)
}

func payloadCaller(row runRow) string {
	if raw, ok := row.Payload["caller"].(string); ok {
		return raw
	}
	return ""
}

func isRunBound(row runRow, owners []boundOwner) bool {
	if len(owners) == 0 {
		return false
	}
	session := ""
	if row.HarnessSession != nil {
		session = *row.HarnessSession
	}
	caller := payloadCaller(row)
	for _, owner := range owners {
		if owner.session == session && containsString(owner.callers, caller) {
			return true
		}
	}
	return false
}

type hubRunStateKey struct {
	project string
	runID   string
}

type hubRunStateInfo struct {
	startID  int64
	finishID int64
}

type hubCompletedKey struct {
	project string
	session string
	caller  string
}

type hubBindingCandidate struct {
	Project   string
	RunID     string
	Session   string
	Caller    string
	StartID   int64
	FinishID  int64
	StartRow  *runRow
	FinishRow *runRow
}

type hubLastRunCandidate struct {
	RunID     string
	StartID   int64
	FinishID  int64
	StartRow  *runRow
	FinishRow *runRow
}

type hubSessionRunStats struct {
	MaxStartID     int64
	MaxFinishID    int64
	NewestStartRow *runRow
	LatestFinish   *hubLastRunCandidate
}

type hubLastRunScope struct {
	Project      string
	OpenSessions []string
	BoundOwners  []boundOwner
}

type hubRunSelection struct {
	projects        []string
	activeByProject map[string][]runRow
	completedByKey  map[hubCompletedKey]hubBindingCandidate
	completedList   []hubBindingCandidate
	sessionStats    map[hubSessionKey]hubSessionRunStats
	projectLastRun  map[string]*hubLastRunCandidate
	unlinkedLastRun map[string]*hubLastRunCandidate
	unownedLastRun  map[string]*hubLastRunCandidate
	runRows         map[int64]runRow
	runState        map[hubRunStateKey]hubRunStateInfo
}

func newHubRunSelection(projects []string) *hubRunSelection {
	return &hubRunSelection{
		projects:        projects,
		activeByProject: make(map[string][]runRow),
		completedByKey:  make(map[hubCompletedKey]hubBindingCandidate),
		sessionStats:    make(map[hubSessionKey]hubSessionRunStats),
		projectLastRun:  make(map[string]*hubLastRunCandidate),
		unlinkedLastRun: make(map[string]*hubLastRunCandidate),
		unownedLastRun:  make(map[string]*hubLastRunCandidate),
		runRows:         make(map[int64]runRow),
		runState:        make(map[hubRunStateKey]hubRunStateInfo),
	}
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

func collectID(set map[int64]struct{}, id int64, valid bool) {
	if valid && id > 0 {
		set[id] = struct{}{}
	}
}

func idList(set map[int64]struct{}) []int64 {
	ids := make([]int64, 0, len(set))
	for id := range set {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}

func loadHubRunSelection(
	s *hubSnapshot,
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	panesByProject map[string][]HubPane,
	tmuxSourceOK bool,
	codexSource string,
) (*hubRunSelection, *runBindingIndex, error) {
	sel := newHubRunSelection(projects)
	index := newRunBindingIndex()
	if len(projects) == 0 {
		return sel, index, nil
	}
	projectsJSON, err := hubJSONList(projects)
	if err != nil {
		return nil, nil, err
	}
	sessionSet := make(map[string]struct{})
	callerSet := make(map[string]struct{})
	for _, project := range projects {
		for _, seat := range seatsByProject[project] {
			if seat.SessionID == nil {
				continue
			}
			sessionSet[*seat.SessionID] = struct{}{}
			for _, caller := range seatCallers(seat, panesByProject[project]) {
				callerSet[caller] = struct{}{}
			}
		}
	}
	sessions := sortedUniqueKeys(sessionSet)
	callers := sortedUniqueKeys(callerSet)
	sessionsJSON, err := hubJSONList(sessions)
	if err != nil {
		return nil, nil, err
	}
	callersJSON, err := hubJSONList(callers)
	if err != nil {
		return nil, nil, err
	}
	if len(sessions) == 0 {
		sessionsJSON = ""
	}
	if len(callers) == 0 {
		callersJSON = ""
	}

	if err := sel.loadActiveRows(s, projectsJSON); err != nil {
		return nil, nil, err
	}
	bindingPending, err := sel.loadBindingCandidates(s, projectsJSON, sessionsJSON, callersJSON)
	if err != nil {
		return nil, nil, err
	}
	statsPending, err := sel.loadSessionStats(s, projectsJSON, sessionsJSON)
	if err != nil {
		return nil, nil, err
	}
	projectScopes := make([]hubLastRunScope, 0, len(projects))
	for _, project := range projects {
		projectScopes = append(projectScopes, hubLastRunScope{Project: project})
	}
	projectCandidates, err := s.loadScopeLastRunCandidates(projectScopes)
	if err != nil {
		return nil, nil, err
	}

	eventIDs := make(map[int64]struct{})
	for _, candidate := range bindingPending {
		collectID(eventIDs, candidate.StartID, true)
		collectID(eventIDs, candidate.FinishID, true)
	}
	for _, stats := range statsPending {
		collectID(eventIDs, stats.maxStartID, stats.maxStartID > 0)
		collectID(eventIDs, stats.maxFinishID, stats.maxFinishID > 0)
		collectID(eventIDs, stats.candidateStartID.Int64, stats.candidateStartID.Valid)
		collectID(eventIDs, stats.candidateFinishID.Int64, stats.candidateFinishID.Valid)
	}
	for _, candidate := range projectCandidates {
		collectID(eventIDs, candidate.StartID, candidate.StartID > 0)
		collectID(eventIDs, candidate.FinishID, candidate.FinishID > 0)
	}
	loaded, err := s.loadRunRowsByIDs(idList(eventIDs))
	if err != nil {
		return nil, nil, err
	}
	for id, row := range loaded {
		sel.runRows[id] = row
	}
	rowPtr := func(id int64) *runRow {
		if id == 0 {
			return nil
		}
		row, ok := sel.runRows[id]
		if !ok {
			return nil
		}
		copied := row
		return &copied
	}

	for i := range bindingPending {
		candidate := &bindingPending[i]
		candidate.StartRow = rowPtr(candidate.StartID)
		candidate.FinishRow = rowPtr(candidate.FinishID)
		if candidate.StartRow == nil || candidate.FinishRow == nil {
			continue
		}
		key := hubCompletedKey{project: candidate.Project, session: candidate.Session, caller: candidate.Caller}
		sel.completedByKey[key] = *candidate
		sel.completedList = append(sel.completedList, *candidate)
		sel.runState[hubRunStateKey{project: candidate.Project, runID: candidate.RunID}] = hubRunStateInfo{
			startID: candidate.StartID, finishID: candidate.FinishID,
		}
	}
	for _, stats := range statsPending {
		entry := hubSessionRunStats{
			MaxStartID:     stats.maxStartID,
			MaxFinishID:    stats.maxFinishID,
			NewestStartRow: rowPtr(stats.maxStartID),
		}
		if stats.candidateRunID.Valid && stats.candidateFinishID.Valid {
			candidate := &hubLastRunCandidate{
				RunID:    stats.candidateRunID.String,
				FinishID: stats.candidateFinishID.Int64,
			}
			if stats.candidateStartID.Valid {
				candidate.StartID = stats.candidateStartID.Int64
			}
			candidate.StartRow = rowPtr(candidate.StartID)
			candidate.FinishRow = rowPtr(candidate.FinishID)
			if candidate.FinishRow != nil {
				entry.LatestFinish = candidate
			}
		}
		sel.sessionStats[hubSessionKey{project: stats.project, key: stats.session}] = entry
	}
	for project, candidate := range projectCandidates {
		candidate.StartRow = rowPtr(candidate.StartID)
		candidate.FinishRow = rowPtr(candidate.FinishID)
		if candidate.FinishRow == nil {
			continue
		}
		sel.projectLastRun[project] = candidate
	}

	index = buildBaseRunBindings(projects, seatsByProject, panesByProject, sel, tmuxSourceOK, codexSource)

	unlinkedScopes := make([]hubLastRunScope, 0, len(projects))
	unownedScopes := make([]hubLastRunScope, 0, len(projects))
	for _, project := range projects {
		local := localSessions(seatsByProject[project])
		owners := index.byDestination[project]
		unlinkedScopes = append(unlinkedScopes, hubLastRunScope{
			Project: project, OpenSessions: local, BoundOwners: owners,
		})
		if len(owners) > 0 {
			unownedScopes = append(unownedScopes, hubLastRunScope{
				Project: project, OpenSessions: []string{}, BoundOwners: owners,
			})
		}
	}
	unlinkedCandidates, err := s.loadScopeLastRunCandidates(unlinkedScopes)
	if err != nil {
		return nil, nil, err
	}
	unownedCandidates, err := s.loadScopeLastRunCandidates(unownedScopes)
	if err != nil {
		return nil, nil, err
	}
	secondIDs := make(map[int64]struct{})
	for _, candidate := range unlinkedCandidates {
		collectID(secondIDs, candidate.StartID, candidate.StartID > 0)
		collectID(secondIDs, candidate.FinishID, candidate.FinishID > 0)
	}
	for _, candidate := range unownedCandidates {
		collectID(secondIDs, candidate.StartID, candidate.StartID > 0)
		collectID(secondIDs, candidate.FinishID, candidate.FinishID > 0)
	}
	secondLoaded, err := s.loadRunRowsByIDs(idList(secondIDs))
	if err != nil {
		return nil, nil, err
	}
	for id, row := range secondLoaded {
		sel.runRows[id] = row
	}
	fillCandidateRows := func(candidates map[string]*hubLastRunCandidate) map[string]*hubLastRunCandidate {
		out := make(map[string]*hubLastRunCandidate, len(candidates))
		for project, candidate := range candidates {
			candidate.StartRow = rowPtr(candidate.StartID)
			candidate.FinishRow = rowPtr(candidate.FinishID)
			if candidate.FinishRow == nil {
				continue
			}
			out[project] = candidate
		}
		return out
	}
	sel.unlinkedLastRun = fillCandidateRows(unlinkedCandidates)
	boundUnowned := fillCandidateRows(unownedCandidates)
	hasBoundOwners := make(map[string]bool)
	for _, scope := range unownedScopes {
		hasBoundOwners[scope.Project] = true
	}
	for _, project := range projects {
		if hasBoundOwners[project] {
			if candidate, ok := boundUnowned[project]; ok {
				sel.unownedLastRun[project] = candidate
			}
			continue
		}
		if candidate, ok := sel.projectLastRun[project]; ok {
			sel.unownedLastRun[project] = candidate
		}
	}
	finalizeRunBindingUnknowns(index, projects, seatsByProject, sel, panesByProject, tmuxSourceOK, codexSource)
	return sel, index, nil
}

func localSessions(seats []HubSessionSeat) []string {
	seen := make(map[string]struct{})
	out := make([]string, 0, len(seats))
	for _, seat := range seats {
		if seat.SessionID == nil {
			continue
		}
		if _, ok := seen[*seat.SessionID]; ok {
			continue
		}
		seen[*seat.SessionID] = struct{}{}
		out = append(out, *seat.SessionID)
	}
	sort.Strings(out)
	return out
}

func (sel *hubRunSelection) activeRowsFor(project string, scope *runScope) []runRow {
	rows := sel.activeByProject[project]
	if scope == nil {
		return rows
	}
	out := make([]runRow, 0, len(rows))
	for _, row := range rows {
		switch scope.kind {
		case "session":
			if row.HarnessSession == nil || *row.HarnessSession != scope.session {
				continue
			}
		case "unlinked":
			if !sessionMatchesUnlinked(row.HarnessSession, scope.openSessions) {
				continue
			}
			if isRunBound(row, scope.boundOwners) {
				continue
			}
		}
		out = append(out, row)
	}
	return out
}

func activeRunView(rows []runRow, childLogTail ChildLogTailFn) *HubActiveRun {
	if len(rows) == 0 {
		return nil
	}
	row := rows[0]
	runID, startedAt, kind, runtime, target := activeRunFields(row)
	return &HubActiveRun{
		RunID: runID, StartedAt: startedAt, Kind: kind, Runtime: runtime, Target: target,
		Count: len(rows), LastStep: activeRunLastStep(childLogTail, row, kind, runID),
	}
}

func activeRunsView(rows []runRow) []HubActiveRunSummary {
	out := make([]HubActiveRunSummary, 0, len(rows))
	for _, row := range rows {
		runID, startedAt, kind, runtime, target := activeRunFields(row)
		out = append(out, HubActiveRunSummary{
			RunID: runID, Role: row.Role, Kind: kind, Runtime: runtime, Target: target, StartedAt: startedAt,
		})
	}
	return out
}

func projectLastRunCandidate(candidate *hubLastRunCandidate, project string, relToRepos RelToRepos, ownerProject *string) *HubLastRun {
	if candidate == nil || candidate.FinishRow == nil {
		return nil
	}
	return finishedRunProjection(project, *candidate.FinishRow, candidate.StartRow, relToRepos, ownerProject)
}

func (sel *hubRunSelection) lastRunForProject(project string, relToRepos RelToRepos) *HubLastRun {
	return projectLastRunCandidate(sel.projectLastRun[project], project, relToRepos, nil)
}

func (sel *hubRunSelection) lastRunForScope(project string, scope *runScope, relToRepos RelToRepos) *HubLastRun {
	if scope == nil {
		return sel.lastRunForProject(project, relToRepos)
	}
	switch scope.kind {
	case "session":
		stats, ok := sel.sessionStats[hubSessionKey{project: project, key: scope.session}]
		if !ok || stats.LatestFinish == nil || stats.LatestFinish.FinishID <= stats.MaxStartID {
			return nil
		}
		return projectLastRunCandidate(stats.LatestFinish, project, relToRepos, nil)
	case "unlinked":
		return projectLastRunCandidate(sel.unlinkedLastRun[project], project, relToRepos, nil)
	}
	return nil
}

func (sel *hubRunSelection) unownedLastRunCandidate(project string, openSessions []string, boundOwners []boundOwner) *hubLastRunCandidate {
	candidate := sel.unownedLastRun[project]
	if candidate == nil {
		return nil
	}
	if candidate.StartRow != nil && candidate.StartRow.HarnessSession != nil {
		owner := *candidate.StartRow.HarnessSession
		for _, open := range openSessions {
			if open == owner {
				return nil
			}
		}
	}
	return candidate
}

func (sel *hubRunSelection) unownedLastRunFor(
	project string,
	relToRepos RelToRepos,
	openSessions []string,
	boundOwners []boundOwner,
) *HubLastRun {
	return projectLastRunCandidate(sel.unownedLastRunCandidate(project, openSessions, boundOwners), project, relToRepos, nil)
}

func (sel *hubRunSelection) sessionStatusFor(project, session string) *HubSessionStatus {
	stats, ok := sel.sessionStats[hubSessionKey{project: project, key: session}]
	if !ok {
		return nil
	}
	sp := map[string]any{}
	if stats.NewestStartRow != nil && stats.NewestStartRow.Payload != nil {
		sp = core.ProjectPayload("run-started", stats.NewestStartRow.Payload)
	}
	kind, _, target := boundedRunFields(sp)
	var lastSummary *string
	if stats.LatestFinish != nil && stats.LatestFinish.FinishRow != nil {
		if summary, ok := stats.LatestFinish.FinishRow.Payload["summary"].(string); ok && summary != "" {
			value := truncateUTF16Units(summary, core.WorkflowLimitSummary)
			lastSummary = &value
		}
	}
	return &HubSessionStatus{LatestKind: kind, LatestTarget: target, LastSummary: lastSummary}
}

// --- loop summary ------------------------------------------------------------

type loopRunRow struct {
	ID           int64
	RunID        string
	Ts           string
	Kind         string
	Phase        string
	Branch       string
	BuilderRunID *string
}
