package db

import (
	"sort"
)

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
