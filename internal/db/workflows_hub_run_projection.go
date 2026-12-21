package db

import (
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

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
