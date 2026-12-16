package db

import "sort"

type combinedRuns struct {
	ActiveRun  *HubActiveRun
	ActiveRuns []HubActiveRunSummary
	LastRun    *HubLastRun
}

func candidateFromBinding(candidate hubBindingCandidate) *hubLastRunCandidate {
	return &hubLastRunCandidate{
		RunID:     candidate.RunID,
		StartID:   candidate.StartID,
		FinishID:  candidate.FinishID,
		StartRow:  candidate.StartRow,
		FinishRow: candidate.FinishRow,
	}
}

func (sel *hubRunSelection) ownerCombinedRuns(
	ownerProject, session string,
	callers []string,
	refs []runRef,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
) *combinedRuns {
	type projectRow struct {
		project string
		row     runRow
	}
	rows := make([]projectRow, 0)
	for _, row := range sel.activeRowsFor(ownerProject, &runScope{kind: "session", session: session}) {
		rows = append(rows, projectRow{project: ownerProject, row: row})
	}
	for _, ref := range refs {
		if ref.project == ownerProject {
			continue
		}
		info, ok := sel.runState[hubRunStateKey(ref)]
		if !ok || info.startID == 0 || info.finishID != 0 {
			continue
		}
		row, ok := sel.runRows[info.startID]
		if !ok {
			continue
		}
		rows = append(rows, projectRow{project: ref.project, row: row})
	}
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].row.ID > rows[j].row.ID })
	activeRuns := make([]HubActiveRunSummary, 0, len(rows))
	for _, entry := range rows {
		runID, startedAt, kind, runtime, target := activeRunFields(entry.row)
		summary := HubActiveRunSummary{
			RunID: runID, Role: entry.row.Role, Kind: kind, Runtime: runtime, Target: target, StartedAt: startedAt,
		}
		if entry.project != ownerProject {
			summary.DestinationProject = entry.project
		}
		activeRuns = append(activeRuns, summary)
	}
	var activeRun *HubActiveRun
	if len(rows) > 0 {
		newest := rows[0]
		runID, startedAt, kind, runtime, target := activeRunFields(newest.row)
		activeRun = &HubActiveRun{
			RunID: runID, StartedAt: startedAt, Kind: kind, Runtime: runtime, Target: target,
			Count: len(rows), LastStep: activeRunLastStep(childLogTail, newest.row, kind, runID),
		}
		if newest.project != ownerProject {
			activeRun.DestinationProject = newest.project
		}
	}
	maxStartID := int64(0)
	if stats, ok := sel.sessionStats[hubSessionKey{project: ownerProject, key: session}]; ok {
		maxStartID = stats.MaxStartID
	}
	for _, ref := range refs {
		if ref.project == ownerProject {
			continue
		}
		if info, ok := sel.runState[hubRunStateKey(ref)]; ok && info.startID > maxStartID {
			maxStartID = info.startID
		}
	}
	type destination struct {
		project string
		callers []string
	}
	destinations := []destination{{project: ownerProject}}
	seenDest := make(map[string]struct{})
	for _, ref := range refs {
		if ref.project == ownerProject {
			continue
		}
		if _, ok := seenDest[ref.project]; ok {
			continue
		}
		seenDest[ref.project] = struct{}{}
		destinations = append(destinations, destination{project: ref.project, callers: callers})
	}
	var best *hubLastRunCandidate
	bestProject := ""
	for _, dest := range destinations {
		var candidate *hubLastRunCandidate
		if dest.project == ownerProject {
			if stats, ok := sel.sessionStats[hubSessionKey{project: ownerProject, key: session}]; ok {
				candidate = stats.LatestFinish
			}
		} else if len(dest.callers) == 0 {
			for key, entry := range sel.completedByKey {
				if key.project != dest.project || key.session != session {
					continue
				}
				if candidate == nil || entry.FinishID > candidate.FinishID {
					candidate = candidateFromBinding(entry)
				}
			}
		} else {
			for _, caller := range dest.callers {
				entry, ok := sel.completedByKey[hubCompletedKey{project: dest.project, session: session, caller: caller}]
				if !ok {
					continue
				}
				if candidate == nil || entry.FinishID > candidate.FinishID {
					candidate = candidateFromBinding(entry)
				}
			}
		}
		if candidate == nil || candidate.FinishID <= maxStartID {
			continue
		}
		if best == nil || candidate.FinishID > best.FinishID {
			best = candidate
			bestProject = dest.project
		}
	}
	var lastRun *HubLastRun
	if best != nil {
		lastRun = projectLastRunCandidate(best, bestProject, relToRepos, &ownerProject)
	}
	return &combinedRuns{ActiveRun: activeRun, ActiveRuns: activeRuns, LastRun: lastRun}
}
