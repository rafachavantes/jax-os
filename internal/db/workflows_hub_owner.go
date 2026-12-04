package db

import (
	"context"
	"database/sql"
	"sort"
)

func sessionResultCandidate(ctx context.Context, reader *DbReader, dest, session string, callers []string) (*runRow, error) {
	callerClause := ""
	params := []any{dest, dest, session}
	if callers != nil {
		marks := make([]string, len(callers))
		for i, caller := range callers {
			marks[i] = "?"
			params = append(params, caller)
		}
		callerClause = " AND json_extract(s.payload, '$.caller') IN (" + joinMarks(marks) + ")"
	}
	rows := make([]runRow, 0)
	err := queryRows(ctx, reader,
		`SELECT f.id, f.run_id, f.ts, f.role, f.type, f.emitter, f.harness_session, f.payload FROM workflow_events f
		 JOIN workflow_events s ON s.run_id = f.run_id AND s.type = 'run-started' AND s.emitter != 'jaxos'
		   AND s.type IN ('run-started', 'run-finished')
		 WHERE f.project = ? AND f.type = 'run-finished' AND f.run_id IS NOT NULL
		   AND f.type IN ('run-started', 'run-finished')
		   AND s.id = (SELECT MAX(id) FROM workflow_events
		     WHERE project = ? AND run_id = f.run_id AND type = 'run-started' AND emitter != 'jaxos'
		       AND type IN ('run-started', 'run-finished'))
		   AND s.harness_session = ?`+callerClause+`
		 ORDER BY f.id DESC LIMIT 1`, params, func(qr *sql.Rows) error {
			scanned, err := scanRunRows(qr)
			if err != nil {
				return err
			}
			rows = append(rows, scanned...)
			return nil
		})
	if err != nil || len(rows) == 0 {
		return nil, err
	}
	return &rows[0], nil
}

func joinMarks(marks []string) string {
	out := ""
	for i, mark := range marks {
		if i > 0 {
			out += ", "
		}
		out += mark
	}
	return out
}

func ownerMaxStartID(ctx context.Context, reader *DbReader, ownerProject string, refs []runRef, session string) (int64, error) {
	var local int64
	err := queryRowScan(ctx, reader,
		`SELECT COALESCE(MAX(id), 0) FROM workflow_events
		 WHERE id IN (SELECT MAX(id) FROM workflow_events
		   WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL
		   GROUP BY run_id)
		   AND harness_session = ?`, []any{ownerProject, session}, &local)
	if err != nil {
		return 0, err
	}
	maximum := local
	for _, ref := range refs {
		if ref.project == ownerProject {
			continue
		}
		start, err := latestStartRowFor(ctx, reader, ref.project, ref.runID)
		if err != nil {
			return 0, err
		}
		if start != nil && start.ID > maximum {
			maximum = start.ID
		}
	}
	return maximum, nil
}

type combinedRuns struct {
	ActiveRun  *HubActiveRun
	ActiveRuns []HubActiveRunSummary
	LastRun    *HubLastRun
}

func ownerCombinedRuns(
	ctx context.Context,
	reader *DbReader,
	ownerProject, session string,
	callers []string,
	refs []runRef,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
) (*combinedRuns, error) {
	type projectRow struct {
		project string
		row     runRow
	}
	rows := make([]projectRow, 0)
	active, err := unfinishedRunStartedRows(ctx, reader, ownerProject, &runScope{kind: "session", session: session})
	if err != nil {
		return nil, err
	}
	for _, row := range active {
		rows = append(rows, projectRow{project: ownerProject, row: row})
	}
	for _, ref := range refs {
		if ref.project == ownerProject {
			continue
		}
		start, err := latestStartRowFor(ctx, reader, ref.project, ref.runID)
		if err != nil {
			return nil, err
		}
		if start == nil {
			continue
		}
		finished, err := runHasFinished(ctx, reader, ref.project, ref.runID)
		if err != nil {
			return nil, err
		}
		if !finished {
			rows = append(rows, projectRow{project: ref.project, row: *start})
		}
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
	maxStartID, err := ownerMaxStartID(ctx, reader, ownerProject, refs, session)
	if err != nil {
		return nil, err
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
	var best *projectRow
	for _, dest := range destinations {
		candidate, err := sessionResultCandidate(ctx, reader, dest.project, session, dest.callers)
		if err != nil {
			return nil, err
		}
		if candidate == nil || candidate.ID <= maxStartID {
			continue
		}
		if best == nil || candidate.ID > best.row.ID {
			best = &projectRow{project: dest.project, row: *candidate}
		}
	}
	var lastRun *HubLastRun
	if best != nil {
		lastRun, err = finishedRunProjection(ctx, reader, best.project, best.row, relToRepos, &ownerProject)
		if err != nil {
			return nil, err
		}
	}
	return &combinedRuns{ActiveRun: activeRun, ActiveRuns: activeRuns, LastRun: lastRun}, nil
}
