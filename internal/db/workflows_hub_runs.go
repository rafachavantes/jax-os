package db

import (
	"context"
	"database/sql"
	"errors"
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

func scanRunRows(rows *sql.Rows) ([]runRow, error) {
	out := make([]runRow, 0)
	for rows.Next() {
		var id int64
		var runID, harness sql.NullString
		var ts, role, eventType, emitter string
		var payload sql.NullString
		if err := rows.Scan(&id, &runID, &ts, &role, &eventType, &emitter, &harness, &payload); err != nil {
			return nil, err
		}
		row := runRow{ID: id, Ts: ts, Role: role, Type: eventType, Emitter: emitter}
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
		out = append(out, row)
	}
	return out, rows.Err()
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

func unfinishedRunStartedRows(ctx context.Context, reader *DbReader, project string, scope *runScope) ([]runRow, error) {
	ownSQL, ownParams := runScopeClause(scope, "s.harness_session")
	boundSQL := ""
	var boundParams []any
	if scope != nil && scope.kind == "unlinked" {
		boundSQL, boundParams = notBoundClause("s.harness_session", "s.payload", scope.boundOwners)
	}
	params := []any{project, project}
	params = append(params, ownParams...)
	params = append(params, boundParams...)
	rows := make([]runRow, 0)
	err := queryRows(ctx, reader,
		`SELECT s.id, s.run_id, s.ts, s.role, s.type, s.emitter, s.harness_session, s.payload FROM workflow_events s
		 WHERE s.id IN (SELECT MAX(id) FROM workflow_events
		     WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL GROUP BY run_id)
		   AND s.run_id NOT IN (SELECT run_id FROM workflow_events
		     WHERE project = ? AND type = 'run-finished' AND run_id IS NOT NULL)`+ownSQL+boundSQL+`
		 ORDER BY s.id DESC`, params, func(qr *sql.Rows) error {
			scanned, err := scanRunRows(qr)
			if err != nil {
				return err
			}
			rows = append(rows, scanned...)
			return nil
		})
	if err != nil {
		return nil, err
	}
	return rows, nil
}

func activeRunFor(ctx context.Context, reader *DbReader, project string, childLogTail ChildLogTailFn, scope *runScope) (*HubActiveRun, error) {
	rows, err := unfinishedRunStartedRows(ctx, reader, project, scope)
	if err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, nil
	}
	row := rows[0]
	runID, startedAt, kind, runtime, target := activeRunFields(row)
	return &HubActiveRun{
		RunID: runID, StartedAt: startedAt, Kind: kind, Runtime: runtime, Target: target,
		Count: len(rows), LastStep: activeRunLastStep(childLogTail, row, kind, runID),
	}, nil
}

func activeRunsFor(ctx context.Context, reader *DbReader, project string, scope *runScope) ([]HubActiveRunSummary, error) {
	rows, err := unfinishedRunStartedRows(ctx, reader, project, scope)
	if err != nil {
		return nil, err
	}
	out := make([]HubActiveRunSummary, 0, len(rows))
	for _, row := range rows {
		runID, startedAt, kind, runtime, target := activeRunFields(row)
		out = append(out, HubActiveRunSummary{
			RunID: runID, Role: row.Role, Kind: kind, Runtime: runtime, Target: target, StartedAt: startedAt,
		})
	}
	return out, nil
}

func latestStartRowFor(ctx context.Context, reader *DbReader, project, runID string) (*runRow, error) {
	rows := make([]runRow, 0)
	err := queryRows(ctx, reader,
		`SELECT id, run_id, ts, role, type, emitter, harness_session, payload FROM workflow_events
		 WHERE project = ? AND run_id = ? AND type = 'run-started' AND emitter != 'jaxos'
		 ORDER BY id DESC LIMIT 1`, []any{project, runID}, func(qr *sql.Rows) error {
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

func runHasFinished(ctx context.Context, reader *DbReader, project, runID string) (bool, error) {
	var one int
	err := queryRowScan(ctx, reader,
		"SELECT 1 FROM workflow_events WHERE project = ? AND run_id = ? AND type = 'run-finished' LIMIT 1",
		[]any{project, runID}, &one)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	return err == nil, err
}

func lastRunFor(ctx context.Context, reader *DbReader, project string, relToRepos RelToRepos, scope *runScope) (*HubLastRun, error) {
	foSQL, foParams := runScopeClause(scope, "ls.harness_session")
	loSQL, loParams := runScopeClause(scope, "harness_session")
	var owners []boundOwner
	if scope != nil && scope.kind == "unlinked" {
		owners = scope.boundOwners
	}
	boundSQL, boundParams := boundRunPredicate("harness_session", "payload", owners)
	winEx, winParams := "", []any(nil)
	if boundSQL != "" {
		winEx = " AND NOT " + boundSQL
		winParams = boundParams
	}
	rowEx := ""
	var rowParams []any
	if boundSQL != "" {
		rowEx = " AND (ls.run_id IS NULL OR NOT (ls.run_id IN (SELECT run_id FROM ls WHERE " + boundSQL + ")))"
		rowParams = boundParams
	}
	params := []any{project, project}
	params = append(params, foParams...)
	params = append(params, loParams...)
	params = append(params, winParams...)
	params = append(params, rowParams...)
	rows := make([]runRow, 0)
	err := queryRows(ctx, reader,
		`WITH ls AS MATERIALIZED (SELECT run_id, harness_session, payload, MAX(id) AS id FROM workflow_events
		   WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL GROUP BY run_id)
		 SELECT f.id, f.run_id, f.ts, f.role, f.type, f.emitter, f.harness_session, f.payload FROM workflow_events f
		 LEFT JOIN ls ON ls.run_id = f.run_id
		 WHERE f.project = ? AND f.type = 'run-finished' AND f.run_id IS NOT NULL`+foSQL+`
		   AND f.id > (SELECT COALESCE(MAX(id), 0) FROM ls WHERE 1=1`+loSQL+winEx+`)`+rowEx+`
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
	return finishedRunProjection(ctx, reader, project, rows[0], relToRepos, nil)
}

func sessionStatusFor(ctx context.Context, reader *DbReader, project, session string) (*HubSessionStatus, error) {
	ownedSQL, ownedParams := ownedRunIDsSQL(project, &runScope{kind: "session", session: session})
	var newestPayload sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT payload FROM workflow_events WHERE project = ? AND type = 'run-started' AND run_id IN (`+ownedSQL+`)
		 ORDER BY id DESC LIMIT 1`, append([]any{project}, ownedParams...), &newestPayload)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	sp := map[string]any{}
	if newestPayload.Valid {
		sp = core.ProjectPayload("run-started", parseStoredPayload(newestPayload.String))
	}
	kind, _, target := boundedRunFields(sp)
	var finishedPayload sql.NullString
	err = queryRowScan(ctx, reader,
		`SELECT payload FROM workflow_events WHERE project = ? AND type = 'run-finished' AND run_id IN (`+ownedSQL+`)
		 ORDER BY id DESC LIMIT 1`, append([]any{project}, ownedParams...), &finishedPayload)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return nil, err
	}
	var lastSummary *string
	if err == nil && finishedPayload.Valid {
		if summary, ok := parseStoredPayload(finishedPayload.String)["summary"].(string); ok && summary != "" {
			value := truncateUTF16Units(summary, core.WorkflowLimitSummary)
			lastSummary = &value
		}
	}
	return &HubSessionStatus{LatestKind: kind, LatestTarget: target, LastSummary: lastSummary}, nil
}

func unownedLastRunFor(ctx context.Context, reader *DbReader, project string, relToRepos RelToRepos, openSessions []string, boundOwners []boundOwner) (*HubLastRun, error) {
	var scope *runScope
	if len(boundOwners) > 0 {
		scope = &runScope{kind: "unlinked", openSessions: []string{}, boundOwners: boundOwners}
	}
	last, err := lastRunFor(ctx, reader, project, relToRepos, scope)
	if err != nil || last == nil {
		return nil, err
	}
	var session sql.NullString
	err = queryRowScan(ctx, reader,
		`SELECT harness_session FROM workflow_events WHERE project = ? AND run_id = ? AND type = 'run-started'
		 AND emitter != 'jaxos' ORDER BY id DESC LIMIT 1`, []any{project, last.RunID}, &session)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return nil, err
	}
	owner := ""
	if session.Valid {
		owner = session.String
	}
	if owner == "" {
		return last, nil
	}
	for _, open := range openSessions {
		if open == owner {
			return nil, nil
		}
	}
	return last, nil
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
