package db

import (
	"context"
	"database/sql"
	"errors"
	"sort"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func currentProjectOfPaneKey(ctx context.Context, reader *DbReader, key string) (*string, error) {
	var sessionProject, registeredAt string
	sessionErr := queryRowScan(ctx, reader,
		"SELECT project, registered_at FROM workflow_sessions WHERE pane_key = ?", []any{key}, &sessionProject, &registeredAt)
	var eventProject, eventTs string
	eventErr := queryRowScan(ctx, reader,
		`SELECT project, ts FROM workflow_events WHERE pane_key = ? AND `+paneAgentFilter+` ORDER BY id DESC LIMIT 1`,
		[]any{key}, &eventProject, &eventTs)
	if sessionErr != nil && !errors.Is(sessionErr, sql.ErrNoRows) {
		return nil, sessionErr
	}
	if eventErr != nil && !errors.Is(eventErr, sql.ErrNoRows) {
		return nil, eventErr
	}
	if sessionErr == nil && eventErr == nil {
		if eventTs > registeredAt {
			return &eventProject, nil
		}
		return &sessionProject, nil
	}
	if sessionErr == nil {
		return &sessionProject, nil
	}
	if eventErr == nil {
		return &eventProject, nil
	}
	return nil, nil
}

func currentProjectByPaneKey(ctx context.Context, reader *DbReader, live LiveSnapshot) (map[string]string, error) {
	result := make(map[string]string)
	if live.Incarnation == nil || len(live.PaneIDs) == 0 {
		return result, nil
	}
	panes := make([]string, 0, len(live.PaneIDs))
	for pane := range live.PaneIDs {
		panes = append(panes, pane)
	}
	sort.Strings(panes)
	for _, pane := range panes {
		key := core.PaneKey(pane, *live.Incarnation)
		project, err := currentProjectOfPaneKey(ctx, reader, key)
		if err != nil {
			return nil, err
		}
		if project != nil {
			result[key] = *project
		}
	}
	return result, nil
}

func hubMembership(ctx context.Context, reader *DbReader, byKey map[string]string, nowMs int64) ([]string, bool, error) {
	keys := make([]string, 0, len(byKey))
	for key := range byKey {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	liveProjects := make(map[string]struct{})
	liveOrder := make([]string, 0)
	for _, key := range keys {
		project := byKey[key]
		if _, seen := liveProjects[project]; seen {
			continue
		}
		liveProjects[project] = struct{}{}
		liveOrder = append(liveOrder, project)
	}
	windowStart := core.FormatTS(time.UnixMilli(nowMs - HubWindowMs))
	type historicalRow struct{ project, newest string }
	historicalAll := make([]historicalRow, 0)
	err := queryRows(ctx, reader,
		`SELECT project, MAX(ts) AS newest FROM workflow_events
		 WHERE emitter != 'jaxos' AND ts > ? GROUP BY project ORDER BY newest DESC`,
		[]any{windowStart}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row historicalRow
				if err := rows.Scan(&row.project, &row.newest); err != nil {
					return err
				}
				historicalAll = append(historicalAll, row)
			}
			return nil
		})
	if err != nil {
		return nil, false, err
	}
	historical := make([]string, 0)
	for _, row := range historicalAll {
		if _, live := liveProjects[row.project]; !live {
			historical = append(historical, row.project)
		}
	}
	truncated := len(historical) > HistoricalCap
	if len(historical) > HistoricalCap {
		historical = historical[:HistoricalCap]
	}
	projects := append([]string{}, liveOrder...)
	projects = append(projects, historical...)
	return projects, truncated, nil
}

// --- scoped event queries ----------------------------------------------------

type runScope struct {
	kind         string
	session      string
	openSessions []string
	boundOwners  []boundOwner
}

type boundOwner struct {
	session string
	callers []string
}

func runScopeClause(scope *runScope, sessionExpr string) (string, []any) {
	if scope == nil {
		return "", nil
	}
	if scope.kind == "session" {
		return " AND " + sessionExpr + " = ?", []any{scope.session}
	}
	if len(scope.openSessions) == 0 {
		return "", nil
	}
	marks := make([]string, len(scope.openSessions))
	params := make([]any, len(scope.openSessions))
	for i, session := range scope.openSessions {
		marks[i] = "?"
		params[i] = session
	}
	return " AND (" + sessionExpr + " IS NULL OR " + sessionExpr + " NOT IN (" + strings.Join(marks, ", ") + "))", params
}

func boundRunPredicate(sessionExpr, payloadExpr string, owners []boundOwner) (string, []any) {
	if len(owners) == 0 {
		return "", nil
	}
	parts := make([]string, 0, len(owners))
	params := make([]any, 0)
	for _, owner := range owners {
		marks := make([]string, len(owner.callers))
		for i := range owner.callers {
			marks[i] = "?"
		}
		parts = append(parts, "(COALESCE("+sessionExpr+", '') = ? AND COALESCE(json_extract("+payloadExpr+", '$.caller'), '') IN ("+strings.Join(marks, ", ")+"))")
		params = append(params, owner.session)
		for _, caller := range owner.callers {
			params = append(params, caller)
		}
	}
	return "(" + strings.Join(parts, " OR ") + ")", params
}

func notBoundClause(sessionExpr, payloadExpr string, owners []boundOwner) (string, []any) {
	query, params := boundRunPredicate(sessionExpr, payloadExpr, owners)
	if query == "" {
		return "", nil
	}
	return " AND NOT " + query, params
}

func ownedRunIDsSQL(project string, scope *runScope) (string, []any) {
	clause, clauseParams := runScopeClause(scope, "harness_session")
	boundSQL := ""
	var boundParams []any
	if scope.kind == "unlinked" {
		boundSQL, boundParams = notBoundClause("harness_session", "payload", scope.boundOwners)
	}
	query := `SELECT run_id FROM (SELECT run_id, harness_session, payload, MAX(id) FROM workflow_events
		WHERE project = ? AND type = 'run-started' AND emitter != 'jaxos' AND run_id IS NOT NULL
		GROUP BY run_id) WHERE 1=1` + clause + boundSQL
	params := []any{project}
	params = append(params, clauseParams...)
	params = append(params, boundParams...)
	return query, params
}

func scopedEventClause(project string, scope *runScope, alias string) (string, []any) {
	if scope == nil {
		return "", nil
	}
	runsSQL, runsParams := ownedRunIDsSQL(project, scope)
	if scope.kind == "unlinked" {
		return " AND " + alias + "run_id IS NOT NULL AND " + alias + "run_id IN (" + runsSQL + ")", runsParams
	}
	sessionEvents := "SELECT id FROM workflow_events WHERE project = ? AND harness_session = ?"
	return " AND ((" + alias + "harness_session = ? AND " + alias + "run_id IS NULL)" +
			" OR (" + alias + "run_id IS NOT NULL AND " + alias + "run_id IN (" + runsSQL + "))" +
			" OR (" + alias + "emitter = 'jaxos' AND " + alias + "harness_session IS NULL AND (" +
			"json_extract(" + alias + "payload, '$.question_event_id') IN (" + sessionEvents + ")" +
			" OR json_extract(" + alias + "payload, '$.reference_event_id') IN (" + sessionEvents + "))))",
		append([]any{scope.session}, append(runsParams, project, scope.session, project, scope.session)...)
}

func getProjectTimeline(ctx context.Context, reader *DbReader, project string, scope *runScope) ([]HubTimelineEvent, error) {
	ownSQL, ownParams := scopedEventClause(project, scope, "e.")
	params := append([]any{project}, ownParams...)
	events := make([]HubTimelineEvent, 0)
	err := queryRows(ctx, reader,
		`SELECT e.id, e.ts, e.type, e.pane, e.role, e.emitter, e.payload
		 FROM workflow_events e WHERE e.project = ? AND e.type NOT IN (`+hookTelemetrySQL+`) AND e.type <> '`+launchRecordType+`'`+ownSQL+`
		 ORDER BY e.id DESC LIMIT ?`,
		append(params, timelineLimit), func(rows *sql.Rows) error {
			for rows.Next() {
				var event HubTimelineEvent
				var pane, role, payload sql.NullString
				if err := rows.Scan(&event.ID, &event.Ts, &event.Type, &pane, &role, &event.Emitter, &payload); err != nil {
					return err
				}
				if pane.Valid {
					v := pane.String
					event.Pane = &v
				}
				if role.Valid {
					v := role.String
					event.Role = &v
				}
				if payload.Valid {
					event.Payload = core.ProjectPayload(event.Type, parseStoredPayload(payload.String))
				}
				events = append(events, event)
			}
			return nil
		})
	return events, err
}

// heartbeatFromRows folds indexed rows into 60 one-minute buckets.
func heartbeatFromRows(rows map[string]int, nowMs int64) []int {
	out := make([]int, 0, heartbeatBuckets)
	for i := heartbeatBuckets - 1; i >= 0; i-- {
		minute := core.FormatTS(time.UnixMilli(nowMs - int64(i)*60_000))[:16]
		out = append(out, rows[minute])
	}
	return out
}

func heartbeatFor(ctx context.Context, reader *DbReader, project string, nowMs int64, scope *runScope) ([]int, error) {
	oldestMinute := core.FormatTS(time.UnixMilli(nowMs - 59*60_000))[:16]
	windowStart := oldestMinute + ":00.000Z"
	ownSQL, ownParams := scopedEventClause(project, scope, "e.")
	params := append([]any{project, windowStart}, ownParams...)
	buckets := make(map[string]int)
	err := queryRows(ctx, reader,
		`SELECT strftime('%Y-%m-%dT%H:%M', e.ts) AS minute, COUNT(*) AS n
		 FROM workflow_events e WHERE e.project = ? AND e.ts >= ? AND e.emitter != 'jaxos'`+ownSQL+`
		 GROUP BY minute`, params, func(rows *sql.Rows) error {
			for rows.Next() {
				var minute string
				var count int
				if err := rows.Scan(&minute, &count); err != nil {
					return err
				}
				buckets[minute] = count
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return heartbeatFromRows(buckets, nowMs), nil
}

func lastActionFor(ctx context.Context, reader *DbReader, project string, nowMs int64, scope *runScope) (*LastAction, error) {
	cutoff := core.FormatTS(time.UnixMilli(nowMs - LastActionWindow))
	ownSQL, ownParams := scopedEventClause(project, scope, "e.")
	params := append([]any{project, cutoff}, ownParams...)
	var ts string
	var tool sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT e.ts, json_extract(e.payload, '$.tool') FROM workflow_events e
		 WHERE e.project = ? AND e.type = 'tool-used' AND e.ts >= ?`+ownSQL+`
		 ORDER BY e.ts DESC, e.id DESC LIMIT 1`, params, &ts, &tool)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !tool.Valid || tool.String == "" {
		return nil, nil
	}
	return &LastAction{Tool: tool.String, Ts: ts}, nil
}

func openSubagentCountFor(ctx context.Context, reader *DbReader, project string, scopeSQL string, scopeParams []any, nowMs int64) (int, error) {
	query := `SELECT s.ts, json_extract(s.payload, '$.agent_id') AS agentId FROM workflow_events s
		WHERE s.project = ? AND ` + scopeSQL + ` AND s.type = 'subagent-started'
		AND json_extract(s.payload, '$.agent_id') IS NOT NULL
		AND NOT EXISTS (
			SELECT 1 FROM workflow_events e WHERE e.project = ? AND ` + scopeSQL + `
			AND e.type = 'subagent-stopped'
			AND json_extract(e.payload, '$.agent_id') = json_extract(s.payload, '$.agent_id')
			AND e.id > s.id)`
	args := []any{project}
	args = append(args, scopeParams...)
	args = append(args, project)
	args = append(args, scopeParams...)
	count := 0
	err := queryRows(ctx, reader, query, args, func(rows *sql.Rows) error {
		for rows.Next() {
			var ts string
			var agentID sql.NullString
			if err := rows.Scan(&ts, &agentID); err != nil {
				return err
			}
			if !agentID.Valid || agentID.String == "" {
				continue
			}
			parsed, ok := ParseWorkflowTs(ts)
			if ok && nowMs-parsed > SubagentOrphanMs {
				continue
			}
			count++
		}
		return nil
	})
	return count, err
}

func countFreshEvents(ctx context.Context, reader *DbReader, project, statusMtime string) (int, error) {
	var count int
	err := queryRowScan(ctx, reader,
		"SELECT COUNT(*) FROM workflow_events WHERE project = ? AND emitter != 'jaxos' AND ts > ?",
		[]any{project, statusMtime}, &count)
	return count, err
}

func newestEventTs(ctx context.Context, reader *DbReader, project string) (*string, error) {
	var ts sql.NullString
	err := queryRowScan(ctx, reader,
		"SELECT MAX(ts) FROM workflow_events WHERE project = ? AND emitter != 'jaxos'", []any{project}, &ts)
	if err != nil || !ts.Valid {
		return nil, err
	}
	return &ts.String, nil
}

// GetHubData assembles the mission hub envelope from one live snapshot.
