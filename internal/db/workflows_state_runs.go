package db

import (
	"context"
	"database/sql"
	"errors"

	"github.com/rafachavantes/jax-os/internal/core"
)

type workflowRunStateRow struct {
	Project        string
	RunID          string
	FirstStartID   sql.NullInt64
	LatestStartID  sql.NullInt64
	LatestFinishID sql.NullInt64
	FirstStartTS   sql.NullString
	LatestFinishTS sql.NullString
	Role           sql.NullString
	Caller         sql.NullString
	HarnessSession sql.NullString
	Kind           sql.NullString
	Branch         sql.NullString
	Status         sql.NullString
	Outcome        string
}

const workflowRunStateColumns = "project, run_id, first_start_id, latest_start_id, latest_finish_id, first_start_ts, latest_finish_ts, role, caller, harness_session, kind, branch, status, outcome"

func scanWorkflowRunStateRow(scanner interface{ Scan(...any) error }) (*workflowRunStateRow, error) {
	var row workflowRunStateRow
	err := scanner.Scan(
		&row.Project, &row.RunID, &row.FirstStartID, &row.LatestStartID, &row.LatestFinishID,
		&row.FirstStartTS, &row.LatestFinishTS, &row.Role, &row.Caller, &row.HarnessSession,
		&row.Kind, &row.Branch, &row.Status, &row.Outcome,
	)
	if err != nil {
		return nil, err
	}
	return &row, nil
}

func queryWorkflowRunStateRowTx(ctx context.Context, tx *Tx, project, runID string) (*workflowRunStateRow, error) {
	row, err := scanWorkflowRunStateRow(tx.QueryRowContext(ctx,
		"SELECT "+workflowRunStateColumns+" FROM workflow_run_state WHERE project = ? AND run_id = ?",
		project, runID))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return row, nil
}

func storeWorkflowRunStateRowTx(ctx context.Context, tx *Tx, state *workflowRunStateRow) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO workflow_run_state (`+workflowRunStateColumns+`)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT(project, run_id) DO UPDATE SET
		   first_start_id = excluded.first_start_id,
		   latest_start_id = excluded.latest_start_id,
		   latest_finish_id = excluded.latest_finish_id,
		   first_start_ts = excluded.first_start_ts,
		   latest_finish_ts = excluded.latest_finish_ts,
		   role = excluded.role,
		   caller = excluded.caller,
		   harness_session = excluded.harness_session,
		   kind = excluded.kind,
		   branch = excluded.branch,
		   status = excluded.status,
		   outcome = excluded.outcome`,
		state.Project, state.RunID, state.FirstStartID, state.LatestStartID, state.LatestFinishID,
		state.FirstStartTS, state.LatestFinishTS, state.Role, state.Caller, state.HarnessSession,
		state.Kind, state.Branch, state.Status, state.Outcome)
	return err
}

func writeWorkflowRunStateTx(ctx context.Context, tx *Tx, project, runID string, state *workflowRunStateRow) error {
	existing, err := queryWorkflowRunStateRowTx(ctx, tx, project, runID)
	if err != nil {
		return err
	}
	if state == nil {
		if existing == nil {
			return nil
		}
		_, err = tx.ExecContext(ctx, "DELETE FROM workflow_run_state WHERE project = ? AND run_id = ?", project, runID)
		return err
	}
	if existing != nil && *existing == *state {
		return nil
	}
	return storeWorkflowRunStateRowTx(ctx, tx, state)
}

type workflowRunLifecycleEvent struct {
	ID             int64
	Ts             string
	Type           string
	Role           string
	Emitter        string
	HarnessSession sql.NullString
	Payload        map[string]any
}

func runLifecycleFields(role, payload sql.NullString) (string, map[string]any) {
	roleText := ""
	if role.Valid {
		roleText = role.String
	}
	parsed := map[string]any{}
	if payload.Valid {
		parsed = parseStoredPayload(payload.String)
	}
	return roleText, parsed
}

func loadWorkflowRunLifecycleRowsTx(ctx context.Context, tx *Tx, project, runID string) ([]workflowRunLifecycleEvent, error) {
	rows, err := tx.QueryContext(ctx,
		`SELECT id, ts, role, type, emitter, harness_session, payload
		 FROM workflow_events
		 WHERE project = ? AND run_id = ? AND type IN ('run-started', 'run-finished')
		 ORDER BY id`, project, runID)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	events := make([]workflowRunLifecycleEvent, 0)
	for rows.Next() {
		var event workflowRunLifecycleEvent
		var role, payload sql.NullString
		if err := rows.Scan(&event.ID, &event.Ts, &role, &event.Type, &event.Emitter, &event.HarnessSession, &payload); err != nil {
			return nil, err
		}
		event.Role, event.Payload = runLifecycleFields(role, payload)
		events = append(events, event)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return events, nil
}

func qualifyingRunRole(role string) bool { return role == "builder" || role == "reviewer" }

func deriveWorkflowRunState(project, runID string, events []workflowRunLifecycleEvent) *workflowRunStateRow {
	var firstStartID, latestStart, latestFinish *workflowRunLifecycleEvent
	var firstValidStart, latestValidFinish *workflowRunLifecycleEvent
	for i := range events {
		event := &events[i]
		switch event.Type {
		case "run-started":
			if event.Emitter == "jaxos" || !qualifyingRunRole(event.Role) {
				continue
			}
			if firstStartID == nil || event.ID < firstStartID.ID {
				firstStartID = event
			}
			if latestStart == nil || event.ID > latestStart.ID {
				latestStart = event
			}
			if _, ok := ParseWorkflowTs(event.Ts); ok {
				if firstValidStart == nil || event.ID < firstValidStart.ID {
					firstValidStart = event
				}
			}
		case "run-finished":
			if !qualifyingRunRole(event.Role) {
				continue
			}
			if latestFinish == nil || event.ID > latestFinish.ID {
				latestFinish = event
			}
			if _, ok := ParseWorkflowTs(event.Ts); ok {
				if latestValidFinish == nil || event.ID > latestValidFinish.ID {
					latestValidFinish = event
				}
			}
		}
	}
	if latestStart == nil && latestFinish == nil {
		return nil
	}
	state := &workflowRunStateRow{Project: project, RunID: runID, Outcome: "open"}
	if firstStartID != nil {
		state.FirstStartID = sql.NullInt64{Int64: firstStartID.ID, Valid: true}
	}
	if latestStart != nil {
		state.LatestStartID = sql.NullInt64{Int64: latestStart.ID, Valid: true}
		state.Role = sql.NullString{String: latestStart.Role, Valid: true}
		if caller, ok := latestStart.Payload["caller"].(string); ok && caller != "" {
			state.Caller = sql.NullString{String: caller, Valid: true}
		}
		state.HarnessSession = latestStart.HarnessSession
		if !state.HarnessSession.Valid {
			if callerSession, ok := latestStart.Payload["caller_session"].(string); ok && callerSession != "" {
				state.HarnessSession = sql.NullString{String: callerSession, Valid: true}
			}
		}
		if kind, ok := latestStart.Payload["kind"].(string); ok && containsValue(core.RunKinds, kind) {
			state.Kind = sql.NullString{String: kind, Valid: true}
			if kind == "build" && latestStart.Role == "builder" {
				if target, ok := latestStart.Payload["target"].(string); ok && target != "" {
					state.Branch = sql.NullString{String: target, Valid: true}
				}
			}
		}
	}
	if latestFinish != nil {
		state.LatestFinishID = sql.NullInt64{Int64: latestFinish.ID, Valid: true}
		if latestStart == nil {
			state.Role = sql.NullString{String: latestFinish.Role, Valid: true}
		}
	}
	if firstValidStart != nil {
		state.FirstStartTS = sql.NullString{String: firstValidStart.Ts, Valid: true}
	}
	if latestValidFinish != nil {
		state.LatestFinishTS = sql.NullString{String: latestValidFinish.Ts, Valid: true}
	}
	terminal := latestFinish != nil && (latestStart == nil || latestFinish.ID > latestStart.ID)
	if terminal {
		payload := latestFinish.Payload
		if payload == nil {
			payload = map[string]any{}
		}
		resolved := deriveWorkflowRunResult(state.Role.String, payload)
		state.Status = sql.NullString{String: resolved.ContractStatus, Valid: true}
		state.Outcome = resolved.Outcome
	}
	return state
}

func refreshWorkflowRunStateTx(ctx context.Context, tx *Tx, project, runID string) error {
	events, err := loadWorkflowRunLifecycleRowsTx(ctx, tx, project, runID)
	if err != nil {
		return err
	}
	return writeWorkflowRunStateTx(ctx, tx, project, runID, deriveWorkflowRunState(project, runID, events))
}

func loadRebuiltWorkflowRunStatesTx(ctx context.Context, tx *Tx) ([]*workflowRunStateRow, error) {
	rows, err := tx.QueryContext(ctx,
		`SELECT id, ts, run_id, project, role, type, emitter, harness_session, payload
		 FROM workflow_events
		 WHERE run_id IS NOT NULL AND type IN ('run-started', 'run-finished')
		 ORDER BY project, run_id, id`)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	type group struct {
		project string
		runID   string
		events  []workflowRunLifecycleEvent
	}
	groups := make([]*group, 0)
	var current *group
	for rows.Next() {
		var event workflowRunLifecycleEvent
		var runID, role, payload sql.NullString
		var project string
		if err := rows.Scan(&event.ID, &event.Ts, &runID, &project, &role, &event.Type, &event.Emitter, &event.HarnessSession, &payload); err != nil {
			return nil, err
		}
		event.Role, event.Payload = runLifecycleFields(role, payload)
		if current == nil || current.project != project || current.runID != runID.String {
			current = &group{project: project, runID: runID.String}
			groups = append(groups, current)
		}
		current.events = append(current.events, event)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	states := make([]*workflowRunStateRow, 0, len(groups))
	for _, entry := range groups {
		if state := deriveWorkflowRunState(entry.project, entry.runID, entry.events); state != nil {
			states = append(states, state)
		}
	}
	return states, nil
}

func rebuildWorkflowRunStateTx(ctx context.Context, tx *Tx) (int, error) {
	states, err := loadRebuiltWorkflowRunStatesTx(ctx, tx)
	if err != nil {
		return 0, err
	}
	if _, err := tx.ExecContext(ctx, "DELETE FROM workflow_run_state"); err != nil {
		return 0, err
	}
	for _, state := range states {
		if err := storeWorkflowRunStateRowTx(ctx, tx, state); err != nil {
			return 0, err
		}
	}
	return len(states), nil
}
