package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
)

type workflowStateUpgradeError struct {
	category string
	id       int64
}

func (e *workflowStateUpgradeError) Error() string {
	return fmt.Sprintf("workflow state upgrade refused: %s event %d", e.category, e.id)
}

func retainedWorkflowStateEvidence(eventType, emitter string) bool {
	if isPrunableTelemetry(eventType) {
		return false
	}
	switch eventType {
	case "run-started", "run-finished", "question-answered":
		return true
	}
	return isPaneAgentEmitter(emitter) || isCodexSessionEmitter(emitter)
}

// validateWorkflowStateUpgradeTx is upgrade-only. Ordinary writes and the
// offline repair command never run these legacy refusal checks.
func validateWorkflowStateUpgradeTx(ctx context.Context, tx *Tx) error {
	rows, err := tx.QueryContext(ctx,
		"SELECT id, run_id, project, role, type, emitter, payload FROM workflow_events ORDER BY id")
	if err != nil {
		return err
	}
	defer func() { _ = rows.Close() }()
	type lifecycle struct {
		project    string
		startRole  string
		finishRole string
		hasStart   bool
		hasFinish  bool
	}
	byRun := make(map[string]*lifecycle)
	for rows.Next() {
		var id int64
		var runID, role, payload sql.NullString
		var project, eventType, emitter string
		if err := rows.Scan(&id, &runID, &project, &role, &eventType, &emitter, &payload); err != nil {
			return err
		}
		if payload.Valid && retainedWorkflowStateEvidence(eventType, emitter) && !json.Valid([]byte(payload.String)) {
			return &workflowStateUpgradeError{category: "invalid-json", id: id}
		}
		if !runID.Valid || (eventType != "run-started" && eventType != "run-finished") {
			continue
		}
		state := byRun[runID.String]
		if state == nil {
			state = &lifecycle{project: project}
			byRun[runID.String] = state
		} else if state.project != project {
			return &workflowStateUpgradeError{category: "project-conflict", id: id}
		}
		roleText := ""
		if role.Valid {
			roleText = role.String
		}
		if eventType == "run-started" {
			if state.hasStart {
				return &workflowStateUpgradeError{category: "duplicate-start", id: id}
			}
			if state.hasFinish {
				return &workflowStateUpgradeError{category: "start-after-finish", id: id}
			}
			state.hasStart = true
			state.startRole = roleText
			continue
		}
		if state.hasFinish {
			return &workflowStateUpgradeError{category: "duplicate-finish", id: id}
		}
		state.hasFinish = true
		state.finishRole = roleText
		if state.hasStart && state.startRole != "" && roleText != "" && state.startRole != roleText {
			return &workflowStateUpgradeError{category: "role-conflict", id: id}
		}
	}
	return rows.Err()
}

func rebuildWorkflowStateTx(ctx context.Context, tx *Tx) (RebuildWorkflowCounts, error) {
	runs, err := rebuildWorkflowRunStateTx(ctx, tx)
	if err != nil {
		return RebuildWorkflowCounts{}, err
	}
	sessions, err := rebuildWorkflowSessionStateTx(ctx, tx)
	if err != nil {
		return RebuildWorkflowCounts{}, err
	}
	return RebuildWorkflowCounts{Runs: runs, Sessions: sessions}, nil
}

type workflowStateChange struct {
	EventID                 int64
	EventType               string
	Project                 string
	RunID                   *string
	Payload                 map[string]any
	EventEdited             bool
	SourceEventID           int64
	RegistrationPane        *string
	RegistrationIncarnation *string
	OldRegistrationProject  *string
}

func int64Value(value any) (int64, bool) {
	switch raw := value.(type) {
	case float64:
		if raw != float64(int64(raw)) {
			return 0, false
		}
		return int64(raw), true
	case int64:
		return raw, true
	case int:
		return int64(raw), true
	case json.Number:
		parsed, err := raw.Int64()
		return parsed, err == nil
	}
	return 0, false
}

// applyWorkflowStateChangeTx is the single transaction-scoped entry point for
// updating current state after event inserts, edits, claims and registrations.
func applyWorkflowStateChangeTx(ctx context.Context, tx *Tx, change workflowStateChange) error {
	if change.EventID > 0 {
		if (change.EventType == "run-started" || change.EventType == "run-finished") && change.RunID != nil {
			if err := refreshWorkflowRunStateTx(ctx, tx, change.Project, *change.RunID); err != nil {
				return err
			}
		}
		if change.EventType == "question-answered" {
			if sourceID, ok := int64Value(change.Payload["question_event_id"]); ok && sourceID > 0 {
				if err := updateWorkflowSessionStateForSourceTx(ctx, tx, sourceID); err != nil {
					return err
				}
			}
		} else if !isPrunableTelemetry(change.EventType) {
			if err := updateWorkflowSessionStateForEventTx(ctx, tx, change.EventID, change.EventEdited); err != nil {
				return err
			}
		}
	}
	if change.SourceEventID > 0 {
		if err := updateWorkflowSessionStateForSourceTx(ctx, tx, change.SourceEventID); err != nil {
			return err
		}
	}
	if change.RegistrationPane != nil && change.RegistrationIncarnation != nil {
		if err := refreshWorkflowSessionRegistrationTx(ctx, tx, *change.RegistrationPane, *change.RegistrationIncarnation, change.OldRegistrationProject); err != nil {
			return err
		}
	}
	return nil
}
