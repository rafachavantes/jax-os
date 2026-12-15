package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// FinishAnswer finalizes the claim, its mutation and the question-answered audit row.
func FinishAnswer(ctx context.Context, writer *DbWriter, claim AnswerClaim, ok bool, errMsg *string, now time.Time) error {
	bounded := boundUTF16(errMsg, core.WorkflowLimitError)
	return writer.WriteTx(ctx, func(tx *Tx) error {
		if err := finishMutationTx(ctx, tx, claim.MutationID, ok, bounded, doneOutcome(ok), nil); err != nil {
			return err
		}
		status := "failed"
		if ok {
			status = "done"
		}
		if _, err := tx.ExecContext(ctx,
			"UPDATE workflow_answer_claims SET status = ? WHERE source_event_id = ? AND status = 'injecting'",
			status, claim.QuestionEventID); err != nil {
			return err
		}
		payload := map[string]any{
			"question_event_id": claim.QuestionEventID,
			"tool_use_id":       nil,
			"kind":              claim.Kind,
			"mutation_id":       claim.MutationID,
			"ok":                ok,
		}
		if claim.ToolUseID != nil {
			payload["tool_use_id"] = *claim.ToolUseID
		}
		if bounded != nil {
			payload["error"] = *bounded
		}
		encoded, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery)
			 VALUES (?, NULL, ?, ?, 'question-answered', 'deterministic', 'jaxos', ?, 'local')`,
			FormatTS(now), claim.Project, claim.Role, string(encoded)); err != nil {
			return err
		}
		return applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{SourceEventID: claim.QuestionEventID})
	})
}

// FailAnswerFinalization marks a still-injecting claim as failed.
func FailAnswerFinalization(ctx context.Context, writer *DbWriter, claim AnswerClaim, now time.Time) (bool, error) {
	failed := false
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var status string
		err := tx.QueryRowContext(ctx,
			"SELECT status FROM workflow_answer_claims WHERE source_event_id = ? AND status = 'injecting'",
			claim.QuestionEventID).Scan(&status)
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		message := AnswerFinalizationError
		if err := finishMutationTx(ctx, tx, claim.MutationID, false, &message, "failed", nil); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			"UPDATE workflow_answer_claims SET status = 'failed' WHERE source_event_id = ? AND status = 'injecting'",
			claim.QuestionEventID); err != nil {
			return err
		}
		if err := applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{SourceEventID: claim.QuestionEventID}); err != nil {
			return err
		}
		failed = true
		return nil
	})
	return failed, err
}

func doneOutcome(ok bool) string {
	if ok {
		return "done"
	}
	return "failed"
}

func boundUTF16(value *string, max int) *string {
	if value == nil {
		return nil
	}
	units := 0
	for i, r := range *value {
		width := 1
		if r > 0xFFFF {
			width = 2
		}
		if units+width > max {
			cut := (*value)[:i]
			return &cut
		}
		units += width
	}
	return value
}

func questionShapes(raw any) []core.QuestionShape {
	list, ok := raw.([]any)
	if !ok || len(list) == 0 {
		return nil
	}
	shapes := make([]core.QuestionShape, 0, len(list))
	for _, item := range list {
		obj, _ := item.(map[string]any)
		count := 0
		if options, ok := obj["options"].([]any); ok {
			count = len(options)
		}
		multi, _ := obj["multiSelect"].(bool)
		shapes = append(shapes, core.QuestionShape{MultiSelect: multi, OptionCount: count})
	}
	return shapes
}

func questionOwnsPaneTx(ctx context.Context, tx *Tx, id int64, project, pane, incarnation string, harnessSession *string) (bool, error) {
	if harnessSession == nil {
		return true, nil
	}
	key := core.PaneKey(pane, incarnation)
	var newest sql.NullString
	err := tx.QueryRowContext(ctx,
		"SELECT harness_session FROM workflow_events WHERE pane_key = ? AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&newest)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !newest.Valid || newest.String != *harnessSession {
		return false, nil
	}
	current, err := currentProjectOfPaneKeyTx(ctx, tx, key)
	if err != nil {
		return false, err
	}
	return current != nil && *current == project, nil
}

func currentProjectOfPaneKeyTx(ctx context.Context, tx *Tx, key string) (*string, error) {
	var sessionProject sql.NullString
	var registeredAt sql.NullString
	err := tx.QueryRowContext(ctx,
		"SELECT project, registered_at FROM workflow_sessions WHERE pane_key = ?", key).Scan(&sessionProject, &registeredAt)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return nil, err
	}
	var eventProject sql.NullString
	var eventTs sql.NullString
	eventErr := tx.QueryRowContext(ctx,
		"SELECT project, ts FROM workflow_events WHERE pane_key = ? AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&eventProject, &eventTs)
	if eventErr != nil && !errors.Is(eventErr, sql.ErrNoRows) {
		return nil, eventErr
	}
	if sessionProject.Valid && eventProject.Valid {
		if eventTs.String > registeredAt.String {
			v := eventProject.String
			return &v, nil
		}
		v := sessionProject.String
		return &v, nil
	}
	if sessionProject.Valid {
		v := sessionProject.String
		return &v, nil
	}
	if eventProject.Valid {
		v := eventProject.String
		return &v, nil
	}
	return nil, nil
}
