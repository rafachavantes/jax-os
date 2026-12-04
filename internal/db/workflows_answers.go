package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const AnswerFinalizationError = "answer finalization failed"

type AnswerClaim struct {
	QuestionEventID int64
	ToolUseID       *string
	Kind            string
	Project         string
	Pane            *string
	TmuxIncarnation *string
	Emitter         string
	HarnessSession  *string
	Role            string
	MutationID      int64
	QuestionShapes  []core.QuestionShape
	Answers         []core.QuestionAnswer
	Text            *string
}

type ClaimOutcome struct {
	OK     bool
	Claim  AnswerClaim
	Reason string
}

func rejectedClaim(reason string) ClaimOutcome { return ClaimOutcome{Reason: reason} }

// GetWorkflowEventType returns the stored type for one event id.
func GetWorkflowEventType(ctx context.Context, reader *DbReader, id int64) (string, bool, error) {
	var eventType string
	found := false
	err := reader.query(ctx, func(conn *sql.Conn) error {
		err := conn.QueryRowContext(ctx, "SELECT type FROM workflow_events WHERE id = ?", id).Scan(&eventType)
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		found = true
		return nil
	})
	return eventType, found, err
}

// ClaimStructuredAnswer atomically claims a pane question for tmux injection.
func ClaimStructuredAnswer(ctx context.Context, writer *DbWriter, req core.AnswerRequest, now time.Time) (ClaimOutcome, error) {
	outcome := rejectedClaim("not-pending")
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var row struct {
			ID             int64
			Project        string
			Role           string
			Payload        sql.NullString
			Pane           sql.NullString
			Incarnation    sql.NullString
			HarnessSession sql.NullString
			Emitter        string
		}
		err := tx.QueryRowContext(ctx,
			"SELECT id, project, role, payload, pane, tmux_incarnation, harness_session, emitter FROM workflow_events WHERE id = ? AND type = 'question'",
			req.QuestionEventID).Scan(&row.ID, &row.Project, &row.Role, &row.Payload, &row.Pane, &row.Incarnation, &row.HarnessSession, &row.Emitter)
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		if !row.Pane.Valid || !row.Incarnation.Valid || row.Pane.String == "" || row.Incarnation.String == "" {
			outcome = rejectedClaim("invalid-target")
			return nil
		}
		pane, incarnation := row.Pane.String, row.Incarnation.String
		project := row.Project
		var harness *string
		if row.HarnessSession.Valid {
			v := row.HarnessSession.String
			harness = &v
		}
		owns, err := questionOwnsPaneTx(ctx, tx, row.ID, project, pane, incarnation, harness)
		if err != nil {
			return err
		}
		if !owns {
			outcome = rejectedClaim("invalid-target")
			return nil
		}
		key := core.PaneKey(pane, incarnation)
		payload := parseStoredPayload(row.Payload.String)
		toolUseID, _ := payload["tool_use_id"].(string)
		if toolUseID == "" {
			return nil
		}
		var resolved int
		err = tx.QueryRowContext(ctx,
			`SELECT 1 FROM workflow_events
			 WHERE type = 'question-resolved' AND pane_key = ? AND json_extract(payload, '$.tool_use_id') = ?`, key, toolUseID).Scan(&resolved)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			return nil
		}
		var existing int
		err = tx.QueryRowContext(ctx, "SELECT 1 FROM workflow_answer_claims WHERE source_event_id = ?", row.ID).Scan(&existing)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			return nil
		}
		var laterStop int
		err = tx.QueryRowContext(ctx,
			"SELECT 1 FROM workflow_events WHERE type = 'turn-stopped' AND pane_key = ? AND "+paneAgentFilter+" AND id > ?", key, row.ID).Scan(&laterStop)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			return nil
		}
		var injecting int
		err = tx.QueryRowContext(ctx,
			`SELECT 1 FROM workflow_answer_claims c
			 JOIN workflow_events q ON q.id = c.source_event_id
			 WHERE q.pane_key = ? AND c.status = 'injecting'`, key).Scan(&injecting)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			return nil
		}
		shapes := questionShapes(payload["questions"])
		if shapes == nil {
			outcome = rejectedClaim("invalid-answer")
			return nil
		}
		answers, parseErr := core.ParseIndexedReply(req.Reply, shapes)
		if parseErr != nil {
			outcome = rejectedClaim("invalid-answer")
			return nil
		}
		mutationID, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "workflow-answer", "project": project, "target": pane,
			"question_event_id": row.ID, "tool_use_id": toolUseID,
			"answer_count": len(answers), "outcome": "pending",
		}, now)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, mutation_id, status, claimed_at)
			 VALUES (?, 'structured', ?, ?, 'injecting', ?)`,
			row.ID, toolUseID, mutationID, FormatTS(now)); err != nil {
			return err
		}
		tool := toolUseID
		outcome = ClaimOutcome{OK: true, Claim: AnswerClaim{
			QuestionEventID: row.ID, ToolUseID: &tool, Kind: "structured", Project: project,
			Pane: &pane, TmuxIncarnation: &incarnation, Emitter: row.Emitter, Role: row.Role,
			MutationID: mutationID, QuestionShapes: shapes, Answers: answers,
		}}
		return nil
	})
	if err != nil {
		if strings.Contains(err.Error(), "workflow_answer_claims.source_event_id") {
			return rejectedClaim("not-pending"), nil
		}
		return ClaimOutcome{}, err
	}
	return outcome, nil
}

// ClaimFreeformAnswer atomically claims a turn-stopped row for reply delivery.
func ClaimFreeformAnswer(ctx context.Context, writer *DbWriter, req core.AnswerRequest, now time.Time) (ClaimOutcome, error) {
	text := req.Reply
	if core.UTF16Len(text) > core.WorkflowLimitFreeformReply {
		return rejectedClaim("length"), nil
	}
	if strings.HasPrefix(strings.TrimLeftFunc(text, core.IsJSWhitespace), "/") {
		return rejectedClaim("reply must not start with /"), nil
	}
	if strings.ContainsAny(text, "\n\r") {
		return rejectedClaim("newline"), nil
	}
	if core.ControlCharsRe.MatchString(text) {
		return rejectedClaim("control characters"), nil
	}

	outcome := rejectedClaim("not-answerable")
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var row struct {
			ID             int64
			Project        string
			Role           string
			Pane           sql.NullString
			Incarnation    sql.NullString
			Emitter        string
			HarnessSession sql.NullString
		}
		err := tx.QueryRowContext(ctx,
			"SELECT id, project, role, pane, tmux_incarnation, emitter, harness_session FROM workflow_events WHERE id = ? AND type = 'turn-stopped'",
			req.QuestionEventID).Scan(&row.ID, &row.Project, &row.Role, &row.Pane, &row.Incarnation, &row.Emitter, &row.HarnessSession)
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		if !row.HarnessSession.Valid || row.HarnessSession.String == "" {
			return nil
		}
		harness := row.HarnessSession.String
		var pane, incarnation *string
		if row.Pane.Valid && row.Pane.String != "" {
			v := row.Pane.String
			pane = &v
		}
		if row.Incarnation.Valid && row.Incarnation.String != "" {
			v := row.Incarnation.String
			incarnation = &v
		}
		if row.Emitter == "agy-stop" {
			if pane == nil || incarnation == nil {
				return nil
			}
			owns, err := questionOwnsPaneTx(ctx, tx, row.ID, row.Project, *pane, *incarnation, &harness)
			if err != nil {
				return err
			}
			if !owns {
				outcome = rejectedClaim("pane-reassigned")
				return nil
			}
		}
		var laterStart int
		err = tx.QueryRowContext(ctx,
			"SELECT 1 FROM workflow_events WHERE type = 'turn-started' AND harness_session = ? AND id > ?", harness, row.ID).Scan(&laterStart)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			outcome = rejectedClaim("not-idle")
			return nil
		}
		var existing int
		err = tx.QueryRowContext(ctx, "SELECT 1 FROM workflow_answer_claims WHERE source_event_id = ?", row.ID).Scan(&existing)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			return nil
		}
		var injecting int
		err = tx.QueryRowContext(ctx,
			`SELECT 1 FROM workflow_answer_claims c
			 JOIN workflow_events q ON q.id = c.source_event_id
			 WHERE q.harness_session = ? AND c.status = 'injecting'`, harness).Scan(&injecting)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			return nil
		}
		target := harness
		if pane != nil {
			target = *pane
		}
		mutationID, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "workflow-answer", "project": row.Project, "target": target,
			"question_event_id": row.ID, "tool_use_id": nil, "answer_count": 1, "outcome": "pending",
		}, now)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, mutation_id, status, claimed_at)
			 VALUES (?, 'freeform', NULL, ?, 'injecting', ?)`,
			row.ID, mutationID, FormatTS(now)); err != nil {
			return err
		}
		copiedText := text
		outcome = ClaimOutcome{OK: true, Claim: AnswerClaim{
			QuestionEventID: row.ID, Kind: "freeform", Project: row.Project, Pane: pane,
			TmuxIncarnation: incarnation, Emitter: row.Emitter, HarnessSession: &harness,
			Role: row.Role, MutationID: mutationID, Text: &copiedText,
		}}
		return nil
	})
	if err != nil {
		if strings.Contains(err.Error(), "workflow_answer_claims.source_event_id") {
			return rejectedClaim("not-pending"), nil
		}
		return ClaimOutcome{}, err
	}
	return outcome, nil
}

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
		_, err = tx.ExecContext(ctx,
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery)
			 VALUES (?, NULL, ?, ?, 'question-answered', 'deterministic', 'jaxos', ?, 'local')`,
			FormatTS(now), claim.Project, claim.Role, string(encoded))
		return err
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
