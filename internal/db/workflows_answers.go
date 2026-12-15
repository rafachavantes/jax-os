package db

import (
	"context"
	"database/sql"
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
		if err := applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{SourceEventID: row.ID}); err != nil {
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
		if err := applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{SourceEventID: row.ID}); err != nil {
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
