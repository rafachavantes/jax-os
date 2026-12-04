package db

import (
	"context"
	"database/sql"
	"errors"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// paneAgentFilter excludes synthetic jaxos rows and every Codex emitter from
// pane-derived evidence (spec §3): a Codex pane is never authority for Claude.
const paneAgentFilter = "emitter NOT IN ('jaxos','codex-stop','codex-permission','codex-userprompt','codex-toolused','codex-subagentstart','codex-subagentstop')"

type derivedCapsule struct {
	Status string
	Rule   string
	Source string
}

func deterministicDerived(status, rule string) derivedCapsule {
	return derivedCapsule{Status: status, Rule: rule, Source: "deterministic"}
}

func isCapsuleStatus(value string) bool {
	switch value {
	case "done", "needs_input", "waiting", "blocked", "unknown":
		return true
	}
	return false
}

// deriveCapsuleTx applies the 7-rung ladder in order, first match wins. It MUST
// run before the turn-stopped row is inserted (rung 2 excludes later stops).
func deriveCapsuleTx(ctx context.Context, tx *Tx, ev core.IngressEvent, classifierEnabled bool) (derivedCapsule, error) {
	p := ev.Payload
	rule, _ := p["capsule_rule"].(string)
	if rule == "merge-question" {
		return deterministicDerived("needs_input", "merge-question"), nil
	}
	if rule == "tag" {
		if status, ok := p["capsule_status"].(string); ok && isCapsuleStatus(status) {
			return deterministicDerived(status, "tag"), nil
		}
	}

	var pane, incarnation string
	if ev.Pane != nil && ev.TmuxIncarnation != nil && !core.IsCodexEmitter(ev.Emitter) {
		pane, incarnation = *ev.Pane, *ev.TmuxIncarnation
	}
	key := ""
	if pane != "" && incarnation != "" {
		key = core.PaneKey(pane, incarnation)
	}
	if key != "" {
		pending, err := hasOpenQuestionKeyTx(ctx, tx, key, false)
		if err != nil {
			return derivedCapsule{}, err
		}
		if pending {
			return deterministicDerived("needs_input", "question_open"), nil
		}
		var attentionID int64
		err = tx.QueryRowContext(ctx,
			"SELECT id FROM workflow_events WHERE pane_key = ? AND type = 'attention-needed' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&attentionID)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return derivedCapsule{}, err
		}
		if err == nil {
			var startedID int64
			startErr := tx.QueryRowContext(ctx,
				"SELECT id FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&startedID)
			if startErr != nil && !errors.Is(startErr, sql.ErrNoRows) {
				return derivedCapsule{}, startErr
			}
			if errors.Is(startErr, sql.ErrNoRows) || attentionID > startedID {
				return deterministicDerived("blocked", "attention"), nil
			}
		}
	}

	if ev.HarnessSession != nil && (ev.Emitter == "claude-stop" || ev.Emitter == "codex-stop" || ev.Emitter == "agy-stop") {
		var callerClause string
		args := []any{*ev.HarnessSession}
		switch ev.Emitter {
		case "codex-stop":
			callerClause = "AND json_extract(s.payload, '$.caller') = 'codex' AND s.project = ?"
			args = append(args, ev.Project)
		case "agy-stop":
			callerClause = "AND json_extract(s.payload, '$.caller') = 'agy'"
		default:
			callerClause = "AND (json_extract(s.payload, '$.caller') IS NULL OR json_extract(s.payload, '$.caller') = 'claude')"
		}
		var inFlight int64
		err := tx.QueryRowContext(ctx,
			`SELECT s.id FROM workflow_events s
			 WHERE s.type = 'run-started' AND s.harness_session = ? `+callerClause+`
			   AND NOT EXISTS (SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id)
			 LIMIT 1`, args...).Scan(&inFlight)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return derivedCapsule{}, err
		}
		if err == nil {
			return deterministicDerived("waiting", "run_in_flight"), nil
		}

		var finishedID int64
		err = tx.QueryRowContext(ctx,
			`SELECT f.id FROM workflow_events f
			 JOIN workflow_events s ON s.run_id = f.run_id AND s.type = 'run-started'
			 WHERE f.type = 'run-finished' AND s.harness_session = ? `+callerClause+`
			 ORDER BY f.id DESC LIMIT 1`, args...).Scan(&finishedID)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return derivedCapsule{}, err
		}
		if err == nil {
			var startedID int64
			startErr := sql.ErrNoRows
			if ev.Emitter == "codex-stop" {
				startErr = tx.QueryRowContext(ctx,
					`SELECT id FROM workflow_events
					 WHERE harness_session = ? AND type = 'turn-started' AND emitter = 'codex-userprompt'
					 ORDER BY id DESC LIMIT 1`, *ev.HarnessSession).Scan(&startedID)
			} else if key != "" {
				startErr = tx.QueryRowContext(ctx,
					"SELECT id FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&startedID)
			}
			if startErr != nil && !errors.Is(startErr, sql.ErrNoRows) {
				return derivedCapsule{}, startErr
			}
			if errors.Is(startErr, sql.ErrNoRows) || finishedID > startedID {
				return deterministicDerived("done", "run_finished"), nil
			}
		}
	}

	messageTail, _ := p["message_tail"].(string)
	lines := make([]string, 0)
	for _, line := range strings.Split(messageTail, "\n") {
		if strings.TrimSpace(line) != "" {
			lines = append(lines, line)
		}
	}
	if len(lines) == 0 {
		return derivedCapsule{Status: "unknown", Rule: "abandoned", Source: "behavioral"}, nil
	}
	if !classifierEnabled {
		return derivedCapsule{Status: "unknown", Rule: "classifier-off", Source: "behavioral"}, nil
	}
	return derivedCapsule{Status: "unknown", Rule: "deferred", Source: "behavioral"}, nil
}

func hasOpenQuestionTx(ctx context.Context, tx *Tx, pane, incarnation string, deliveredOnly bool) (bool, error) {
	return hasOpenQuestionKeyTx(ctx, tx, core.PaneKey(pane, incarnation), deliveredOnly)
}

func hasOpenQuestionKeyTx(ctx context.Context, tx *Tx, key string, deliveredOnly bool) (bool, error) {
	delivered := 0
	if deliveredOnly {
		delivered = 1
	}
	var found int
	err := tx.QueryRowContext(ctx,
		`SELECT 1 FROM workflow_events q
		 WHERE q.pane_key = ? AND q.type = 'question'
		   AND (? = 0 OR q.delivery IN ('pending', 'delivered'))
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events r
		     WHERE r.type = 'question-resolved' AND r.pane_key = q.pane_key
		       AND json_extract(r.payload, '$.tool_use_id') = json_extract(q.payload, '$.tool_use_id'))
		   AND NOT EXISTS (SELECT 1 FROM workflow_answer_claims c WHERE c.source_event_id = q.id)
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events t
		     WHERE t.type = 'turn-stopped' AND t.pane_key = q.pane_key AND t.id > q.id
		       AND `+paneAgentFilter+`)
		 LIMIT 1`, key, delivered).Scan(&found)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	return err == nil, err
}
