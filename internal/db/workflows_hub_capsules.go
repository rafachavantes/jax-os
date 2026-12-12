package db

import (
	"context"
	"database/sql"
	"errors"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

func questionOwnsPaneReader(ctx context.Context, reader *DbReader, id int64, project string, ref PaneRef, harnessSession *string) (bool, error) {
	if harnessSession == nil {
		return true, nil
	}
	key := core.PaneKey(ref.Pane, ref.TmuxIncarnation)
	var newest sql.NullString
	err := queryRowScan(ctx, reader,
		"SELECT harness_session FROM workflow_events WHERE pane_key = ? AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1",
		[]any{key}, &newest)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !newest.Valid || newest.String != *harnessSession {
		return false, nil
	}
	current, err := currentProjectOfPaneKey(ctx, reader, key)
	if err != nil {
		return false, err
	}
	return current != nil && *current == project, nil
}

func recordedSessionOf(ctx context.Context, reader *DbReader, eventID int64) (*string, error) {
	var harness sql.NullString
	err := queryRowScan(ctx, reader, "SELECT harness_session FROM workflow_events WHERE id = ?", []any{eventID}, &harness)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !harness.Valid {
		return nil, nil
	}
	return &harness.String, nil
}

func paneHarnessSession(ctx context.Context, reader *DbReader, ref PaneRef, project string) (*string, error) {
	var harness sql.NullString
	err := queryRowScan(ctx, reader,
		"SELECT harness_session FROM workflow_events WHERE pane_key = ? AND project = ? AND harness_session IS NOT NULL AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1",
		[]any{core.PaneKey(ref.Pane, ref.TmuxIncarnation), project}, &harness)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !harness.Valid {
		return nil, nil
	}
	return &harness.String, nil
}

func pendingQuestionFor(ctx context.Context, reader *DbReader, ref PaneRef, project string) (*PendingQuestion, error) {
	var eventID int64
	var payload sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT q.id, q.payload FROM workflow_events q
		 WHERE q.pane_key = ? AND q.project = ? AND q.type = 'question' AND q.delivery IN ('pending', 'delivered')
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events r
		     WHERE r.type = 'question-resolved' AND r.pane_key = q.pane_key AND r.project = q.project
		       AND json_extract(r.payload, '$.tool_use_id') = json_extract(q.payload, '$.tool_use_id'))
		   AND NOT EXISTS (SELECT 1 FROM workflow_answer_claims c WHERE c.source_event_id = q.id)
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events t
		     WHERE t.type = 'turn-stopped' AND t.pane_key = q.pane_key AND t.project = q.project AND t.id > q.id
		       AND `+paneAgentFilterFor("t.")+`)
		 ORDER BY q.id DESC LIMIT 1`,
		[]any{core.PaneKey(ref.Pane, ref.TmuxIncarnation), project}, &eventID, &payload)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	parsed := map[string]any{}
	if payload.Valid {
		parsed = core.ProjectPayload("question", parseStoredPayload(payload.String))
	}
	return &PendingQuestion{EventID: eventID, Pane: ref.Pane, TmuxIncarnation: ref.TmuxIncarnation, Payload: parsed}, nil
}

func paneAgentFilterFor(alias string) string {
	columns := []string{"codex-stop", "codex-permission", "codex-userprompt", "codex-toolused", "codex-subagentstart", "codex-subagentstop"}
	quoted := make([]string, 0, len(columns))
	for _, value := range columns {
		quoted = append(quoted, "'"+value+"'")
	}
	return alias + "emitter NOT IN ('jaxos', " + strings.Join(quoted, ", ") + ")"
}

func lastCapsule(ctx context.Context, reader *DbReader, ref PaneRef, project string, isCurrentProject bool, live LiveSnapshot, isAlive func(session string, eventID int64) bool) (*Capsule, error) {
	key := core.PaneKey(ref.Pane, ref.TmuxIncarnation)
	var rowID int64
	var rowTs, emitter string
	var harness sql.NullString
	var payload sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT id, ts, emitter, harness_session, payload FROM workflow_events
		 WHERE pane_key = ? AND project = ? AND type = 'turn-stopped' AND `+paneAgentFilter+`
		 ORDER BY id DESC LIMIT 1`, []any{key, project}, &rowID, &rowTs, &emitter, &harness, &payload)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !payload.Valid || payload.String == "" {
		return nil, nil
	}
	// A new agent can reuse the pane before emitting any hooks of its own.
	if isCurrentProject && paneAgentChanged(emitter, live.PaneCommands[ref.Pane]) {
		return nil, nil
	}
	answered, err := isAnswered(ctx, reader, rowID)
	if err != nil {
		return nil, err
	}
	if answered {
		return nil, nil
	}
	p := parseStoredPayload(payload.String)
	status, _ := p["capsule_status"].(string)
	if status == "" {
		return nil, nil
	}
	rule, _ := p["capsule_rule"].(string)
	isAgy := emitter == "agy-stop"
	agyAnswerable := isAgy && harness.Valid && live.Incarnation != nil &&
		*live.Incarnation == ref.TmuxIncarnation && !live.PaneDead[ref.Pane] &&
		isAgyCommand(live.PaneCommands[ref.Pane])
	if agyAnswerable {
		owns, err := questionOwnsPaneReader(ctx, reader, rowID, project, ref, &harness.String)
		if err != nil {
			return nil, err
		}
		agyAnswerable = owns
	}
	if (status == "needs_input" || status == "blocked") &&
		(rule == "classified" || rule == "trailing_question" || rule == "merge-question") {
		var progressed int
		err := queryRowScan(ctx, reader,
			"SELECT 1 FROM workflow_events WHERE project = ? AND pane_key = ? AND type = 'turn-started' AND "+
				paneAgentFilter+" AND id > ? LIMIT 1", []any{project, key, rowID}, &progressed)
		if err == nil {
			return nil, nil
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return nil, err
		}
		caller := ""
		switch emitter {
		case "claude-stop":
			caller = "claude"
		case "agy-stop":
			caller = "agy"
		}
		if isCurrentProject && harness.Valid && caller != "" {
			var runTs string
			var finished int
			err := queryRowScan(ctx, reader,
				`SELECT r.ts, EXISTS (
				   SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = r.run_id
				 ) AS finished
				 FROM workflow_events r
				 WHERE r.project = ? AND r.harness_session = ? AND r.type = 'run-started'
				   AND r.run_id IS NOT NULL AND r.id > ?
				   AND json_extract(r.payload, '$.caller') = ?
				 ORDER BY finished ASC, r.id DESC LIMIT 1`,
				[]any{project, harness.String, rowID, caller}, &runTs, &finished)
			if err != nil && !errors.Is(err, sql.ErrNoRows) {
				return nil, err
			}
			if err == nil {
				if finished == 1 {
					return nil, nil
				}
				answerable := isAgy && agyAnswerable
				if !isAgy {
					answerable = true
				}
				return &Capsule{
					Status: "waiting", DeclaredAt: runTs, EventID: rowID, Answerable: answerable,
				}, nil
			}
		}
	}
	answerable := true
	if status == "needs_input" || status == "blocked" {
		if isAgy {
			answerable = agyAnswerable
		} else {
			answerable = harness.Valid && isAlive != nil && isAlive(harness.String, rowID)
		}
	}
	return capsuleFrom(status, p, rowID, rowTs, answerable), nil
}

// GetProjectPanes enumerates every (pane, incarnation) that produced agent
