package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"sort"
	"sync/atomic"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	RunAlreadyFinished = "run already finished"
	workflowPruneMs    = 60_000
)

var workflowPruneState atomic.Int64

const workflowEventColumns = "id, ts, run_id, project, role, type, source, emitter, payload, delivery, forwarded_at, pane, tmux_incarnation, harness_session"

// InsertWorkflowEvent applies the delivery ladder and the stop-state derivation
// inside one BEGIN IMMEDIATE transaction.
func InsertWorkflowEvent(ctx context.Context, writer *DbWriter, ev core.IngressEvent, webhookEnabled, classifierEnabled bool, now time.Time) (core.WorkflowEventRow, error) {
	var row core.WorkflowEventRow
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		row, err = insertWorkflowEventTx(ctx, tx, ev, webhookEnabled, classifierEnabled, now)
		return err
	})
	return row, err
}

func insertWorkflowEventTx(ctx context.Context, tx *Tx, ev core.IngressEvent, webhookEnabled, classifierEnabled bool, now time.Time) (core.WorkflowEventRow, error) {
	if now.UnixMilli()-workflowPruneState.Load() >= workflowPruneMs {
		if _, err := tx.ExecContext(ctx,
			"DELETE FROM workflow_events WHERE type IN ('tool-used','subagent-started','subagent-stopped') AND ts < ?",
			FormatTS(now.Add(-core.HookTelemetryRetention))); err != nil {
			return core.WorkflowEventRow{}, err
		}
		workflowPruneState.Store(now.UnixMilli())
	}
	if ev.Type == "run-finished" {
		var exists int
		err := tx.QueryRowContext(ctx,
			"SELECT 1 FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", ev.RunID).Scan(&exists)
		if err == nil {
			return core.WorkflowEventRow{}, errors.New(RunAlreadyFinished)
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return core.WorkflowEventRow{}, err
		}
	}
	if ev.Type == "merge-approved" {
		existing, err := firstByPayloadKeysTx(ctx, tx, ev.Type, ev.Project, map[string]string{
			"target": stringValue(ev.Payload["target"]), "merge_sha": stringValue(ev.Payload["merge_sha"]),
		})
		if err != nil {
			return core.WorkflowEventRow{}, err
		}
		if existing != nil {
			return *existing, nil
		}
	}
	if ev.Type == "pr-opened" {
		existing, err := firstByPayloadKeysTx(ctx, tx, ev.Type, ev.Project, map[string]string{
			"branch": stringValue(ev.Payload["branch"]), "sha": stringValue(ev.Payload["sha"]),
		})
		if err != nil {
			return core.WorkflowEventRow{}, err
		}
		if existing != nil {
			return *existing, nil
		}
	}

	pane := ev.Pane
	incarnation := ev.TmuxIncarnation
	harnessSession := ev.HarnessSession
	if harnessSession == nil && ev.Type == "run-started" {
		if caller, ok := ev.Payload["caller_session"].(string); ok && caller != "" {
			harnessSession = &caller
		}
	}
	payload := ev.Payload
	source := ev.Source
	if ev.Type == "turn-stopped" {
		derived, err := deriveCapsuleTx(ctx, tx, ev, classifierEnabled)
		if err != nil {
			return core.WorkflowEventRow{}, err
		}
		source = derived.Source
		copied := make(map[string]any, len(payload)+2)
		for k, v := range payload {
			copied[k] = v
		}
		copied["capsule_status"] = derived.Status
		copied["capsule_rule"] = derived.Rule
		if derived.Rule == "deferred" || derived.Rule == "abandoned" {
			copied["capsule_attempts"] = 0
		}
		payload = copied
	}

	rule := core.EventMatrix[ev.Type]
	paneLessQuestion := ev.Type == "question" && pane == nil
	afkEnabled, err := getAfkEnabledTx(ctx, tx)
	if err != nil {
		return core.WorkflowEventRow{}, err
	}
	forwardTypes, err := getForwardTypesTx(ctx, tx)
	if err != nil {
		return core.WorkflowEventRow{}, err
	}
	var delivery string
	switch {
	case paneLessQuestion:
		delivery = "local"
	case rule.Policy == "local":
		delivery = "local"
	case !afkEnabled:
		delivery = "local"
	case !containsString(forwardTypes, ev.Type):
		delivery = "local"
	case !webhookEnabled:
		delivery = "local"
	case rule.SuppressWhileQuestionOpen && pane != nil && incarnation != nil:
		pending, err := hasOpenQuestionTx(ctx, tx, *pane, *incarnation, true)
		if err != nil {
			return core.WorkflowEventRow{}, err
		}
		if pending {
			delivery = "suppressed"
		} else {
			delivery = "pending"
		}
	default:
		delivery = "pending"
	}

	ts := FormatTS(now)
	encoded, err := json.Marshal(payload)
	if err != nil {
		return core.WorkflowEventRow{}, err
	}
	result, err := tx.ExecContext(ctx,
		"INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation, harness_session) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
		ts, nullableString(ev.RunID), ev.Project, ev.Role, ev.Type, source, ev.Emitter, string(encoded), delivery, nullableString(pane), nullableString(incarnation), nullableString(harnessSession))
	if err != nil {
		return core.WorkflowEventRow{}, err
	}
	id, err := result.LastInsertId()
	if err != nil {
		return core.WorkflowEventRow{}, err
	}
	if paneLessQuestion {
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": ts, "kind": "workflow-question-expired", "ok": true, "error": nil,
			"question_event_id": id,
			"reason":            "question asked with no live pane target; cannot be answered, must be re-asked",
		}, now); err != nil {
			return core.WorkflowEventRow{}, err
		}
	}
	if err := applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{
		EventID: id, EventType: ev.Type, Project: ev.Project, RunID: ev.RunID, Payload: payload,
	}); err != nil {
		return core.WorkflowEventRow{}, err
	}
	return core.WorkflowEventRow{
		ID: id, Ts: ts, RunID: ev.RunID, Project: ev.Project, Role: ev.Role, Type: ev.Type,
		Source: source, Emitter: ev.Emitter, Payload: payload, Delivery: delivery,
		Pane: pane, TmuxIncarnation: incarnation, HarnessSession: harnessSession,
	}, nil
}

func nullableString(value *string) any {
	if value == nil {
		return nil
	}
	return *value
}

func stringValue(v any) string {
	s, _ := v.(string)
	return s
}

func firstByPayloadKeysTx(ctx context.Context, tx *Tx, eventType, project string, keys map[string]string) (*core.WorkflowEventRow, error) {
	names := make([]string, 0, len(keys))
	for k := range keys {
		names = append(names, k)
	}
	sort.Strings(names)
	query := "SELECT " + workflowEventColumns + " FROM workflow_events WHERE type = ? AND project = ?"
	args := []any{eventType, project}
	for _, name := range names {
		var value any
		if raw := keys[name]; raw != "" {
			value = raw
		}
		query += " AND json_extract(payload, '$." + name + "') = ?"
		args = append(args, value)
	}
	query += " ORDER BY id LIMIT 1"
	row, err := scanWorkflowEvent(tx.QueryRowContext(ctx, query, args...))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return row, nil
}

func scanWorkflowEvent(scanner interface{ Scan(...any) error }) (*core.WorkflowEventRow, error) {
	var row core.WorkflowEventRow
	var runID, payload, forwardedAt, pane, incarnation, harness sql.NullString
	err := scanner.Scan(&row.ID, &row.Ts, &runID, &row.Project, &row.Role, &row.Type, &row.Source,
		&row.Emitter, &payload, &row.Delivery, &forwardedAt, &pane, &incarnation, &harness)
	if err != nil {
		return nil, err
	}
	row.RunID = stringPtr(runID)
	row.ForwardedAt = stringPtr(forwardedAt)
	row.Pane = stringPtr(pane)
	row.TmuxIncarnation = stringPtr(incarnation)
	row.HarnessSession = stringPtr(harness)
	row.Payload = parseStoredPayload(payload.String)
	if !payload.Valid {
		row.Payload = map[string]any{}
	}
	return &row, nil
}

func stringPtr(value sql.NullString) *string {
	if !value.Valid {
		return nil
	}
	v := value.String
	return &v
}

func parseStoredPayload(raw string) map[string]any {
	if raw == "" {
		return map[string]any{}
	}
	var value any
	if err := json.Unmarshal([]byte(raw), &value); err != nil {
		return map[string]any{}
	}
	if obj, ok := value.(map[string]any); ok {
		return obj
	}
	return map[string]any{}
}

// ListPendingWorkflowEvents returns the forwardable pending queue.
func ListPendingWorkflowEvents(ctx context.Context, reader *DbReader, limit int) ([]core.WorkflowEventRow, error) {
	rows := make([]core.WorkflowEventRow, 0)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		result, err := conn.QueryContext(ctx,
			"SELECT "+workflowEventColumns+" FROM workflow_events WHERE delivery = 'pending' AND type != 'turn-stopped' ORDER BY id LIMIT ?", limit)
		if err != nil {
			return err
		}
		defer func() { _ = result.Close() }()
		for result.Next() {
			row, err := scanWorkflowEvent(result)
			if err != nil {
				return err
			}
			rows = append(rows, *row)
		}
		return result.Err()
	})
	return rows, err
}

// MarkWorkflowEventsDelivered only ever moves pending rows to delivered.
func MarkWorkflowEventsDelivered(ctx context.Context, writer *DbWriter, ids []int64, now time.Time) (int, error) {
	if len(ids) == 0 {
		return 0, nil
	}
	changed := 0
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		placeholders := make([]byte, 0, len(ids)*2)
		args := make([]any, 0, len(ids)+1)
		args = append(args, FormatTS(now))
		for i, id := range ids {
			if i > 0 {
				placeholders = append(placeholders, ',')
			}
			placeholders = append(placeholders, '?')
			args = append(args, id)
		}
		result, err := tx.ExecContext(ctx,
			"UPDATE workflow_events SET delivery = 'delivered', forwarded_at = ? WHERE delivery = 'pending' AND id IN ("+string(placeholders)+")", args...)
		if err != nil {
			return err
		}
		n, err := result.RowsAffected()
		changed = int(n)
		return err
	})
	return changed, err
}

type DeferredWorkflowEvent struct {
	ID          int64  `json:"id"`
	MessageTail string `json:"message_tail"`
}

// ListDeferredWorkflowEvents is the one sanctioned reader of message_tail.
func ListDeferredWorkflowEvents(ctx context.Context, reader *DbReader, limit int) ([]DeferredWorkflowEvent, error) {
	out := make([]DeferredWorkflowEvent, 0)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			`SELECT id, json_extract(payload, '$.message_tail') AS message_tail
			 FROM workflow_events
			 WHERE type = 'turn-stopped'
			   AND json_extract(payload, '$.capsule_rule') = 'deferred'
			   AND json_extract(payload, '$.message_tail') IS NOT NULL
			 ORDER BY id LIMIT ?`, limit)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var item DeferredWorkflowEvent
			if err := rows.Scan(&item.ID, &item.MessageTail); err != nil {
				return err
			}
			out = append(out, item)
		}
		return rows.Err()
	})
	return out, err
}

type ClassifyOutcome struct {
	Status        string
	Failed        bool
	Indeterminate bool
}

// ClassifyDeferredWorkflowEvent settles a deferred turn-stopped row.
func ClassifyDeferredWorkflowEvent(ctx context.Context, writer *DbWriter, id int64, outcome ClassifyOutcome) (bool, error) {
	settled := false
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var query string
		var args []any
		switch {
		case outcome.Status != "":
			query = `UPDATE workflow_events
			 SET payload = json_set(payload, '$.capsule_status', ?, '$.capsule_rule', 'classified')
			 WHERE id = ? AND type = 'turn-stopped' AND json_extract(payload, '$.capsule_rule') = 'deferred'`
			args = []any{outcome.Status, id}
		case outcome.Indeterminate:
			query = `UPDATE workflow_events
			 SET payload = json_set(payload, '$.capsule_status', 'unknown', '$.capsule_rule', 'abandoned')
			 WHERE id = ? AND type = 'turn-stopped' AND json_extract(payload, '$.capsule_rule') = 'deferred'`
			args = []any{id}
		default:
			query = `UPDATE workflow_events
			 SET payload = json_set(payload,
			       '$.capsule_attempts', COALESCE(json_extract(payload, '$.capsule_attempts'), 0) + 1,
			       '$.capsule_rule',
			       CASE WHEN COALESCE(json_extract(payload, '$.capsule_attempts'), 0) + 1 >= 5
			            THEN 'abandoned' ELSE 'deferred' END)
			 WHERE id = ? AND type = 'turn-stopped' AND json_extract(payload, '$.capsule_rule') = 'deferred'`
			args = []any{id}
		}
		result, err := tx.ExecContext(ctx, query, args...)
		if err != nil {
			return err
		}
		n, err := result.RowsAffected()
		if err != nil {
			return err
		}
		settled = n == 1
		if !settled {
			return nil
		}
		return applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{
			EventID: id, EventType: "turn-stopped", EventEdited: true,
		})
	})
	return settled, err
}

// UpsertWorkflowSession keeps exactly one row per (pane, tmux_incarnation).
func UpsertWorkflowSession(ctx context.Context, writer *DbWriter, sess core.WorkflowSessionInput, now time.Time) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		var oldProject sql.NullString
		err := tx.QueryRowContext(ctx,
			"SELECT project FROM workflow_sessions WHERE pane = ? AND tmux_incarnation = ?",
			sess.Pane, sess.TmuxIncarnation).Scan(&oldProject)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO workflow_sessions (session, pane, tmux_incarnation, project, role, registered_at)
			 VALUES (?, ?, ?, ?, ?, ?)
			 ON CONFLICT(pane, tmux_incarnation) DO UPDATE SET
			   session = excluded.session, project = excluded.project, role = excluded.role, registered_at = excluded.registered_at`,
			sess.Session, sess.Pane, sess.TmuxIncarnation, sess.Project, sess.Role, FormatTS(now)); err != nil {
			return err
		}
		var old *string
		if oldProject.Valid {
			value := oldProject.String
			old = &value
		}
		pane, incarnation := sess.Pane, sess.TmuxIncarnation
		return applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{
			RegistrationPane: &pane, RegistrationIncarnation: &incarnation, OldRegistrationProject: old,
		})
	})
}

// RunStartedCandidate is one run-started row with no matching run-finished.
type RunStartedCandidate struct {
	RunID   string
	Project string
	Role    string
	Ts      string
	Payload map[string]any
}

const unfinishedRunStartedQuery = `SELECT s.run_id,s.project,s.role,s.ts,s.payload
 FROM workflow_run_state r
 CROSS JOIN workflow_events s ON s.project=r.project AND s.run_id=r.run_id
 WHERE r.latest_start_id IS NOT NULL AND r.latest_finish_id IS NULL
   AND NOT EXISTS (SELECT 1 FROM workflow_run_state f
                   WHERE f.run_id=r.run_id AND f.latest_finish_id IS NOT NULL)
   AND s.run_id IS NOT NULL AND s.type IN ('run-started','run-finished')
   AND s.type='run-started'
 ORDER BY s.id`

// ListUnfinishedRunStarted returns the reaper's candidate set.
func ListUnfinishedRunStarted(ctx context.Context, reader *DbReader) ([]RunStartedCandidate, error) {
	out := make([]RunStartedCandidate, 0)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, unfinishedRunStartedQuery)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var item RunStartedCandidate
			var payload string
			if err := rows.Scan(&item.RunID, &item.Project, &item.Role, &item.Ts, &payload); err != nil {
				return err
			}
			item.Payload = parseStoredPayload(payload)
			out = append(out, item)
		}
		return rows.Err()
	})
	return out, err
}

// ListBuilderRunRepos returns the distinct repo values of builder run-started rows.
func ListBuilderRunRepos(ctx context.Context, reader *DbReader) ([]string, error) {
	out := make([]string, 0)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			`SELECT DISTINCT json_extract(payload, '$.repo') AS repo FROM workflow_events
			 WHERE type = 'run-started' AND role = 'builder'`)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var repo sql.NullString
			if err := rows.Scan(&repo); err != nil {
				return err
			}
			if repo.Valid && repo.String != "" {
				out = append(out, repo.String)
			}
		}
		return rows.Err()
	})
	return out, err
}
