package db

import (
	"context"
	"database/sql"
	"errors"
	"sort"

	"github.com/rafachavantes/jax-os/internal/core"
)

type workflowSessionStateRow struct {
	Transport               string
	Project                 string
	SessionKey              string
	Pane                    sql.NullString
	TmuxIncarnation         sql.NullString
	LastEventID             sql.NullInt64
	LastEventTS             sql.NullString
	NewestSession           sql.NullString
	NewestSessionEventID    sql.NullInt64
	LastSession             sql.NullString
	LastSessionEventID      sql.NullInt64
	LastTurnStartID         sql.NullInt64
	LastTurnStopID          sql.NullInt64
	LastAttentionID         sql.NullInt64
	StopStatus              sql.NullString
	StopRule                sql.NullString
	PendingQuestionID       sql.NullInt64
	AnswerSourceID          sql.NullInt64
	ClaimStatus             sql.NullString
	SuccessfulAnswerEventID sql.NullInt64
	RegistrationSession     sql.NullString
	RegisteredAt            sql.NullString
}

const workflowSessionStateColumns = "transport, project, session_key, pane, tmux_incarnation, last_event_id, last_event_ts, newest_session, newest_session_event_id, last_session, last_session_event_id, last_turn_start_id, last_turn_stop_id, last_attention_id, stop_status, stop_rule, pending_question_id, answer_source_id, claim_status, successful_answer_event_id, registration_session, registered_at"

func scanWorkflowSessionStateRow(scanner interface{ Scan(...any) error }) (*workflowSessionStateRow, error) {
	var row workflowSessionStateRow
	err := scanner.Scan(
		&row.Transport, &row.Project, &row.SessionKey, &row.Pane, &row.TmuxIncarnation,
		&row.LastEventID, &row.LastEventTS, &row.NewestSession, &row.NewestSessionEventID,
		&row.LastSession, &row.LastSessionEventID, &row.LastTurnStartID, &row.LastTurnStopID,
		&row.LastAttentionID, &row.StopStatus, &row.StopRule, &row.PendingQuestionID,
		&row.AnswerSourceID, &row.ClaimStatus, &row.SuccessfulAnswerEventID,
		&row.RegistrationSession, &row.RegisteredAt,
	)
	if err != nil {
		return nil, err
	}
	return &row, nil
}

func queryWorkflowSessionStateRowTx(ctx context.Context, tx *Tx, transport, project, key string) (*workflowSessionStateRow, error) {
	row, err := scanWorkflowSessionStateRow(tx.QueryRowContext(ctx,
		"SELECT "+workflowSessionStateColumns+" FROM workflow_session_state WHERE transport = ? AND project = ? AND session_key = ?",
		transport, project, key))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return row, nil
}

func workflowSessionStateArgs(row *workflowSessionStateRow) []any {
	return []any{
		row.Transport, row.Project, row.SessionKey, row.Pane, row.TmuxIncarnation,
		row.LastEventID, row.LastEventTS, row.NewestSession, row.NewestSessionEventID,
		row.LastSession, row.LastSessionEventID, row.LastTurnStartID, row.LastTurnStopID,
		row.LastAttentionID, row.StopStatus, row.StopRule, row.PendingQuestionID,
		row.AnswerSourceID, row.ClaimStatus, row.SuccessfulAnswerEventID,
		row.RegistrationSession, row.RegisteredAt,
	}
}

func upsertWorkflowSessionStateRowTx(ctx context.Context, tx *Tx, row *workflowSessionStateRow) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO workflow_session_state (`+workflowSessionStateColumns+`)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT(transport, project, session_key) DO UPDATE SET
		   pane = excluded.pane,
		   tmux_incarnation = excluded.tmux_incarnation,
		   last_event_id = excluded.last_event_id,
		   last_event_ts = excluded.last_event_ts,
		   newest_session = excluded.newest_session,
		   newest_session_event_id = excluded.newest_session_event_id,
		   last_session = excluded.last_session,
		   last_session_event_id = excluded.last_session_event_id,
		   last_turn_start_id = excluded.last_turn_start_id,
		   last_turn_stop_id = excluded.last_turn_stop_id,
		   last_attention_id = excluded.last_attention_id,
		   stop_status = excluded.stop_status,
		   stop_rule = excluded.stop_rule,
		   pending_question_id = excluded.pending_question_id,
		   answer_source_id = excluded.answer_source_id,
		   claim_status = excluded.claim_status,
		   successful_answer_event_id = excluded.successful_answer_event_id,
		   registration_session = excluded.registration_session,
		   registered_at = excluded.registered_at`,
		workflowSessionStateArgs(row)...)
	return err
}

func persistWorkflowSessionStateRowTx(ctx context.Context, tx *Tx, existing, row *workflowSessionStateRow) error {
	if row == nil {
		if existing == nil {
			return nil
		}
		_, err := tx.ExecContext(ctx,
			"DELETE FROM workflow_session_state WHERE transport = ? AND project = ? AND session_key = ?",
			existing.Transport, existing.Project, existing.SessionKey)
		return err
	}
	if existing != nil && *existing == *row {
		return nil
	}
	return upsertWorkflowSessionStateRowTx(ctx, tx, row)
}

func validInt64(value int64) sql.NullInt64 {
	return sql.NullInt64{Int64: value, Valid: true}
}

func nullString(value string) sql.NullString {
	return sql.NullString{String: value, Valid: value != ""}
}

func payloadString(payload map[string]any, key string) (string, bool) {
	if payload == nil {
		return "", false
	}
	raw, ok := payload[key]
	if !ok || raw == nil {
		return "", false
	}
	text, ok := raw.(string)
	return text, ok
}

func isPaneAgentEmitter(emitter string) bool {
	return emitter != "jaxos" && !core.IsCodexEmitter(emitter)
}

func isPrunableTelemetry(eventType string) bool {
	switch eventType {
	case "tool-used", "subagent-started", "subagent-stopped":
		return true
	}
	return false
}

func isCodexSessionEmitter(emitter string) bool {
	switch emitter {
	case "codex-stop", "codex-permission", "codex-userprompt":
		return true
	}
	return false
}

type workflowSessionKey struct {
	Transport   string
	Project     string
	Key         string
	Pane        string
	Incarnation string
}

type workflowSessionEvent struct {
	ID          int64
	Ts          string
	Project     string
	Type        string
	Emitter     string
	Delivery    string
	Payload     map[string]any
	PaneKey     sql.NullString
	Pane        sql.NullString
	Incarnation sql.NullString
	Harness     sql.NullString
}

const workflowSessionEventColumns = "id, ts, project, type, emitter, delivery, payload, pane_key, pane, tmux_incarnation, harness_session"

func scanWorkflowSessionEvent(scanner interface{ Scan(...any) error }) (workflowSessionEvent, error) {
	var event workflowSessionEvent
	var payload sql.NullString
	if err := scanner.Scan(
		&event.ID, &event.Ts, &event.Project, &event.Type, &event.Emitter, &event.Delivery,
		&payload, &event.PaneKey, &event.Pane, &event.Incarnation, &event.Harness,
	); err != nil {
		return event, err
	}
	if payload.Valid {
		event.Payload = parseStoredPayload(payload.String)
	} else {
		event.Payload = map[string]any{}
	}
	return event, nil
}

func loadWorkflowSessionEventTx(ctx context.Context, tx *Tx, id int64) (*workflowSessionEvent, error) {
	event, err := scanWorkflowSessionEvent(tx.QueryRowContext(ctx,
		"SELECT "+workflowSessionEventColumns+" FROM workflow_events WHERE id = ?", id))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &event, nil
}

func classifyWorkflowSessionEvent(event workflowSessionEvent) (workflowSessionKey, bool) {
	if isPrunableTelemetry(event.Type) || event.Emitter == "jaxos" {
		return workflowSessionKey{}, false
	}
	if core.IsCodexEmitter(event.Emitter) {
		if isCodexSessionEmitter(event.Emitter) && event.Harness.Valid && event.Harness.String != "" {
			return workflowSessionKey{Transport: "codex", Project: event.Project, Key: event.Harness.String}, true
		}
		return workflowSessionKey{}, false
	}
	if event.PaneKey.Valid && event.PaneKey.String != "" && event.Pane.Valid && event.Incarnation.Valid {
		return workflowSessionKey{
			Transport: "pane", Project: event.Project, Key: event.PaneKey.String,
			Pane: event.Pane.String, Incarnation: event.Incarnation.String,
		}, true
	}
	return workflowSessionKey{}, false
}

func assignStopTags(row *workflowSessionStateRow, payload map[string]any) {
	row.StopStatus = sql.NullString{}
	row.StopRule = sql.NullString{}
	if status, ok := payloadString(payload, "capsule_status"); ok && status != "" {
		row.StopStatus = nullString(status)
	}
	if rule, ok := payloadString(payload, "capsule_rule"); ok && rule != "" {
		row.StopRule = nullString(rule)
	}
}

// applyWorkflowSessionEvent is the one ordered event update shared by live
// writes and reconstruction. Events arrive in ascending ID order; a repeated
// ID is a source edit that only applies while it is still the current stop.
func applyWorkflowSessionEvent(row *workflowSessionStateRow, key workflowSessionKey, event workflowSessionEvent) {
	if row.LastEventID.Valid && event.ID <= row.LastEventID.Int64 {
		if row.LastTurnStopID.Valid && row.LastTurnStopID.Int64 == event.ID {
			assignStopTags(row, event.Payload)
		}
		return
	}
	row.LastEventID = validInt64(event.ID)
	row.LastEventTS = nullString(event.Ts)
	if key.Transport == "pane" {
		if event.Harness.Valid && event.Harness.String != "" {
			row.NewestSession = sql.NullString{String: event.Harness.String, Valid: true}
			row.LastSession = sql.NullString{String: event.Harness.String, Valid: true}
			row.LastSessionEventID = validInt64(event.ID)
		} else {
			row.NewestSession = sql.NullString{}
		}
		row.NewestSessionEventID = validInt64(event.ID)
	} else {
		session := nullString(key.Key)
		row.NewestSession = session
		row.NewestSessionEventID = validInt64(event.ID)
		row.LastSession = session
		row.LastSessionEventID = validInt64(event.ID)
	}
	stop := false
	switch event.Type {
	case "turn-started":
		if key.Transport == "pane" || event.Emitter == "codex-userprompt" {
			row.LastTurnStartID = validInt64(event.ID)
		}
	case "turn-stopped":
		if key.Transport == "pane" || event.Emitter == "codex-stop" {
			row.LastTurnStopID = validInt64(event.ID)
			assignStopTags(row, event.Payload)
			stop = true
		}
	case "attention-needed":
		if key.Transport == "pane" || event.Emitter == "codex-permission" {
			row.LastAttentionID = validInt64(event.ID)
		}
	}
	if stop {
		row.PendingQuestionID = sql.NullInt64{}
		row.AnswerSourceID = validInt64(event.ID)
		row.ClaimStatus = sql.NullString{}
		row.SuccessfulAnswerEventID = sql.NullInt64{}
	}
}

type workflowPaneRegistration struct {
	Project      string
	Session      string
	RegisteredAt string
}

func loadPaneRegistrationTx(ctx context.Context, tx *Tx, key string) (*workflowPaneRegistration, error) {
	var registration workflowPaneRegistration
	err := tx.QueryRowContext(ctx,
		"SELECT session, project, registered_at FROM workflow_sessions WHERE pane_key = ?", key).
		Scan(&registration.Session, &registration.Project, &registration.RegisteredAt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &registration, nil
}

func newWorkflowSessionStateRow(ctx context.Context, tx *Tx, key workflowSessionKey) (*workflowSessionStateRow, error) {
	row := &workflowSessionStateRow{Transport: key.Transport, Project: key.Project, SessionKey: key.Key}
	if key.Transport != "pane" {
		return row, nil
	}
	row.Pane = nullString(key.Pane)
	row.TmuxIncarnation = nullString(key.Incarnation)
	registration, err := loadPaneRegistrationTx(ctx, tx, key.Key)
	if err != nil {
		return nil, err
	}
	if registration != nil && registration.Project == key.Project {
		row.RegistrationSession = nullString(registration.Session)
		row.RegisteredAt = nullString(registration.RegisteredAt)
	}
	return row, nil
}

func latestEligiblePaneQuestionTx(ctx context.Context, tx *Tx, project, key string, lastStopID sql.NullInt64) (int64, error) {
	stopFloor := int64(0)
	if lastStopID.Valid {
		stopFloor = lastStopID.Int64
	}
	var id int64
	err := tx.QueryRowContext(ctx,
		`SELECT q.id
		 FROM workflow_events q
		 WHERE q.pane_key = ? AND q.project = ? AND q.type = 'question'
		   AND q.delivery IN ('pending', 'delivered')
		   AND q.id > ?
		   AND `+paneAgentFilterFor("q.")+`
		   AND NOT EXISTS (SELECT 1 FROM workflow_answer_claims c WHERE c.source_event_id = q.id)
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events r
		     WHERE r.pane_key = q.pane_key AND r.project = q.project
		       AND r.type = 'question-resolved'
		       AND `+paneAgentFilterFor("r.")+`
		       AND (CASE WHEN json_valid(r.payload) THEN json_type(r.payload, '$.tool_use_id') END) = 'text'
		       AND (CASE WHEN json_valid(q.payload) THEN json_type(q.payload, '$.tool_use_id') END) = 'text'
		       AND (CASE WHEN json_valid(r.payload) THEN json_extract(r.payload, '$.tool_use_id') END)
		         = (CASE WHEN json_valid(q.payload) THEN json_extract(q.payload, '$.tool_use_id') END)
		   )
		 ORDER BY q.id DESC
		 LIMIT 1`, key, project, stopFloor).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	return id, nil
}

func maxWorkflowSessionClaimSourceTx(ctx context.Context, tx *Tx, row *workflowSessionStateRow) (int64, error) {
	var sourceID int64
	var query string
	if row.Transport == "codex" {
		query = `SELECT COALESCE(MAX(c.source_event_id), 0)
		 FROM workflow_answer_claims c
		 JOIN workflow_events e ON e.id = c.source_event_id
		 WHERE e.project = ? AND e.harness_session = ?
		   AND e.emitter IN ('codex-stop', 'codex-permission', 'codex-userprompt')`
	} else {
		query = `SELECT COALESCE(MAX(c.source_event_id), 0)
		 FROM workflow_answer_claims c
		 JOIN workflow_events e ON e.id = c.source_event_id
		 WHERE e.pane_key = ? AND e.project = ? AND ` + paneAgentFilterFor("e.") + `
		   AND e.type NOT IN ('tool-used', 'subagent-started', 'subagent-stopped')`
	}
	var err error
	if row.Transport == "codex" {
		err = tx.QueryRowContext(ctx, query, row.Project, row.SessionKey).Scan(&sourceID)
	} else {
		err = tx.QueryRowContext(ctx, query, row.SessionKey, row.Project).Scan(&sourceID)
	}
	return sourceID, err
}

func maxWorkflowSessionAnswerSourceTx(ctx context.Context, tx *Tx, row *workflowSessionStateRow, after int64) (int64, error) {
	scope := `e.project = ? AND e.harness_session = ?
		   AND e.emitter IN ('codex-stop', 'codex-permission', 'codex-userprompt')`
	if row.Transport != "codex" {
		scope = `e.pane_key = ? AND e.project = ? AND ` + paneAgentFilterFor("e.") + `
		   AND e.type NOT IN ('tool-used', 'subagent-started', 'subagent-stopped')`
	}
	// Unary + drops SQLite integer affinity so the JSON expression index can be used.
	query := `SELECT COALESCE(MAX(e.id), 0) FROM workflow_events e
		WHERE ` + scope + ` AND e.id > ? AND EXISTS (
		  SELECT 1 FROM workflow_events a
		  WHERE a.type = 'question-answered' AND json_valid(a.payload)
		    AND json_extract(a.payload, '$.question_event_id') = +e.id
		)`
	var sourceID int64
	var err error
	if row.Transport == "codex" {
		err = tx.QueryRowContext(ctx, query, row.Project, row.SessionKey, after).Scan(&sourceID)
	} else {
		err = tx.QueryRowContext(ctx, query, row.SessionKey, row.Project, after).Scan(&sourceID)
	}
	return sourceID, err
}

func refreshWorkflowSessionDisplayStateTx(ctx context.Context, tx *Tx, row *workflowSessionStateRow) error {
	row.PendingQuestionID = sql.NullInt64{}
	row.AnswerSourceID = sql.NullInt64{}
	row.ClaimStatus = sql.NullString{}
	row.SuccessfulAnswerEventID = sql.NullInt64{}
	var pendingID int64
	if row.Transport == "pane" {
		var err error
		pendingID, err = latestEligiblePaneQuestionTx(ctx, tx, row.Project, row.SessionKey, row.LastTurnStopID)
		if err != nil {
			return err
		}
		if pendingID > 0 {
			row.PendingQuestionID = validInt64(pendingID)
		}
	}
	sourceID := pendingID
	if row.LastTurnStopID.Valid && row.LastTurnStopID.Int64 > sourceID {
		sourceID = row.LastTurnStopID.Int64
	}
	claimsMax, err := maxWorkflowSessionClaimSourceTx(ctx, tx, row)
	if err != nil {
		return err
	}
	if claimsMax > sourceID {
		sourceID = claimsMax
	}
	answersMax, err := maxWorkflowSessionAnswerSourceTx(ctx, tx, row, sourceID)
	if err != nil {
		return err
	}
	if answersMax > sourceID {
		sourceID = answersMax
	}
	if sourceID <= 0 {
		return nil
	}
	row.AnswerSourceID = validInt64(sourceID)
	var claimStatus string
	err = tx.QueryRowContext(ctx,
		"SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", sourceID).Scan(&claimStatus)
	if err == nil {
		row.ClaimStatus = nullString(claimStatus)
	} else if !errors.Is(err, sql.ErrNoRows) {
		return err
	}
	var successID int64
	if err := tx.QueryRowContext(ctx,
		`SELECT COALESCE(MAX(id), 0) FROM workflow_events
		 WHERE type = 'question-answered' AND json_valid(payload)
		   AND json_extract(payload, '$.question_event_id') = ?
		   AND json_extract(payload, '$.ok') = 1`, sourceID).Scan(&successID); err != nil {
		return err
	}
	if successID > 0 {
		row.SuccessfulAnswerEventID = validInt64(successID)
	}
	return nil
}

func updateWorkflowSessionStateForEventTx(ctx context.Context, tx *Tx, eventID int64, edited bool) error {
	event, err := loadWorkflowSessionEventTx(ctx, tx, eventID)
	if err != nil || event == nil {
		return err
	}
	key, ok := classifyWorkflowSessionEvent(*event)
	if !ok {
		return nil
	}
	existing, err := queryWorkflowSessionStateRowTx(ctx, tx, key.Transport, key.Project, key.Key)
	if err != nil {
		return err
	}
	if edited {
		if existing == nil {
			return nil
		}
		row := *existing
		applyWorkflowSessionEvent(&row, key, *event)
		return persistWorkflowSessionStateRowTx(ctx, tx, existing, &row)
	}
	row := existing
	if row == nil {
		row, err = newWorkflowSessionStateRow(ctx, tx, key)
		if err != nil {
			return err
		}
	}
	var existingCopy *workflowSessionStateRow
	if existing != nil {
		before := *existing
		existingCopy = &before
	}
	applyWorkflowSessionEvent(row, key, *event)
	if key.Transport == "pane" && (event.Type == "question" || event.Type == "question-resolved") {
		if err := refreshWorkflowSessionDisplayStateTx(ctx, tx, row); err != nil {
			return err
		}
	}
	return persistWorkflowSessionStateRowTx(ctx, tx, existingCopy, row)
}

func updateWorkflowSessionStateForSourceTx(ctx context.Context, tx *Tx, sourceEventID int64) error {
	event, err := loadWorkflowSessionEventTx(ctx, tx, sourceEventID)
	if err != nil || event == nil {
		return err
	}
	key, ok := classifyWorkflowSessionEvent(*event)
	if !ok {
		return nil
	}
	existing, err := queryWorkflowSessionStateRowTx(ctx, tx, key.Transport, key.Project, key.Key)
	if err != nil || existing == nil {
		return err
	}
	row := *existing
	if err := refreshWorkflowSessionDisplayStateTx(ctx, tx, &row); err != nil {
		return err
	}
	return persistWorkflowSessionStateRowTx(ctx, tx, existing, &row)
}

func updateWorkflowPaneRegistrationRowTx(ctx context.Context, tx *Tx, project, key, pane, incarnation string, registration *workflowPaneRegistration) error {
	existing, err := queryWorkflowSessionStateRowTx(ctx, tx, "pane", project, key)
	if err != nil {
		return err
	}
	if registration == nil {
		if existing == nil {
			return nil
		}
		if !existing.LastEventID.Valid {
			return persistWorkflowSessionStateRowTx(ctx, tx, existing, nil)
		}
		row := *existing
		row.RegistrationSession = sql.NullString{}
		row.RegisteredAt = sql.NullString{}
		return persistWorkflowSessionStateRowTx(ctx, tx, existing, &row)
	}
	row := &workflowSessionStateRow{
		Transport: "pane", Project: project, SessionKey: key,
		Pane: nullString(pane), TmuxIncarnation: nullString(incarnation),
	}
	if existing != nil {
		copied := *existing
		row = &copied
	}
	row.RegistrationSession = nullString(registration.Session)
	row.RegisteredAt = nullString(registration.RegisteredAt)
	return persistWorkflowSessionStateRowTx(ctx, tx, existing, row)
}

func refreshWorkflowSessionRegistrationTx(ctx context.Context, tx *Tx, pane, incarnation string, oldProject *string) error {
	key := core.PaneKey(pane, incarnation)
	registration, err := loadPaneRegistrationTx(ctx, tx, key)
	if err != nil {
		return err
	}
	if oldProject != nil && *oldProject != "" && (registration == nil || *oldProject != registration.Project) {
		if err := updateWorkflowPaneRegistrationRowTx(ctx, tx, *oldProject, key, pane, incarnation, nil); err != nil {
			return err
		}
	}
	if registration != nil {
		if err := updateWorkflowPaneRegistrationRowTx(ctx, tx, registration.Project, key, pane, incarnation, registration); err != nil {
			return err
		}
	}
	return nil
}

func rebuildWorkflowSessionStateTx(ctx context.Context, tx *Tx) (int, error) {
	states := make(map[workflowSessionKey]*workflowSessionStateRow)
	loadEvents := func() error {
		rows, err := tx.QueryContext(ctx,
			"SELECT "+workflowSessionEventColumns+" FROM workflow_events ORDER BY id")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			event, err := scanWorkflowSessionEvent(rows)
			if err != nil {
				return err
			}
			key, ok := classifyWorkflowSessionEvent(event)
			if !ok {
				continue
			}
			row := states[key]
			if row == nil {
				row = &workflowSessionStateRow{Transport: key.Transport, Project: key.Project, SessionKey: key.Key}
				if key.Transport == "pane" {
					row.Pane = nullString(key.Pane)
					row.TmuxIncarnation = nullString(key.Incarnation)
				}
				states[key] = row
			}
			applyWorkflowSessionEvent(row, key, event)
		}
		return rows.Err()
	}
	if err := loadEvents(); err != nil {
		return 0, err
	}

	loadRegistrations := func() error {
		rows, err := tx.QueryContext(ctx,
			"SELECT session, project, pane, tmux_incarnation, registered_at FROM workflow_sessions")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var registration workflowPaneRegistration
			var pane, incarnation string
			if err := rows.Scan(&registration.Session, &registration.Project, &pane, &incarnation, &registration.RegisteredAt); err != nil {
				return err
			}
			key := workflowSessionKey{
				Transport: "pane", Project: registration.Project, Key: core.PaneKey(pane, incarnation),
				Pane: pane, Incarnation: incarnation,
			}
			row := states[key]
			if row == nil {
				row = &workflowSessionStateRow{
					Transport: "pane", Project: key.Project, SessionKey: key.Key,
					Pane: nullString(pane), TmuxIncarnation: nullString(incarnation),
				}
				states[key] = row
			}
			row.RegistrationSession = nullString(registration.Session)
			row.RegisteredAt = nullString(registration.RegisteredAt)
		}
		return rows.Err()
	}
	if err := loadRegistrations(); err != nil {
		return 0, err
	}

	for _, row := range states {
		if err := refreshWorkflowSessionDisplayStateTx(ctx, tx, row); err != nil {
			return 0, err
		}
	}

	sorted := make([]workflowSessionStateRow, 0, len(states))
	for _, row := range states {
		sorted = append(sorted, *row)
	}
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Transport != sorted[j].Transport {
			return sorted[i].Transport < sorted[j].Transport
		}
		if sorted[i].Project != sorted[j].Project {
			return sorted[i].Project < sorted[j].Project
		}
		return sorted[i].SessionKey < sorted[j].SessionKey
	})
	if _, err := tx.ExecContext(ctx, "DELETE FROM workflow_session_state"); err != nil {
		return 0, err
	}
	for i := range sorted {
		if err := upsertWorkflowSessionStateRowTx(ctx, tx, &sorted[i]); err != nil {
			return 0, err
		}
	}
	return len(sorted), nil
}
