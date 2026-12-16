package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"math"
	"sort"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type StalenessCandidate struct {
	Transport        string `json:"transport"`
	Pane             string `json:"pane,omitempty"`
	TmuxIncarnation  string `json:"tmux_incarnation,omitempty"`
	ThreadID         string `json:"thread_id,omitempty"`
	Project          string `json:"project"`
	Role             string `json:"role"`
	Reason           string `json:"reason"`
	ReferenceEventID int64  `json:"reference_event_id"`
	Payload          map[string]any
}

type StalenessResult struct {
	Candidates    []StalenessCandidate
	NullIncarn    int
	Checked       int
	CodexSourceOK bool
	TmuxSourceOK  bool
}

type staleBody struct {
	Reason           string
	ReferenceEventID int64
	Payload          map[string]any
}

type stalenessEvidenceIDs struct {
	startID int64
	stopID  int64
	eventID int64
}

type stalenessEvent struct {
	eventType string
	ts        string
	payload   string
}

func maxInt64(left, right int64) int64 {
	if right > left {
		return right
	}
	return left
}

func stalenessCandidate(identity StalenessCandidate, evidence stalenessEvidenceIDs, events map[int64]stalenessEvent, nowMs float64) *StalenessCandidate {
	boundaryID := maxInt64(evidence.startID, evidence.stopID)
	var body *staleBody
	settled := false
	if boundaryID > 0 {
		if event, ok := events[boundaryID]; ok && event.eventType == "turn-stopped" {
			body, settled = capsuleStale(boundaryID, event.ts, event.payload, nowMs)
		}
	}
	if body == nil && !settled && evidence.eventID > 0 {
		if event, ok := events[evidence.eventID]; ok {
			body = quietStale(evidence.eventID, event.ts, nowMs)
		}
	}
	if body == nil {
		return nil
	}
	identity.Reason = body.Reason
	identity.ReferenceEventID = body.ReferenceEventID
	identity.Payload = body.Payload
	return &identity
}

// EvaluateStaleness runs the tmux and Codex halves of the quiet-agent check
// against a consistent reader snapshot.
func EvaluateStaleness(ctx context.Context, reader *DbReader, now time.Time, livePaneIDs map[string]struct{}, liveIncarnation *string, codexSnap *core.CodexSnapshot, tmuxSourceOk bool) (StalenessResult, error) {
	result := StalenessResult{CodexSourceOK: codexSnap != nil && codexSnap.Ok, TmuxSourceOK: tmuxSourceOk}
	nowMs := float64(now.UnixMilli())
	err := withHubSnapshot(ctx, reader, func(s *hubSnapshot) error {
		paneCandidates := make([]StalenessCandidate, 0)
		codexCandidates := make([]StalenessCandidate, 0)
		if liveIncarnation != nil {
			paneIDs := make([]string, 0, len(livePaneIDs))
			for pane := range livePaneIDs {
				paneIDs = append(paneIDs, pane)
			}
			sort.Strings(paneIDs)
			encodedPanes, err := hubJSONList(paneIDs)
			if err != nil {
				return err
			}
			err = s.queryRows(
				`SELECT e.pane, e.tmux_incarnation, e.project, e.role
				 FROM workflow_events e
				 JOIN (SELECT pane, MAX(id) AS id FROM workflow_events
				       WHERE pane IS NOT NULL
				         AND pane IN (SELECT value FROM json_each(?))
				         AND `+paneAgentFilter+`
				       GROUP BY pane) latest ON latest.id = e.id
				 ORDER BY e.pane`, []any{encodedPanes}, func(rows *sql.Rows) error {
					for rows.Next() {
						var pane, project, role string
						var incarnation sql.NullString
						if err := rows.Scan(&pane, &incarnation, &project, &role); err != nil {
							return err
						}
						if !incarnation.Valid {
							result.NullIncarn++
							continue
						}
						if incarnation.String != *liveIncarnation {
							continue
						}
						result.Checked++
						paneCandidates = append(paneCandidates, StalenessCandidate{
							Transport: "tmux", Pane: pane, TmuxIncarnation: *liveIncarnation,
							Project: project, Role: role,
						})
					}
					return nil
				})
			if err != nil {
				return err
			}
		}

		if result.CodexSourceOK {
			byID := make(map[string]core.CodexThread, len(codexSnap.Threads))
			for _, thread := range codexSnap.Threads {
				byID[thread.ThreadID] = thread
			}
			idleIDs := make([]string, 0, len(byID))
			for id, thread := range byID {
				if thread.Status == "idle" {
					idleIDs = append(idleIDs, id)
				}
			}
			sort.Strings(idleIDs)
			encodedIdle, err := hubJSONList(idleIDs)
			if err != nil {
				return err
			}
			type codexGroupRow struct {
				session, project, role string
			}
			grouped := make([]codexGroupRow, 0)
			err = s.queryRows(
				`SELECT harness_session AS session, project, role, MAX(ts) AS lastTs
				 FROM workflow_events
				 WHERE emitter IN ('codex-stop','codex-permission','codex-userprompt') AND harness_session IS NOT NULL
				   AND harness_session IN (SELECT value FROM json_each(?))
				 GROUP BY harness_session, project ORDER BY lastTs DESC`, []any{encodedIdle}, func(rows *sql.Rows) error {
					for rows.Next() {
						var row codexGroupRow
						var lastTs string
						if err := rows.Scan(&row.session, &row.project, &row.role, &lastTs); err != nil {
							return err
						}
						grouped = append(grouped, row)
					}
					return nil
				})
			if err != nil {
				return err
			}
			records := make([]map[string]any, 0, len(grouped))
			for _, row := range grouped {
				thread, ok := byID[row.session]
				if !ok || thread.Status != "idle" {
					continue
				}
				records = append(records, map[string]any{"project": row.project, "session": row.session})
			}
			encodedRecords, err := hubJSONRecords(records)
			if err != nil {
				return err
			}
			suppressed := make(map[string]struct{}, len(records))
			err = s.queryRows(
				`SELECT json_extract(j.value, '$.project'), json_extract(j.value, '$.session')
				 FROM json_each(?) j
				 WHERE EXISTS (
				   SELECT 1 FROM workflow_events a
				   WHERE a.project = json_extract(j.value, '$.project')
				     AND a.harness_session = json_extract(j.value, '$.session')
				     AND a.type = 'attention-needed' AND a.emitter = 'codex-permission'
				     AND NOT EXISTS (
				       SELECT 1 FROM workflow_events t
				       WHERE t.project = json_extract(j.value, '$.project')
				         AND t.harness_session = json_extract(j.value, '$.session')
				         AND t.type = 'turn-started' AND t.id > a.id
				     )
				 )`, []any{encodedRecords}, func(rows *sql.Rows) error {
					for rows.Next() {
						var project, session string
						if err := rows.Scan(&project, &session); err != nil {
							return err
						}
						suppressed[project+"\x00"+session] = struct{}{}
					}
					return nil
				})
			if err != nil {
				return err
			}
			err = s.queryRows(
				`SELECT json_extract(j.value, '$.project'), json_extract(j.value, '$.session')
				 FROM json_each(?) j
				 WHERE EXISTS (
				   SELECT 1 FROM workflow_events s
				   WHERE s.project = json_extract(j.value, '$.project') AND s.type = 'run-started'
				     AND (s.harness_session = json_extract(j.value, '$.session')
				          OR json_extract(s.payload, '$.caller_session') = json_extract(j.value, '$.session'))
				     AND json_extract(s.payload, '$.caller') = 'codex'
				     AND NOT EXISTS (
				       SELECT 1 FROM workflow_events f
				       WHERE f.type = 'run-finished' AND f.run_id = s.run_id
				     )
				 )`, []any{encodedRecords}, func(rows *sql.Rows) error {
					for rows.Next() {
						var project, session string
						if err := rows.Scan(&project, &session); err != nil {
							return err
						}
						suppressed[project+"\x00"+session] = struct{}{}
					}
					return nil
				})
			if err != nil {
				return err
			}
			for _, row := range grouped {
				thread, ok := byID[row.session]
				if !ok || thread.Status != "idle" {
					continue
				}
				if _, skip := suppressed[row.project+"\x00"+row.session]; skip {
					continue
				}
				codexCandidates = append(codexCandidates, StalenessCandidate{
					Transport: "codex", ThreadID: row.session, Project: row.project, Role: row.role,
				})
			}
		}

		paneKeys := make([]string, 0, len(paneCandidates))
		seenPaneKeys := make(map[string]struct{}, len(paneCandidates))
		for _, candidate := range paneCandidates {
			key := core.PaneKey(candidate.Pane, candidate.TmuxIncarnation)
			if _, seen := seenPaneKeys[key]; seen {
				continue
			}
			seenPaneKeys[key] = struct{}{}
			paneKeys = append(paneKeys, key)
		}
		codexKeys := make([]string, 0, len(codexCandidates))
		seenCodexKeys := make(map[string]struct{}, len(codexCandidates))
		for _, candidate := range codexCandidates {
			if _, seen := seenCodexKeys[candidate.ThreadID]; seen {
				continue
			}
			seenCodexKeys[candidate.ThreadID] = struct{}{}
			codexKeys = append(codexKeys, candidate.ThreadID)
		}
		encodedPaneKeys, err := hubJSONList(paneKeys)
		if err != nil {
			return err
		}
		encodedCodexKeys, err := hubJSONList(codexKeys)
		if err != nil {
			return err
		}
		evidence := make(map[string]stalenessEvidenceIDs, len(paneKeys)+len(codexKeys))
		err = s.queryRows(
			`SELECT transport, session_key,
			        MAX(COALESCE(last_turn_start_id, 0)),
			        MAX(COALESCE(last_turn_stop_id, 0)),
			        MAX(COALESCE(last_event_id, 0))
			 FROM workflow_session_state
			 WHERE (transport = 'pane' AND session_key IN (SELECT value FROM json_each(?)))
			    OR (transport = 'codex' AND session_key IN (SELECT value FROM json_each(?)))
			 GROUP BY transport, session_key`,
			[]any{encodedPaneKeys, encodedCodexKeys}, func(rows *sql.Rows) error {
				for rows.Next() {
					var transport, key string
					var ids stalenessEvidenceIDs
					if err := rows.Scan(&transport, &key, &ids.startID, &ids.stopID, &ids.eventID); err != nil {
						return err
					}
					if ids.startID == 0 && ids.stopID == 0 && ids.eventID == 0 {
						continue
					}
					evidence[transport+"\x00"+key] = ids
				}
				return nil
			})
		if err != nil {
			return err
		}
		err = s.queryRows(
			`SELECT e.pane_key, MAX(e.id)
			 FROM workflow_events e
			 WHERE e.pane_key IN (SELECT value FROM json_each(?))
			   AND e.type IN ('tool-used', 'subagent-started', 'subagent-stopped')
			   AND `+paneAgentFilterFor("e.")+`
			 GROUP BY e.pane_key`, []any{encodedPaneKeys}, func(rows *sql.Rows) error {
				for rows.Next() {
					var key string
					var id int64
					if err := rows.Scan(&key, &id); err != nil {
						return err
					}
					evidenceKey := "pane\x00" + key
					ids := evidence[evidenceKey]
					if id > ids.eventID {
						ids.eventID = id
					}
					evidence[evidenceKey] = ids
				}
				return nil
			})
		if err != nil {
			return err
		}

		eventIDs := make([]int64, 0)
		seenEventIDs := make(map[int64]struct{})
		addEventID := func(id int64) {
			if id <= 0 {
				return
			}
			if _, seen := seenEventIDs[id]; seen {
				return
			}
			seenEventIDs[id] = struct{}{}
			eventIDs = append(eventIDs, id)
		}
		for _, candidate := range paneCandidates {
			ids := evidence["pane\x00"+core.PaneKey(candidate.Pane, candidate.TmuxIncarnation)]
			addEventID(maxInt64(ids.startID, ids.stopID))
			addEventID(ids.eventID)
		}
		for _, candidate := range codexCandidates {
			ids := evidence["codex\x00"+candidate.ThreadID]
			addEventID(maxInt64(ids.startID, ids.stopID))
			addEventID(ids.eventID)
		}
		sort.Slice(eventIDs, func(i, j int) bool { return eventIDs[i] < eventIDs[j] })
		encodedEventIDs, err := hubJSONList(eventIDs)
		if err != nil {
			return err
		}
		events := make(map[int64]stalenessEvent, len(eventIDs))
		err = s.queryRows(
			`SELECT id, type, ts, COALESCE(payload, '')
			 FROM workflow_events WHERE id IN (SELECT value FROM json_each(?))`,
			[]any{encodedEventIDs}, func(rows *sql.Rows) error {
				for rows.Next() {
					var id int64
					var event stalenessEvent
					if err := rows.Scan(&id, &event.eventType, &event.ts, &event.payload); err != nil {
						return err
					}
					events[id] = event
				}
				return nil
			})
		if err != nil {
			return err
		}
		for _, candidate := range paneCandidates {
			ids := evidence["pane\x00"+core.PaneKey(candidate.Pane, candidate.TmuxIncarnation)]
			if stale := stalenessCandidate(candidate, ids, events, nowMs); stale != nil {
				result.Candidates = append(result.Candidates, *stale)
			}
		}
		for _, candidate := range codexCandidates {
			ids := evidence["codex\x00"+candidate.ThreadID]
			if stale := stalenessCandidate(candidate, ids, events, nowMs); stale != nil {
				result.Candidates = append(result.Candidates, *stale)
			}
		}
		return nil
	})
	return result, err
}

// MaybeInsertStalenessAlert revalidates a candidate and inserts one deduped alert.
func MaybeInsertStalenessAlert(ctx context.Context, writer *DbWriter, c StalenessCandidate, now time.Time, webhookEnabled, classifierEnabled bool) (bool, error) {
	inserted := false
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		inserted, err = maybeInsertStalenessAlertTx(ctx, tx, c, now, webhookEnabled, classifierEnabled)
		return err
	})
	return inserted, err
}

func maybeInsertStalenessAlertTx(ctx context.Context, tx *Tx, c StalenessCandidate, now time.Time, webhookEnabled, classifierEnabled bool) (bool, error) {
	afk, err := getAfkEnabledTx(ctx, tx)
	if err != nil || !afk {
		return false, err
	}
	if c.Transport == "codex" {
		pendingAttention, runInFlight, err := codexCurrentCorrelationTx(ctx, tx, c.Project, c.ThreadID)
		if err != nil {
			return false, err
		}
		if pendingAttention || runInFlight {
			return false, nil
		}
		if c.Reason == "no-signal" {
			var stillLast int64
			err := tx.QueryRowContext(ctx,
				`SELECT id FROM workflow_events
				 WHERE harness_session = ? AND emitter IN ('codex-stop','codex-permission','codex-userprompt')
				 ORDER BY id DESC LIMIT 1`, c.ThreadID).Scan(&stillLast)
			if errors.Is(err, sql.ErrNoRows) || (err == nil && stillLast != c.ReferenceEventID) {
				return false, nil
			}
			if err != nil {
				return false, err
			}
		} else {
			var stillTs int64
			err := tx.QueryRowContext(ctx,
				"SELECT id FROM workflow_events WHERE harness_session = ? AND type = 'turn-stopped' AND emitter = 'codex-stop' ORDER BY id DESC LIMIT 1", c.ThreadID).Scan(&stillTs)
			if errors.Is(err, sql.ErrNoRows) || (err == nil && stillTs != c.ReferenceEventID) {
				return false, nil
			}
			if err != nil {
				return false, err
			}
			var laterStart int
			err = tx.QueryRowContext(ctx,
				"SELECT 1 FROM workflow_events WHERE harness_session = ? AND type = 'turn-started' AND emitter = 'codex-userprompt' AND id > ? LIMIT 1",
				c.ThreadID, c.ReferenceEventID).Scan(&laterStart)
			if err != nil && !errors.Is(err, sql.ErrNoRows) {
				return false, err
			}
			if err == nil {
				return false, nil
			}
		}
		already, err := hasStalenessAlertTx(ctx, tx, "harness_session = ?", c.ThreadID, c.Reason, c.ReferenceEventID)
		if err != nil || already {
			return false, err
		}
		harness := c.ThreadID
		_, err = insertWorkflowEventTx(ctx, tx, core.IngressEvent{
			Type: "attention-needed", Emitter: "jaxos", Source: "deterministic",
			Role: c.Role, Project: c.Project, Payload: c.Payload, HarnessSession: &harness,
		}, webhookEnabled, classifierEnabled, now)
		return err == nil, err
	}

	pending, err := hasOpenQuestionTx(ctx, tx, c.Pane, c.TmuxIncarnation, true)
	if err != nil {
		return false, err
	}
	if pending {
		return false, nil
	}
	key := core.PaneKey(c.Pane, c.TmuxIncarnation)
	if c.Reason == "no-signal" {
		var stillLast int64
		err := tx.QueryRowContext(ctx,
			"SELECT id FROM workflow_events WHERE pane_key = ? AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&stillLast)
		if errors.Is(err, sql.ErrNoRows) || (err == nil && stillLast != c.ReferenceEventID) {
			return false, nil
		}
		if err != nil {
			return false, err
		}
	} else {
		var stillTs int64
		err := tx.QueryRowContext(ctx,
			"SELECT id FROM workflow_events WHERE pane_key = ? AND type = 'turn-stopped' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&stillTs)
		if errors.Is(err, sql.ErrNoRows) || (err == nil && stillTs != c.ReferenceEventID) {
			return false, nil
		}
		if err != nil {
			return false, err
		}
		var laterStart int
		err = tx.QueryRowContext(ctx,
			"SELECT 1 FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND "+paneAgentFilter+" AND id > ? LIMIT 1",
			key, c.ReferenceEventID).Scan(&laterStart)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return false, err
		}
		if err == nil {
			return false, nil
		}
	}
	already, err := hasStalenessAlertTx(ctx, tx, "pane_key = ?", key, c.Reason, c.ReferenceEventID)
	if err != nil || already {
		return false, err
	}
	pane, incarnation := c.Pane, c.TmuxIncarnation
	_, err = insertWorkflowEventTx(ctx, tx, core.IngressEvent{
		Type: "attention-needed", Emitter: "jaxos", Source: "deterministic",
		Role: c.Role, Project: c.Project, Payload: c.Payload, Pane: &pane, TmuxIncarnation: &incarnation,
	}, webhookEnabled, classifierEnabled, now)
	return err == nil, err
}

type queryRower interface {
	QueryRowContext(ctx context.Context, query string, args ...any) *sql.Row
}

func codexCurrentCorrelationTx(ctx context.Context, q queryRower, project, threadID string) (pendingAttention, runInFlight bool, err error) {
	var found int
	err = q.QueryRowContext(ctx,
		`SELECT 1 FROM workflow_events a
		 WHERE a.project = ? AND a.harness_session = ? AND a.type = 'attention-needed' AND a.emitter = 'codex-permission'
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events t
		     WHERE t.project = ? AND t.harness_session = ? AND t.type = 'turn-started' AND t.id > a.id)
		 LIMIT 1`, project, threadID, project, threadID).Scan(&found)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return false, false, err
	}
	pendingAttention = err == nil

	err = q.QueryRowContext(ctx,
		`SELECT 1 FROM workflow_events s
		 WHERE s.project = ? AND s.type = 'run-started'
		   AND (s.harness_session = ? OR json_extract(s.payload, '$.caller_session') = ?)
		   AND json_extract(s.payload, '$.caller') = 'codex'
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id)
		 LIMIT 1`, project, threadID, threadID).Scan(&found)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return false, false, err
	}
	runInFlight = err == nil
	return pendingAttention, runInFlight, nil
}

func hasStalenessAlertTx(ctx context.Context, tx *Tx, where, value, reason string, referenceID int64) (bool, error) {
	var payloadRaw sql.NullString
	err := tx.QueryRowContext(ctx,
		`SELECT payload FROM workflow_events WHERE `+where+` AND emitter = 'jaxos' AND type = 'attention-needed'
		   AND json_extract(payload, '$.reason') = ? ORDER BY id DESC LIMIT 1`, value, reason).Scan(&payloadRaw)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	var payload map[string]any
	if json.Unmarshal([]byte(payloadRaw.String), &payload) != nil {
		return false, nil
	}
	reference, ok := payload["reference_event_id"].(float64)
	return ok && int64(reference) == referenceID, nil
}

func capsuleStale(id int64, ts, payload string, nowMs float64) (*staleBody, bool) {
	var capsule struct {
		CapsuleStatus  string  `json:"capsule_status"`
		CapsuleMinutes float64 `json:"capsule_minutes"`
		HasMinutes     bool
	}
	if err := json.Unmarshal([]byte(payload), &capsule); err != nil {
		return nil, true
	}
	var raw map[string]any
	_ = json.Unmarshal([]byte(payload), &raw)
	if _, ok := raw["capsule_minutes"].(float64); ok {
		capsule.HasMinutes = true
	}
	switch capsule.CapsuleStatus {
	case "done", "needs_input", "blocked":
		return nil, true
	case "waiting":
		if !capsule.HasMinutes {
			return nil, false
		}
		n := capsule.CapsuleMinutes
		declared, err := time.Parse(time.RFC3339, ts)
		if err != nil {
			return nil, true
		}
		deadline := float64(declared.UnixMilli()) + (n*60+math.Max(120, n*60*0.2))*1000
		if !(nowMs > deadline) {
			return nil, true
		}
		return &staleBody{
			Reason: "possibly-stuck", ReferenceEventID: id,
			Payload: map[string]any{
				"reason": "possibly-stuck", "capsule_minutes": n, "declared_at": ts,
				"overdue_by_s":       math.Round((nowMs - deadline) / 1000),
				"reference_event_id": id,
			},
		}, false
	}
	return nil, false
}

func quietStale(id int64, ts string, nowMs float64) *staleBody {
	declared, err := time.Parse(time.RFC3339, ts)
	if err != nil {
		return nil
	}
	quietForMs := nowMs - float64(declared.UnixMilli())
	if !(quietForMs > 120*60*1000) {
		return nil
	}
	return &staleBody{
		Reason: "no-signal", ReferenceEventID: id,
		Payload: map[string]any{
			"reason": "no-signal", "since": ts, "quiet_for_s": math.Round(quietForMs / 1000),
			"reference_event_id": id,
		},
	}
}
