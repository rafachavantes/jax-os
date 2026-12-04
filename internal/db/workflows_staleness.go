package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"math"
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

// EvaluateStaleness runs the tmux and Codex halves of the quiet-agent check.
func EvaluateStaleness(ctx context.Context, writer *DbWriter, now time.Time, livePaneIDs map[string]struct{}, liveIncarnation *string, codexSnap *core.CodexSnapshot, tmuxSourceOk, webhookEnabled, classifierEnabled bool) (StalenessResult, error) {
	result := StalenessResult{CodexSourceOK: codexSnap != nil && codexSnap.Ok, TmuxSourceOK: tmuxSourceOk}
	nowMs := float64(now.UnixMilli())
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		if liveIncarnation != nil {
			panes, err := queryStrings(ctx, tx, "SELECT DISTINCT pane FROM workflow_events WHERE pane IS NOT NULL AND "+paneAgentFilter)
			if err != nil {
				return err
			}
			for _, pane := range panes {
				if _, live := livePaneIDs[pane]; !live {
					continue
				}
				var incarnation sql.NullString
				var project, role string
				err := tx.QueryRowContext(ctx,
					"SELECT tmux_incarnation, project, role FROM workflow_events WHERE pane = ? AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", pane).
					Scan(&incarnation, &project, &role)
				if errors.Is(err, sql.ErrNoRows) {
					continue
				}
				if err != nil {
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
				key := core.PaneKey(pane, *liveIncarnation)
				var tsID int64
				var tsRaw string
				var payloadRaw sql.NullString
				tsErr := tx.QueryRowContext(ctx,
					"SELECT id, ts, payload FROM workflow_events WHERE pane_key = ? AND type = 'turn-stopped' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).
					Scan(&tsID, &tsRaw, &payloadRaw)
				var startedID int64
				startErr := tx.QueryRowContext(ctx,
					"SELECT id FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).Scan(&startedID)
				if tsErr != nil && !errors.Is(tsErr, sql.ErrNoRows) {
					return tsErr
				}
				if startErr != nil && !errors.Is(startErr, sql.ErrNoRows) {
					return startErr
				}
				superseded := startErr == nil && (tsErr != nil || startedID > tsID)
				if !superseded && tsErr == nil {
					verdict, settled := capsuleStale(tsID, tsRaw, payloadRaw.String, nowMs)
					if settled || verdict != nil {
						if verdict != nil {
							result.Candidates = append(result.Candidates, StalenessCandidate{
								Transport: "tmux", Pane: pane, TmuxIncarnation: *liveIncarnation,
								Project: project, Role: role, Reason: verdict.Reason,
								ReferenceEventID: verdict.ReferenceEventID, Payload: verdict.Payload,
							})
						}
						continue
					}
				}
				var lastID int64
				var lastTs string
				if err := tx.QueryRowContext(ctx,
					"SELECT id, ts FROM workflow_events WHERE pane_key = ? AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1", key).
					Scan(&lastID, &lastTs); err != nil {
					return err
				}
				if quiet := quietStale(lastID, lastTs, nowMs); quiet != nil {
					result.Candidates = append(result.Candidates, StalenessCandidate{
						Transport: "tmux", Pane: pane, TmuxIncarnation: *liveIncarnation,
						Project: project, Role: role, Reason: quiet.Reason,
						ReferenceEventID: quiet.ReferenceEventID, Payload: quiet.Payload,
					})
				}
			}
		}

		if result.CodexSourceOK {
			byID := make(map[string]core.CodexThread, len(codexSnap.Threads))
			for _, thread := range codexSnap.Threads {
				byID[thread.ThreadID] = thread
			}
			rows, err := tx.QueryContext(ctx,
				`SELECT harness_session AS session, project, role, MAX(ts) AS lastTs
				 FROM workflow_events
				 WHERE emitter IN ('codex-stop','codex-permission','codex-userprompt') AND harness_session IS NOT NULL
				 GROUP BY harness_session, project ORDER BY lastTs DESC`)
			if err != nil {
				return err
			}
			var sessions []struct {
				Session, Project, Role, LastTs string
			}
			for rows.Next() {
				var item struct {
					Session, Project, Role, LastTs string
				}
				if err := rows.Scan(&item.Session, &item.Project, &item.Role, &item.LastTs); err != nil {
					_ = rows.Close()
					return err
				}
				sessions = append(sessions, item)
			}
			if err := rows.Close(); err != nil {
				return err
			}
			for _, row := range sessions {
				thread, ok := byID[row.Session]
				if !ok || thread.Status != "idle" {
					continue
				}
				pendingAttention, runInFlight, err := codexCurrentCorrelationTx(ctx, tx, row.Project, row.Session)
				if err != nil {
					return err
				}
				if pendingAttention || runInFlight {
					continue
				}
				var tsID int64
				var tsRaw string
				var payloadRaw sql.NullString
				tsErr := tx.QueryRowContext(ctx,
					"SELECT id, ts, payload FROM workflow_events WHERE harness_session = ? AND type = 'turn-stopped' AND emitter = 'codex-stop' ORDER BY id DESC LIMIT 1", row.Session).
					Scan(&tsID, &tsRaw, &payloadRaw)
				var startedID int64
				startErr := tx.QueryRowContext(ctx,
					"SELECT id FROM workflow_events WHERE harness_session = ? AND type = 'turn-started' AND emitter = 'codex-userprompt' ORDER BY id DESC LIMIT 1", row.Session).Scan(&startedID)
				if tsErr != nil && !errors.Is(tsErr, sql.ErrNoRows) {
					return tsErr
				}
				if startErr != nil && !errors.Is(startErr, sql.ErrNoRows) {
					return startErr
				}
				superseded := startErr == nil && (tsErr != nil || startedID > tsID)
				if !superseded && tsErr == nil {
					verdict, settled := capsuleStale(tsID, tsRaw, payloadRaw.String, nowMs)
					if settled || verdict != nil {
						if verdict != nil {
							result.Candidates = append(result.Candidates, StalenessCandidate{
								Transport: "codex", ThreadID: row.Session, Project: row.Project, Role: row.Role,
								Reason: verdict.Reason, ReferenceEventID: verdict.ReferenceEventID, Payload: verdict.Payload,
							})
						}
						continue
					}
				}
				var lastID int64
				var lastTs string
				if err := tx.QueryRowContext(ctx,
					`SELECT id, ts FROM workflow_events
					 WHERE harness_session = ? AND emitter IN ('codex-stop','codex-permission','codex-userprompt')
					 ORDER BY id DESC LIMIT 1`, row.Session).Scan(&lastID, &lastTs); err != nil {
					return err
				}
				if quiet := quietStale(lastID, lastTs, nowMs); quiet != nil {
					result.Candidates = append(result.Candidates, StalenessCandidate{
						Transport: "codex", ThreadID: row.Session, Project: row.Project, Role: row.Role,
						Reason: quiet.Reason, ReferenceEventID: quiet.ReferenceEventID, Payload: quiet.Payload,
					})
				}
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

func codexCurrentCorrelationTx(ctx context.Context, tx *Tx, project, threadID string) (pendingAttention, runInFlight bool, err error) {
	var found int
	err = tx.QueryRowContext(ctx,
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

	err = tx.QueryRowContext(ctx,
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

func queryStrings(ctx context.Context, tx *Tx, query string, args ...any) ([]string, error) {
	rows, err := tx.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	out := make([]string, 0)
	for rows.Next() {
		var value string
		if err := rows.Scan(&value); err != nil {
			return nil, err
		}
		out = append(out, value)
	}
	return out, rows.Err()
}
