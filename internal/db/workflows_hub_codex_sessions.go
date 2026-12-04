package db

import (
	"context"
	"database/sql"
	"errors"

	"github.com/rafachavantes/jax-os/internal/core"
)

func lastCodexCapsule(ctx context.Context, reader *DbReader, project, threadID string) (*Capsule, error) {
	var rowID int64
	var rowTs string
	var payload sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT id, ts, payload FROM workflow_events
		 WHERE project = ? AND harness_session = ? AND type = 'turn-stopped' AND emitter = 'codex-stop'
		 ORDER BY id DESC LIMIT 1`, []any{project, threadID}, &rowID, &rowTs, &payload)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !payload.Valid || payload.String == "" {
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
	return capsuleFrom(status, p, rowID, rowTs, true), nil
}

func codexCurrentCorrelation(ctx context.Context, reader *DbReader, project, threadID string) (bool, bool, error) {
	var pending int
	err := queryRowScan(ctx, reader,
		`SELECT 1 FROM workflow_events a
		 WHERE a.project = ? AND a.harness_session = ? AND a.type = 'attention-needed' AND a.emitter = 'codex-permission'
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events t
		     WHERE t.project = ? AND t.harness_session = ? AND t.type = 'turn-started' AND t.id > a.id)
		 LIMIT 1`, []any{project, threadID, project, threadID}, &pending)
	pendingAttention := err == nil
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return false, false, err
	}
	var inFlight int
	err = queryRowScan(ctx, reader,
		`SELECT 1 FROM workflow_events s
		 WHERE s.project = ? AND s.type = 'run-started' AND s.harness_session = ?
		   AND json_extract(s.payload, '$.caller') = 'codex'
		   AND NOT EXISTS (
		     SELECT 1 FROM workflow_events f WHERE f.type = 'run-finished' AND f.run_id = s.run_id)
		 LIMIT 1`, []any{project, threadID}, &inFlight)
	runInFlight := err == nil
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return false, false, err
	}
	return pendingAttention, runInFlight, nil
}

// GetCodexSessions joins stored Codex sessions against the live runtime snapshot.
func GetCodexSessions(ctx context.Context, reader *DbReader, project string, snapshot *core.CodexSnapshot, nowMs int64) (CodexSessionsResult, error) {
	sourceOk := snapshot != nil && snapshot.Ok
	byID := make(map[string]core.CodexThread)
	if snapshot != nil && snapshot.Ok {
		for _, thread := range snapshot.Threads {
			byID[thread.ThreadID] = thread
		}
	}
	type storedSession struct{ session, lastTs string }
	stored := make([]storedSession, 0)
	err := queryRows(ctx, reader,
		`SELECT harness_session AS session, MAX(ts) AS lastTs FROM workflow_events
		 WHERE project = ? AND emitter IN ('codex-stop','codex-permission','codex-userprompt')
		   AND harness_session IS NOT NULL GROUP BY harness_session ORDER BY lastTs DESC`,
		[]any{project}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row storedSession
				if err := rows.Scan(&row.session, &row.lastTs); err != nil {
					return err
				}
				stored = append(stored, row)
			}
			return nil
		})
	if err != nil {
		return CodexSessionsResult{}, err
	}
	sessions := make([]HubCodexSession, 0, len(stored))
	for _, row := range stored {
		thread, hasThread := byID[row.session]
		capsule, err := lastCodexCapsule(ctx, reader, project, row.session)
		if err != nil {
			return CodexSessionsResult{}, err
		}
		pendingAttention, runInFlight, err := codexCurrentCorrelation(ctx, reader, project, row.session)
		if err != nil {
			return CodexSessionsResult{}, err
		}
		status := "unknown"
		activeFlags := []string{}
		attention := false
		working := false
		if hasThread {
			status = thread.Status
			if thread.ActiveFlags != nil {
				activeFlags = thread.ActiveFlags
			}
			if thread.Status == "active" {
				for _, flag := range thread.ActiveFlags {
					if flag == "waitingOnApproval" || flag == "waitingOnUserInput" {
						attention = true
						break
					}
				}
				working = !attention
			}
		}
		lastTs := row.lastTs
		subagentCount, err := openSubagentCountFor(ctx, reader, project, "harness_session = ?", []any{row.session}, nowMs)
		if err != nil {
			return CodexSessionsResult{}, err
		}
		sessions = append(sessions, HubCodexSession{
			ThreadID: row.session, Status: status, ActiveFlags: activeFlags, SourceOk: sourceOk,
			Working: working, Attention: attention, PendingAttention: pendingAttention,
			RunInFlight: runInFlight, Capsule: capsule, LastEventTs: &lastTs, SubagentCount: subagentCount,
		})
	}
	tracked := make(map[string]struct{}, len(stored))
	for _, row := range stored {
		tracked[row.session] = struct{}{}
	}
	untracked := false
	if snapshot != nil && snapshot.Ok {
		for _, thread := range snapshot.Threads {
			if thread.Owner != nil && *thread.Owner == project {
				if _, ok := tracked[thread.ThreadID]; !ok {
					untracked = true
					break
				}
			}
		}
	}
	return CodexSessionsResult{Sessions: sessions, SourceOk: sourceOk, Untracked: untracked}, nil
}
