package flow

import (
	"database/sql"
)

// BuilderRunRows returns the builder run-started payload, run-finished payload and
// project of a run id; either payload may be nil.
func (l *ledger) BuilderRunRows(runID string) (map[string]any, map[string]any, string, error) {
	var project, startedPayload string
	err := l.db.QueryRow(
		"SELECT project, payload FROM workflow_events WHERE run_id = ? AND role = 'builder' AND type = 'run-started' LIMIT 1",
		runID,
	).Scan(&project, &startedPayload)
	if err == sql.ErrNoRows {
		return nil, nil, "", nil
	}
	if err != nil {
		return nil, nil, "", err
	}
	var finishedPayload sql.NullString
	err = l.db.QueryRow(
		"SELECT payload FROM workflow_events WHERE run_id = ? AND role = 'builder' AND type = 'run-finished' LIMIT 1",
		runID,
	).Scan(&finishedPayload)
	if err != nil && err != sql.ErrNoRows {
		return nil, nil, "", err
	}
	started := decodePayload(startedPayload)
	if finishedPayload.Valid {
		return started, decodePayload(finishedPayload.String), project, nil
	}
	return started, nil, project, nil
}

// AnyStartedRow returns the first run-started row of a run id regardless of role.
func (l *ledger) AnyStartedRow(runID string) (string, map[string]any, bool, error) {
	var role, payload string
	err := l.db.QueryRow(
		"SELECT role, payload FROM workflow_events WHERE run_id = ? AND type = 'run-started' LIMIT 1",
		runID,
	).Scan(&role, &payload)
	if err == sql.ErrNoRows {
		return "", nil, false, nil
	}
	if err != nil {
		return "", nil, false, err
	}
	return role, decodePayload(payload), true, nil
}

// DiffReviewRow is one diff review of a branch.
type DiffReviewRow struct {
	RunID      string
	Session    string
	Finished   map[string]any
	FinishedTS sql.NullString
}

// DiffReviewsForBranch returns every diff review of (project, branch), oldest first.
func (l *ledger) DiffReviewsForBranch(project, branch string) ([]DiffReviewRow, error) {
	rows, err := l.db.Query(
		"SELECT run_id, payload FROM workflow_events WHERE project = ? AND role = 'reviewer' AND type = 'run-started' ORDER BY ts",
		project,
	)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	type startedRow struct {
		runID   string
		payload map[string]any
	}
	var matched []startedRow
	for rows.Next() {
		var runID, payload string
		if err := rows.Scan(&runID, &payload); err != nil {
			return nil, err
		}
		started := decodePayload(payload)
		if strValue(started, "kind") != "diff" || strValue(started, "target") != branch {
			continue
		}
		matched = append(matched, startedRow{runID: runID, payload: started})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	var out []DiffReviewRow
	for _, started := range matched {
		row := DiffReviewRow{RunID: started.runID, Session: strValue(started.payload, "session")}
		var finishedPayload string
		err := l.db.QueryRow(
			"SELECT ts, payload FROM workflow_events WHERE run_id = ? AND role = 'reviewer' AND type = 'run-finished' LIMIT 1",
			started.runID,
		).Scan(&row.FinishedTS, &finishedPayload)
		if err == nil {
			row.Finished = decodePayload(finishedPayload)
		} else if err != sql.ErrNoRows {
			return nil, err
		}
		out = append(out, row)
	}
	return out, nil
}

// PreviousOKReview returns the most recent other finished-ok review of the same identity.
func (l *ledger) PreviousOKReview(project, kind, target, runID string) (string, error) {
	rows, err := l.db.Query(
		"SELECT run_id, ts, payload FROM workflow_events WHERE project = ? AND role = 'reviewer' AND type = 'run-started' ORDER BY ts",
		project,
	)
	if err != nil {
		return "", err
	}
	defer func() { _ = rows.Close() }()
	type candidate struct {
		id string
		ts string
	}
	var candidates []candidate
	for rows.Next() {
		var id, ts, payload string
		if err := rows.Scan(&id, &ts, &payload); err != nil {
			return "", err
		}
		if id == runID {
			continue
		}
		started := decodePayload(payload)
		if strValue(started, "kind") != kind || strValue(started, "target") != target {
			continue
		}
		candidates = append(candidates, candidate{id: id, ts: ts})
	}
	if err := rows.Err(); err != nil {
		return "", err
	}
	bestRunID, bestTS := "", ""
	for _, candidate := range candidates {
		var finishedPayload string
		err := l.db.QueryRow(
			"SELECT payload FROM workflow_events WHERE run_id = ? AND role = 'reviewer' AND type = 'run-finished' LIMIT 1",
			candidate.id,
		).Scan(&finishedPayload)
		if err != nil {
			continue
		}
		finished := decodePayload(finishedPayload)
		if strValue(finished, "contract_status") != "ok" {
			continue
		}
		if bestRunID == "" || candidate.ts > bestTS {
			bestRunID, bestTS = candidate.id, candidate.ts
		}
	}
	return bestRunID, nil
}
