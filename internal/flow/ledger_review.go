package flow

import (
	"database/sql"
)

// BuilderRunRows returns the builder run-started payload, run-finished payload and
// project of a run id; either payload may be nil.
func (l *ledger) BuilderRunRows(runID string) (map[string]any, map[string]any, string, error) {
	var project, startedPayload string
	err := l.db.QueryRow(
		`SELECT s.project, s.payload
		 FROM workflow_run_state r JOIN workflow_events s ON s.id = r.first_start_id
		 WHERE r.run_id = ? AND s.role = 'builder' ORDER BY s.id LIMIT 1`,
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
		`SELECT f.payload FROM workflow_run_state r JOIN workflow_events f ON f.id = r.latest_finish_id
		 WHERE r.run_id = ? AND f.role = 'builder' ORDER BY f.id DESC LIMIT 1`,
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
		`SELECT s.role, s.payload
		 FROM workflow_run_state r JOIN workflow_events s ON s.id = r.first_start_id
		 WHERE r.run_id = ? ORDER BY s.id LIMIT 1`,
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
		`SELECT s.run_id, s.payload,
		   (SELECT f.payload FROM workflow_run_state r JOIN workflow_events f ON f.id = r.latest_finish_id
		    WHERE r.run_id = s.run_id AND f.role = 'reviewer' ORDER BY f.id DESC LIMIT 1),
		   (SELECT f.ts FROM workflow_run_state r JOIN workflow_events f ON f.id = r.latest_finish_id
		    WHERE r.run_id = s.run_id AND f.role = 'reviewer' ORDER BY f.id DESC LIMIT 1)
		 FROM workflow_events s
		 WHERE s.project = ? AND s.role = 'reviewer' AND s.type = 'run-started'
		 ORDER BY s.ts`,
		project,
	)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	var out []DiffReviewRow
	for rows.Next() {
		var runID, payload string
		var finishedPayload, finishedTS sql.NullString
		if err := rows.Scan(&runID, &payload, &finishedPayload, &finishedTS); err != nil {
			return nil, err
		}
		started := decodePayload(payload)
		if strValue(started, "kind") != "diff" || strValue(started, "target") != branch {
			continue
		}
		row := DiffReviewRow{RunID: runID, Session: strValue(started, "session"), FinishedTS: finishedTS}
		if finishedTS.Valid {
			row.Finished = decodePayload(finishedPayload.String)
		}
		out = append(out, row)
	}
	return out, rows.Err()
}

// PreviousOKReview returns the most recent other finished-ok review of the same identity.
func (l *ledger) PreviousOKReview(project, kind, target, runID string) (string, error) {
	rows, err := l.db.Query(
		`SELECT s.run_id, s.ts, s.payload,
		   (SELECT f.payload FROM workflow_run_state r JOIN workflow_events f ON f.id = r.latest_finish_id
		    WHERE r.run_id = s.run_id AND f.role = 'reviewer' ORDER BY f.id DESC LIMIT 1)
		 FROM workflow_events s
		 WHERE s.project = ? AND s.role = 'reviewer' AND s.type = 'run-started'
		 ORDER BY s.ts`,
		project,
	)
	if err != nil {
		return "", err
	}
	defer func() { _ = rows.Close() }()
	bestRunID, bestTS := "", ""
	for rows.Next() {
		var id, ts, payload string
		var finishedPayload sql.NullString
		if err := rows.Scan(&id, &ts, &payload, &finishedPayload); err != nil {
			return "", err
		}
		if id == runID {
			continue
		}
		started := decodePayload(payload)
		if strValue(started, "kind") != kind || strValue(started, "target") != target {
			continue
		}
		if !finishedPayload.Valid {
			continue
		}
		finished := decodePayload(finishedPayload.String)
		if strValue(finished, "contract_status") != "ok" {
			continue
		}
		if bestRunID == "" || ts > bestTS {
			bestRunID, bestTS = id, ts
		}
	}
	return bestRunID, rows.Err()
}
