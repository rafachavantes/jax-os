package flow

import (
	"database/sql"
	"encoding/json"
	"path/filepath"
	"strings"

	_ "modernc.org/sqlite"
)

// Ledger helpers are STRICTLY read-only: they open mode=ro and never run
// migrations, so CLI reads never create or mutate the database.

type startedRow struct {
	Project string
	Role    string
	Payload map[string]any
}

type ledger struct {
	db *sql.DB
}

func openRO(path string) (*ledger, error) {
	conn, err := sql.Open("sqlite", "file:"+path+"?mode=ro&_pragma=busy_timeout(5000)")
	if err != nil {
		return nil, err
	}
	conn.SetMaxOpenConns(1)
	return &ledger{db: conn}, nil
}

func (l *ledger) Close() error { return l.db.Close() }

func decodePayload(s string) map[string]any {
	var m map[string]any
	if err := json.Unmarshal([]byte(s), &m); err != nil {
		return map[string]any{}
	}
	return m
}

func (l *ledger) LoadStarted(runID string) (*startedRow, error) {
	var project, role, payload string
	err := l.db.QueryRow(
		"SELECT project, role, payload FROM workflow_events WHERE run_id = ? AND type = 'run-started' LIMIT 1",
		runID,
	).Scan(&project, &role, &payload)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &startedRow{Project: project, Role: role, Payload: decodePayload(payload)}, nil
}

func (l *ledger) LoadFinished(runID string) (map[string]any, error) {
	var payload string
	err := l.db.QueryRow(
		"SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1",
		runID,
	).Scan(&payload)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return decodePayload(payload), nil
}

func (l *ledger) HasFinished(runID string) (bool, error) {
	var one int
	err := l.db.QueryRow(
		"SELECT 1 FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", runID,
	).Scan(&one)
	if err == sql.ErrNoRows {
		return false, nil
	}
	return err == nil, err
}

func (l *ledger) LatestBuilderAttempt(project, repo, branch string) (string, error) {
	rows, err := l.db.Query(
		"SELECT run_id, payload FROM workflow_events WHERE project = ? AND role = 'builder' AND type = 'run-started' ORDER BY ts DESC, id DESC",
		project,
	)
	if err != nil {
		return "", err
	}
	defer func() { _ = rows.Close() }()
	repoResolved := ResolveLoose(repo)
	for rows.Next() {
		var runID, payload string
		if err := rows.Scan(&runID, &payload); err != nil {
			return "", err
		}
		m := decodePayload(payload)
		payloadRepo, _ := m["repo"].(string)
		if payloadRepo == "" || ResolveLoose(payloadRepo) != repoResolved {
			continue
		}
		if target, _ := m["target"].(string); target == branch {
			return runID, nil
		}
	}
	return "", rows.Err()
}

// BuilderAttempt describes one builder run-started row for a branch.
type BuilderAttempt struct {
	RunID    string
	Session  string
	Finished bool
}

// ListBuilderAttempts returns every builder run for (project, repo, branch),
// newest first, with its finished state from workflow_events.
func (l *ledger) ListBuilderAttempts(project, repo, branch string) ([]BuilderAttempt, error) {
	rows, err := l.db.Query(
		"SELECT run_id, payload FROM workflow_events WHERE project = ? AND role = 'builder' AND type = 'run-started' ORDER BY ts DESC, id DESC",
		project,
	)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	wantRepo := ResolveLoose(repo)
	var matched []BuilderAttempt
	for rows.Next() {
		var runID, payload string
		if err := rows.Scan(&runID, &payload); err != nil {
			return nil, err
		}
		decoded := decodePayload(payload)
		payloadRepo := strValue(decoded, "repo")
		payloadBranch := strValue(decoded, "target")
		if payloadBranch == "" {
			payloadBranch = strValue(decoded, "branch")
		}
		if payloadRepo == "" || ResolveLoose(payloadRepo) != wantRepo || payloadBranch != branch {
			continue
		}
		matched = append(matched, BuilderAttempt{
			RunID:   runID,
			Session: strValue(decoded, "session"),
		})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	for i := range matched {
		finished, err := l.HasFinished(matched[i].RunID)
		if err != nil {
			return nil, err
		}
		matched[i].Finished = finished
	}
	return matched, nil
}

// LatestDiffReview returns the newest diff review of (project, repo, branch).
func (l *ledger) LatestDiffReview(project, repo, branch string) (string, error) {
	rows, err := l.db.Query(
		"SELECT run_id, payload FROM workflow_events WHERE project = ? AND role = 'reviewer' AND type = 'run-started' ORDER BY ts DESC, id DESC",
		project,
	)
	if err != nil {
		return "", err
	}
	defer func() { _ = rows.Close() }()
	repoResolved := ResolveLoose(repo)
	for rows.Next() {
		var runID, payload string
		if err := rows.Scan(&runID, &payload); err != nil {
			return "", err
		}
		m := decodePayload(payload)
		if strValue(m, "kind") != "diff" || strValue(m, "target") != branch {
			continue
		}
		if ResolveLoose(strValue(m, "repo")) != repoResolved {
			continue
		}
		return runID, nil
	}
	return "", rows.Err()
}

func (l *ledger) FindRecordedPR(project, branch string) (map[string]any, error) {
	rows, err := l.db.Query(
		"SELECT payload FROM workflow_events WHERE type = 'pr-opened' AND project = ? ORDER BY ts DESC, id DESC",
		project,
	)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			return nil, err
		}
		m := decodePayload(payload)
		if strValue(m, "branch") == branch {
			return m, nil
		}
	}
	return nil, rows.Err()
}

func (l *ledger) FindLatestReleasePR(project, repoSlug string) (map[string]any, error) {
	rows, err := l.db.Query(
		"SELECT payload FROM workflow_events WHERE type = 'pr-opened' AND project = ? ORDER BY ts DESC, id DESC",
		project,
	)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			return nil, err
		}
		m := decodePayload(payload)
		if strValue(m, "kind") == "release" && strValue(m, "repo") == repoSlug {
			return m, nil
		}
	}
	return nil, rows.Err()
}

func (l *ledger) DiffReviewNode(repo, runID string) map[string]any {
	runDir, ok := SafeRunSubpath(repo, "runs", runID, "")
	if !ok {
		return nil
	}
	manifestPath := filepath.Join(runDir, "manifest.json")
	if !Contained(manifestPath, runDir) {
		return nil
	}
	raw, ok := ReadCappedNoFollow(manifestPath, 1<<20)
	if !ok {
		return nil
	}
	var manifest map[string]any
	if err := json.Unmarshal(raw, &manifest); err != nil || strValue(manifest, "kind") != "diff" {
		return nil
	}
	var startedPayload string
	err := l.db.QueryRow(
		"SELECT payload FROM workflow_events WHERE run_id = ? AND role = 'reviewer' AND type = 'run-started' LIMIT 1",
		runID,
	).Scan(&startedPayload)
	if err != nil {
		return nil
	}
	started := decodePayload(startedPayload)
	if strValue(started, "kind") != "diff" {
		return nil
	}
	var finishedPayload sql.NullString
	_ = l.db.QueryRow(
		"SELECT payload FROM workflow_events WHERE run_id = ? AND role = 'reviewer' AND type = 'run-finished' LIMIT 1",
		runID,
	).Scan(&finishedPayload)
	var finished map[string]any
	if finishedPayload.Valid {
		finished = decodePayload(finishedPayload.String)
	}
	builderRunID := strValue(manifest, "builder_run_id")
	builderTarget := ""
	if builderRunID != "" {
		var bPayload string
		if err := l.db.QueryRow(
			"SELECT payload FROM workflow_events WHERE run_id = ? AND role = 'builder' AND type = 'run-started' LIMIT 1",
			builderRunID,
		).Scan(&bPayload); err == nil {
			builderTarget = strValue(decodePayload(bPayload), "target")
		}
	}
	contractStatus, verdict := "", ""
	if finished != nil {
		contractStatus = strValue(finished, "contract_status")
		verdict = strValue(finished, "verdict")
	}
	return map[string]any{
		"run_id": runID, "target": strValue(started, "target"), "builder_target": builderTarget,
		"base_sha": strValue(manifest, "base_sha"), "head_sha": strValue(manifest, "head_sha"),
		"since_review_run_id": strValue(manifest, "since_review_run_id"),
		"contract_status":     contractStatus, "verdict": verdict,
	}
}

// ReviewChain walks since_review_run_id backward from startRunID, returning the
// chain root-first, or a (kind, runID) error pair.
func (l *ledger) ReviewChain(repo, startRunID string) ([]map[string]any, string, string) {
	var chain []map[string]any
	seen := map[string]bool{}
	current := startRunID
	for {
		if seen[current] {
			return nil, "cycle", current
		}
		if len(chain) >= 32 {
			return nil, "depth", current
		}
		seen[current] = true
		node := l.DiffReviewNode(repo, current)
		if node == nil {
			return nil, "missing", current
		}
		chain = append(chain, node)
		next := strValue(node, "since_review_run_id")
		if next == "" {
			break
		}
		current = next
	}
	for i, j := 0, len(chain)-1; i < j; i, j = i+1, j-1 {
		chain[i], chain[j] = chain[j], chain[i]
	}
	return chain, "", ""
}

func (l *ledger) LatestReviewManifest(reviewID string) (string, error) {
	row := l.db.QueryRow(
		"SELECT payload FROM workflow_events WHERE run_id = ? AND role = 'reviewer' AND type = 'run-started' LIMIT 1",
		reviewID,
	)
	var payload string
	if err := row.Scan(&payload); err != nil {
		return "", err
	}
	return payload, nil
}

func isHexSHA(s string) bool {
	if len(s) != 40 {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}

func splitRepoSlug(slug string) (string, string) {
	parts := strings.SplitN(slug, "/", 2)
	if len(parts) != 2 {
		return "", ""
	}
	return parts[0], parts[1]
}
