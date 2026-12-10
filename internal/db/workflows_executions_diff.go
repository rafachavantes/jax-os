package db

import (
	"context"
	"database/sql"

	"github.com/rafachavantes/jax-os/internal/core"
)

// RunDiffMeta summarizes the workflow_events lifecycle facts needed to resolve
// a pinned run diff without scanning unrelated runs.
type RunDiffMeta struct {
	RunID    string
	Project  string
	Kind     string // "build" | "diff" | "spec" | "plan" | "merge" | ""
	Role     string // from workflow_events.role column on latest lifecycle row
	Target   string // branch name for build/diff runs (from run-started payload)
	HeadSHA  string // from latest run-finished payload when present (40-hex validated)
	Finished bool   // true if a run-finished row exists for (project, runID)
}

func isLowerHex40(s string) bool {
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// GetRunDiffMeta returns single-run lifecycle metadata for (project, runID)
// using the workflow_events_executions partial index. Returns (nil, nil) when
// no matching lifecycle rows exist.
func GetRunDiffMeta(ctx context.Context, reader *DbReader, project, runID string) (*RunDiffMeta, error) {
	if reader == nil || project == "" || runID == "" {
		return nil, nil
	}
	meta := &RunDiffMeta{
		RunID:   runID,
		Project: project,
	}
	foundAny := false
	seenStart := false
	seenFinish := false

	err := queryRows(ctx, reader,
		`SELECT type, role, emitter, payload
		 FROM workflow_events
		 WHERE project = ? AND run_id = ? AND run_id IS NOT NULL AND type IN ('run-started', 'run-finished')
		 ORDER BY id DESC`,
		[]any{project, runID},
		func(rows *sql.Rows) error {
			for rows.Next() {
				var eventType, role, emitter string
				var payload sql.NullString
				if err := rows.Scan(&eventType, &role, &emitter, &payload); err != nil {
					return err
				}
				if eventType == "run-started" && emitter == "jaxos" {
					continue
				}
				if !foundAny {
					foundAny = true
					meta.Role = role
				}
				switch eventType {
				case "run-started":
					if seenStart {
						continue
					}
					seenStart = true
					if payload.Valid {
						p := core.ProjectPayload("run-started", parseStoredPayload(payload.String))
						if raw, ok := p["kind"].(string); ok {
							for _, candidate := range core.RunKinds {
								if raw == candidate {
									meta.Kind = candidate
									break
								}
							}
						}
						if raw, ok := p["target"].(string); ok && raw != "" && len(raw) <= core.WorkflowLimitTarget && !hasControlChars(raw) {
							meta.Target = raw
						}
					}
				case "run-finished":
					meta.Finished = true
					if seenFinish {
						continue
					}
					seenFinish = true
					if payload.Valid {
						p := core.ProjectPayload("run-finished", parseStoredPayload(payload.String))
						if raw, ok := p["head_sha"].(string); ok && isLowerHex40(raw) {
							meta.HeadSHA = raw
						}
					}
				}
			}
			return rows.Err()
		},
	)
	if err != nil {
		return nil, err
	}
	if !foundAny {
		return nil, nil
	}
	return meta, nil
}
