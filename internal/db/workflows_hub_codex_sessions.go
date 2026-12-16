package db

import (
	"context"

	"github.com/rafachavantes/jax-os/internal/core"
)

// GetCodexSessions joins stored Codex sessions against the live runtime snapshot.
func GetCodexSessions(ctx context.Context, reader *DbReader, project string, snapshot *core.CodexSnapshot, nowMs int64) (CodexSessionsResult, error) {
	var result CodexSessionsResult
	err := withHubSnapshot(ctx, reader, func(s *hubSnapshot) error {
		evidence, err := loadHubSessionEvidence(s, []string{project}, LiveSnapshot{}, snapshot, nowMs, nil, false, true)
		if err != nil {
			return err
		}
		result = evidence.codexResultForProject(project)
		return nil
	})
	return result, err
}
