package db

import "database/sql"

type hubTelemetryRow struct {
	ID      int64
	Ts      string
	Project string
	Type    string
	Emitter string
	PaneKey sql.NullString
	Harness sql.NullString
	AgentID sql.NullString
}

type hubPaneHarnessCountKey struct {
	project string
	paneKey string
	harness string
}

type hubSubagentCounts struct {
	paneAll     map[hubSessionKey]int
	paneHarness map[hubPaneHarnessCountKey]int
	thread      map[hubSessionKey]int
}

func (c hubSubagentCounts) forPane(project, paneKey string, harness *string) int {
	if harness != nil {
		return c.paneHarness[hubPaneHarnessCountKey{project: project, paneKey: paneKey, harness: *harness}]
	}
	return c.paneAll[hubSessionKey{project: project, key: paneKey}]
}

func (c hubSubagentCounts) forThread(project, threadID string) int {
	return c.thread[hubSessionKey{project: project, key: threadID}]
}

type hubSubagentScopeKey struct {
	project string
	key     string
	harness string
	agent   string
}

// computeHubSubagentCounts folds retained subagent telemetry into the same
// per-pane, per-pane-harness and per-thread open counts as the old queries,
// including the orphan cutoff and invalid-timestamp behavior.
func computeHubSubagentCounts(rows []hubTelemetryRow, nowMs int64) hubSubagentCounts {
	counts := hubSubagentCounts{
		paneAll:     make(map[hubSessionKey]int),
		paneHarness: make(map[hubPaneHarnessCountKey]int),
		thread:      make(map[hubSessionKey]int),
	}
	stopPaneAll := make(map[hubSubagentScopeKey]int64)
	stopPaneHarness := make(map[hubSubagentScopeKey]int64)
	stopThread := make(map[hubSubagentScopeKey]int64)
	for _, row := range rows {
		if row.Type != "subagent-stopped" {
			continue
		}
		if !row.AgentID.Valid || row.AgentID.String == "" {
			continue
		}
		agent := row.AgentID.String
		if row.PaneKey.Valid && row.PaneKey.String != "" {
			key := hubSubagentScopeKey{project: row.Project, key: row.PaneKey.String, agent: agent}
			if row.ID > stopPaneAll[key] {
				stopPaneAll[key] = row.ID
			}
			if row.Harness.Valid {
				key.harness = row.Harness.String
				if row.ID > stopPaneHarness[key] {
					stopPaneHarness[key] = row.ID
				}
			}
		}
		if row.Harness.Valid {
			key := hubSubagentScopeKey{project: row.Project, key: row.Harness.String, agent: agent}
			if row.ID > stopThread[key] {
				stopThread[key] = row.ID
			}
		}
	}
	for _, row := range rows {
		if row.Type != "subagent-started" {
			continue
		}
		if !row.AgentID.Valid || row.AgentID.String == "" {
			continue
		}
		if parsed, ok := ParseWorkflowTs(row.Ts); ok && nowMs-parsed > SubagentOrphanMs {
			continue
		}
		agent := row.AgentID.String
		if row.PaneKey.Valid && row.PaneKey.String != "" {
			scope := hubSessionKey{project: row.Project, key: row.PaneKey.String}
			if stopPaneAll[hubSubagentScopeKey{project: row.Project, key: row.PaneKey.String, agent: agent}] <= row.ID {
				counts.paneAll[scope]++
			}
			if row.Harness.Valid {
				harnessKey := hubPaneHarnessCountKey{project: row.Project, paneKey: row.PaneKey.String, harness: row.Harness.String}
				stopKey := hubSubagentScopeKey{
					project: row.Project, key: row.PaneKey.String, harness: row.Harness.String, agent: agent,
				}
				if stopPaneHarness[stopKey] <= row.ID {
					counts.paneHarness[harnessKey]++
				}
			}
		}
		if row.Harness.Valid {
			scope := hubSessionKey{project: row.Project, key: row.Harness.String}
			if stopThread[hubSubagentScopeKey{project: row.Project, key: row.Harness.String, agent: agent}] <= row.ID {
				counts.thread[scope]++
			}
		}
	}
	return counts
}
