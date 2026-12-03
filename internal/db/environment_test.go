package db

import (
	"testing"
)

func TestCheckDatabaseHealth(t *testing.T) {
	h := openMemory(t)
	version, err := CheckDatabaseHealth(testCtx(), h.Reader())
	if err != nil {
		t.Fatal(err)
	}
	if version != SchemaVersion {
		t.Fatalf("version = %d, want %d", version, SchemaVersion)
	}
}

func TestLatestMetricTimestampTieBreak(t *testing.T) {
	h := openMemory(t)
	got, err := LatestMetricTimestamp(testCtx(), h.Reader())
	if err != nil || got != nil {
		t.Fatalf("empty = %v, %v", got, err)
	}
	insertMetric(t, h, "2026-12-03T10:00:00.000Z", 1, 1, 1, 0.1, `{"units":{},"containers":[]}`)
	insertMetric(t, h, "2026-12-03T10:00:00.000Z", 2, 2, 2, 0.2, `{"units":{},"containers":[]}`)
	got, err = LatestMetricTimestamp(testCtx(), h.Reader())
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || *got != "2026-12-03T10:00:00.000Z" {
		t.Fatalf("latest = %v", got)
	}
}

func insertPaneEvent(t *testing.T, h *DbHandle, emitter, pane, payload string) {
	t.Helper()
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, pane, tmux_incarnation, harness_session, payload, delivery)
			 VALUES ('2026-12-03T10:00:00.000Z', 'demo', 'lead', 'turn-stopped', 'deterministic', ?, ?, '1:100', 'ses-1', ?, 'local')`,
			emitter, pane, payload)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestQueryPaneContextFiltersAndNulls(t *testing.T) {
	h := openMemory(t)
	got, err := QueryPaneContext(testCtx(), h.Reader(), "%1:1:100")
	if err != nil || got != nil {
		t.Fatalf("empty = %+v, %v", got, err)
	}

	insertPaneEvent(t, h, "claude-stop", "%1", "")
	insertPaneEvent(t, h, "codex-stop", "%1", "")
	insertPaneEvent(t, h, "jaxos", "%1", "")
	insertPaneEvent(t, h, "claude-hook", "%2", "")
	err = h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, pane, tmux_incarnation, harness_session, delivery)
			 VALUES ('2026-12-03T11:00:00.000Z', 'demo', NULL, 'turn-stopped', 'deterministic', 'claude-hook', '%1', '1:100', NULL, 'local')`)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}

	got, err = QueryPaneContext(testCtx(), h.Reader(), "%1:1:100")
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || got.Project == nil || *got.Project != "demo" || got.Role != nil || got.HarnessSession != nil ||
		got.Ts != "2026-12-03T11:00:00.000Z" {
		t.Fatalf("row = %+v", got)
	}

	other, err := QueryPaneContext(testCtx(), h.Reader(), "%2:1:100")
	if err != nil || other == nil || other.Project == nil || *other.Project != "demo" {
		t.Fatalf("pane2 = %+v, %v", other, err)
	}
}

func TestQueryPaneContextNullVsEmpty(t *testing.T) {
	h := openMemory(t)
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, pane, tmux_incarnation, harness_session, delivery)
			 VALUES ('2026-12-03T10:00:00.000Z', 'demo', '', 'turn-stopped', 'deterministic', 'claude-hook', '%9', '1:1', NULL, 'local')`)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	row, err := QueryPaneContext(testCtx(), h.Reader(), "%9:1:1")
	if err != nil {
		t.Fatal(err)
	}
	if row == nil || row.Role == nil || *row.Role != "" || row.HarnessSession != nil {
		t.Fatalf("row = %+v", row)
	}
}
