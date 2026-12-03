package db

import (
	"testing"
)

func insertRunEvent(t *testing.T, h *DbHandle, ts, runID, project, role, emitter, typ, payload string) {
	t.Helper()
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, harness_session, payload, delivery)
			 VALUES (?, ?, ?, ?, ?, 'deterministic', ?, NULL, ?, 'local')`,
			ts, runID, project, role, typ, emitter, payload)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestQueryWorktreeLedgerRows(t *testing.T) {
	h := openMemory(t)
	got, err := QueryWorktreeLedgerRows(testCtx(), h.Reader(), "demo")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("empty = %+v", got)
	}
	insertRunEvent(t, h, "2026-12-03T10:00:00.000Z", "run-1", "demo", "builder", "wrapper", "run-started", `{"target":"feat/a"}`)
	insertRunEvent(t, h, "2026-12-03T10:05:00.000Z", "run-1", "demo", "builder", "wrapper", "run-finished", `{"ok":true}`)
	insertRunEvent(t, h, "2026-12-03T11:00:00.000Z", "run-2", "demo", "builder", "wrapper", "run-started", `{"target":"feat/b"}`)
	insertRunEvent(t, h, "2026-12-03T11:00:00.000Z", "run-3", "other", "builder", "wrapper", "run-started", `{"target":"feat/c"}`)
	insertRunEvent(t, h, "2026-12-03T12:00:00.000Z", "run-4", "demo", "reviewer", "wrapper", "run-started", `{"target":"feat/d"}`)

	got, err = QueryWorktreeLedgerRows(testCtx(), h.Reader(), "demo")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("rows = %+v", got)
	}
	if got[0].RunID != "run-1" || got[0].StartedPayload == nil || *got[0].StartedPayload != `{"target":"feat/a"}` ||
		got[0].FinishedPayload == nil || got[0].FinishedAt == nil || *got[0].FinishedAt != "2026-12-03T10:05:00.000Z" {
		t.Fatalf("finished row = %+v", got[0])
	}
	if got[1].RunID != "run-2" || got[1].FinishedPayload != nil || got[1].FinishedAt != nil {
		t.Fatalf("running row = %+v", got[1])
	}
}

func TestQueryBuildRunSessions(t *testing.T) {
	h := openMemory(t)
	got, err := QueryBuildRunSessions(testCtx(), h.Reader(), "demo")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("empty = %v", got)
	}
	insertRunEvent(t, h, "2026-12-03T10:00:00.000Z", "run-1", "demo", "builder", "wrapper", "run-started", `{}`)
	insertRunEvent(t, h, "2026-12-03T10:01:00.000Z", "run-1", "demo", "builder", "jaxos", "run-started", `{}`)
	insertRunEvent(t, h, "2026-12-03T10:02:00.000Z", "run-1", "demo", "builder", "wrapper", "run-finished", `{}`)
	insertRunEvent(t, h, "2026-12-03T11:00:00.000Z", "run-2", "demo", "reviewer", "wrapper", "run-started", `{}`)

	err = h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, harness_session, delivery)
			 VALUES ('2026-12-03T10:03:00.000Z', 'run-1', 'demo', 'builder', 'run-started', 'deterministic', 'wrapper', 'ses-latest', 'local')`)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err = QueryBuildRunSessions(testCtx(), h.Reader(), "demo")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got["run-1"] == nil || *got["run-1"] != "ses-latest" {
		t.Fatalf("sessions = %v", got)
	}
}
