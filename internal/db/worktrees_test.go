package db

import (
	"database/sql"
	"strings"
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

func explainQueryPlan(t *testing.T, h *DbHandle, query string, args ...any) []string {
	t.Helper()
	var lines []string
	err := h.Reader().query(testCtx(), func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(testCtx(), "EXPLAIN QUERY PLAN "+query, args...)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var id, parent, notused int
			var detail string
			if err := rows.Scan(&id, &parent, &notused, &detail); err != nil {
				return err
			}
			lines = append(lines, detail)
		}
		return rows.Err()
	})
	if err != nil {
		t.Fatal(err)
	}
	return lines
}

func TestWorktreeQueriesUsePartialExecutionIndex(t *testing.T) {
	h := openMemory(t)

	ledgerPlan := strings.Join(explainQueryPlan(t, h, worktreeLedgerQuery, "demo"), "\n")
	if !strings.Contains(ledgerPlan, "SEARCH s USING INDEX workflow_events_executions") {
		t.Fatalf("worktreeLedgerQuery s must use workflow_events_executions:\n%s", ledgerPlan)
	}
	if !strings.Contains(ledgerPlan, "SEARCH f USING INDEX workflow_events_executions") {
		t.Fatalf("worktreeLedgerQuery f must use workflow_events_executions:\n%s", ledgerPlan)
	}
	if strings.Contains(ledgerPlan, "SCAN workflow_events") {
		t.Fatalf("worktreeLedgerQuery must not scan workflow_events:\n%s", ledgerPlan)
	}

	sessionsPlan := strings.Join(explainQueryPlan(t, h, buildRunSessionsQuery, "demo"), "\n")
	if !strings.Contains(sessionsPlan, "USING INDEX workflow_events_executions") {
		t.Fatalf("buildRunSessionsQuery must use workflow_events_executions:\n%s", sessionsPlan)
	}
	if strings.Contains(sessionsPlan, "SCAN workflow_events") {
		t.Fatalf("buildRunSessionsQuery must not scan workflow_events:\n%s", sessionsPlan)
	}
	if strings.Contains(sessionsPlan, "TEMP B-TREE") {
		t.Fatalf("buildRunSessionsQuery must not use TEMP B-TREE:\n%s", sessionsPlan)
	}
}
