package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type workflowEventSeed struct {
	TS          string
	RunID       *string
	Project     string
	Role        string
	Type        string
	Emitter     string
	Payload     any
	Pane        *string
	Incarnation *string
	Harness     *string
	Delivery    string
}

func readWorkflowRunStateRow(ctx context.Context, writer *DbWriter, project, runID string) (*workflowRunStateRow, error) {
	var row *workflowRunStateRow
	err := writer.probeRead(ctx, func(conn *sql.Conn) error {
		var err error
		row, err = scanWorkflowRunStateRow(conn.QueryRowContext(ctx,
			"SELECT "+workflowRunStateColumns+" FROM workflow_run_state WHERE project = ? AND run_id = ?",
			project, runID))
		if errors.Is(err, sql.ErrNoRows) {
			row = nil
			return nil
		}
		return err
	})
	return row, err
}

func seedWorkflowEvent(t *testing.T, w *DbWriter, seed workflowEventSeed) int64 {
	t.Helper()
	if seed.Project == "" {
		seed.Project = "p1"
	}
	if seed.Role == "" {
		seed.Role = "lead"
	}
	if seed.Type == "" {
		seed.Type = "turn-started"
	}
	if seed.Emitter == "" {
		seed.Emitter = "claude-userprompt"
	}
	if seed.Delivery == "" {
		seed.Delivery = "local"
	}
	var payload any
	switch value := seed.Payload.(type) {
	case nil:
		payload = nil
	case string:
		payload = value
	default:
		encoded, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		payload = string(encoded)
	}
	if seed.TS == "" {
		seed.TS = "2026-12-03T10:00:00.000Z"
	}
	var id int64
	err := w.WriteTx(testCtx(), func(tx *Tx) error {
		result, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation, harness_session)
			 VALUES (?, ?, ?, ?, ?, 'deterministic', ?, ?, ?, ?, ?, ?)`,
			seed.TS, nullableString(seed.RunID), seed.Project, seed.Role, seed.Type, seed.Emitter,
			payload, seed.Delivery, nullableString(seed.Pane), nullableString(seed.Incarnation), nullableString(seed.Harness))
		if err != nil {
			return err
		}
		id, err = result.LastInsertId()
		return err
	})
	if err != nil {
		t.Fatalf("seed event: %v", err)
	}
	return id
}

func v20Writer(t *testing.T) *DbWriter {
	t.Helper()
	w := rawWriter(t, filepath.Join(t.TempDir(), "jaxos.db"))
	if err := migrateUpTo(testCtx(), w, 20); err != nil {
		t.Fatalf("migrateUpTo(20): %v", err)
	}
	return w
}

func snapshotWorkflowEvents(t *testing.T, w *DbWriter) string {
	t.Helper()
	var snap string
	err := w.probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(),
			`SELECT COALESCE(group_concat(line, '|'), '') FROM (
			   SELECT id || ':' || ts || ':' || COALESCE(run_id, '') || ':' || project || ':' || type || ':' || COALESCE(payload, '')
			   AS line FROM workflow_events ORDER BY id)`).Scan(&snap)
	})
	if err != nil {
		t.Fatal(err)
	}
	return snap
}

func stateTableCount(t *testing.T, w *DbWriter) int {
	t.Helper()
	return scanWriterOne[int](t, w,
		"SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ('workflow_run_state', 'workflow_session_state')")
}

func TestWorkflowStateMigrationRefusals(t *testing.T) {
	cases := []struct {
		name     string
		category string
		id       int64
		seed     func(t *testing.T, w *DbWriter) []int64
	}{
		{
			name: "invalid json", category: "invalid-json",
			seed: func(t *testing.T, w *DbWriter) []int64 {
				id := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: `{"kind":"build","secret":"SECRET_PAYLOAD"`,
				})
				return []int64{id}
			},
		},
		{
			name: "duplicate starts", category: "duplicate-start",
			seed: func(t *testing.T, w *DbWriter) []int64 {
				first := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				second := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				return []int64{first, second}
			},
		},
		{
			name: "duplicate finishes", category: "duplicate-finish",
			seed: func(t *testing.T, w *DbWriter) []int64 {
				first := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				second := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
					Payload: map[string]any{"contract_status": "ok", "result": "success"},
				})
				third := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
					Payload: map[string]any{"contract_status": "ok", "result": "failure"},
				})
				return []int64{first, second, third}
			},
		},
		{
			name: "start after finish", category: "start-after-finish",
			seed: func(t *testing.T, w *DbWriter) []int64 {
				first := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
					Payload: map[string]any{"contract_status": "ok", "result": "success"},
				})
				second := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				return []int64{first, second}
			},
		},
		{
			name: "role conflict", category: "role-conflict",
			seed: func(t *testing.T, w *DbWriter) []int64 {
				first := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				second := seedWorkflowEvent(t, w, workflowEventSeed{
					RunID: strPtr("aaaaaaaaaaaa"), Role: "reviewer", Type: "run-finished", Emitter: "wrapper",
					Payload: map[string]any{"contract_status": "ok", "verdict": "approve"},
				})
				return []int64{first, second}
			},
		},
		{
			name: "project conflict", category: "project-conflict",
			seed: func(t *testing.T, w *DbWriter) []int64 {
				first := seedWorkflowEvent(t, w, workflowEventSeed{
					Project: "p1", RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				second := seedWorkflowEvent(t, w, workflowEventSeed{
					Project: "p2", RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
					Payload: map[string]any{"kind": "build"},
				})
				return []int64{first, second}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w := v20Writer(t)
			ids := tc.seed(t, w)
			if !strings.Contains(tc.name, "invalid") && tc.category != "invalid-json" {
				tc.id = ids[len(ids)-1]
			} else {
				tc.id = ids[0]
			}
			before := snapshotWorkflowEvents(t, w)
			err := Migrate(testCtx(), w)
			if err == nil {
				t.Fatal("Migrate succeeded, want refusal")
			}
			message := err.Error()
			if !strings.Contains(message, tc.category) {
				t.Fatalf("error = %q, want category %q", message, tc.category)
			}
			if !strings.Contains(message, fmt.Sprintf("%d", tc.id)) {
				t.Fatalf("error = %q, want offending id %d", message, tc.id)
			}
			if strings.Contains(message, "SECRET_PAYLOAD") || strings.Contains(message, "/") {
				t.Fatalf("error leaks details: %q", message)
			}
			if got := scanWriterOne[int](t, w, "PRAGMA user_version"); got != 20 {
				t.Fatalf("user_version = %d, want 20", got)
			}
			if got := stateTableCount(t, w); got != 0 {
				t.Fatalf("derived tables exist after refusal: %d", got)
			}
			if after := snapshotWorkflowEvents(t, w); after != before {
				t.Fatalf("events changed:\n before %s\n after %s", before, after)
			}
		})
	}
}

func TestWorkflowStateMigrationRunFacts(t *testing.T) {
	w := v20Writer(t)
	ts := func(minute int) string { return fmt.Sprintf("2026-12-03T10:%02d:00.000Z", minute) }
	started := func(kind, target, caller, callerSession string) map[string]any {
		payload := map[string]any{
			"kind": kind, "target": target, "caller": caller, "caller_session": callerSession,
			"phase": "phase", "runtime": "rt", "model": "m", "effort": "high",
			"session": "sess", "repo": "repo", "verify": "x",
		}
		if target == "" {
			delete(payload, "target")
		}
		return payload
	}

	successStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(1), RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: map[string]any{
			"kind": "build", "target": "feat/one", "caller": "codex", "caller_session": "source",
			"role": "builder", "project": "p1", "phase": "phase", "repo": "repo", "worktree": "wt",
			"base_sha": "abc", "model": "m", "effort": "high", "runtime": "rt", "run_id": "aaaaaaaaaaaa",
			"session": "sess", "no_callback": false, "whitelist": []any{}, "verify": "x",
			"plan_path": "p", "dispatch_start": ts(1),
		},
		Harness: strPtr("sess-1"),
	})
	successFinish := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(2), RunID: strPtr("aaaaaaaaaaaa"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok", "result": "success"},
	})
	terminalBuilder := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(3), RunID: strPtr("bbbbbbbbbbbb"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok", "result": "failure"},
	})
	terminalReviewer := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(4), RunID: strPtr("cccccccccccc"), Role: "reviewer", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok", "verdict": "approve"},
	})
	terminalNonHex := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(5), RunID: strPtr("task_1.2-abc"), Role: "reviewer", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok", "verdict": "reject"},
	})
	absentKindStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(6), RunID: strPtr("dddddddddddd"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: map[string]any{"caller": "codex"},
	})
	absentKindFinish := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(7), RunID: strPtr("dddddddddddd"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok", "result": "success"},
	})
	missingOutcomeStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(8), RunID: strPtr("eeeeeeeeeeee"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: started("build", "feat/y", "claude", "sess-y"),
	})
	missingOutcomeFinish := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(9), RunID: strPtr("eeeeeeeeeeee"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok"},
	})
	cancelledStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(10), RunID: strPtr("ffffffffffff"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: started("build", "feat/z", "claude", "sess-z"),
	})
	cancelledFinish := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(11), RunID: strPtr("ffffffffffff"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "cancelled", "result": "success"},
	})
	interruptedStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(12), RunID: strPtr("111111111111"), Role: "reviewer", Type: "run-started", Emitter: "wrapper",
		Payload: started("diff", "feat/w", "codex", "sess-w"),
	})
	interruptedFinish := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(13), RunID: strPtr("111111111111"), Role: "reviewer", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "interrupted", "verdict": "approve"},
	})
	startOnly := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(14), RunID: strPtr("222222222222"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: started("spec", "feat/spec", "claude", "sess-spec"),
	})
	planStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(15), RunID: strPtr("444444444444"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: started("plan", "feat/plan", "claude", "sess-plan"),
	})
	legacyStart := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(16), RunID: strPtr("555555555555"), Role: "builder", Type: "run-started", Emitter: "wrapper",
		Payload: map[string]any{"kind": "build", "target": "feat/one", "caller": "codex", "caller_session": "source"},
	})
	invalidFinishTs := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: "not-a-date", RunID: strPtr("333333333333"), Role: "builder", Type: "run-finished", Emitter: "wrapper",
		Payload: map[string]any{"contract_status": "ok", "result": "success"},
	})
	question := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(17), Project: "p1", Role: "lead", Type: "question", Emitter: "claude-pretool",
		Pane: strPtr("%1"), Incarnation: strPtr("10:20"),
		Payload: map[string]any{"tool_use_id": "tu-old", "questions": []any{}},
	})
	answer := seedWorkflowEvent(t, w, workflowEventSeed{
		TS: ts(18), Project: "p1", Role: "lead", Type: "question-answered", Emitter: "jaxos",
		Payload: map[string]any{"question_event_id": question, "ok": true},
	})

	if err := Migrate(testCtx(), w); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	if got := scanWriterOne[int](t, w, "PRAGMA user_version"); got != SchemaVersion {
		t.Fatalf("user_version = %d want %d", got, SchemaVersion)
	}
	if got := stateTableCount(t, w); got != 2 {
		t.Fatalf("derived tables = %d want 2", got)
	}
	if got := scanWriterOne[int](t, w, "SELECT count(*) FROM pragma_index_list('workflow_events') WHERE name = 'workflow_events_started_by_harness' AND partial = 1"); got != 1 {
		t.Fatalf("started-by-harness partial indexes = %d want 1", got)
	}

	readRun := func(runID string) workflowRunStateRow {
		t.Helper()
		row, err := readWorkflowRunStateRow(testCtx(), w, "p1", runID)
		if err != nil {
			t.Fatal(err)
		}
		if row == nil {
			t.Fatalf("missing run state %q", runID)
		}
		return *row
	}
	checkNullable := func(name string, got sql.NullInt64, want int64) {
		t.Helper()
		if !got.Valid || got.Int64 != want {
			t.Fatalf("%s = %+v want %d", name, got, want)
		}
	}
	checkNullableString := func(name string, got sql.NullString, want string) {
		t.Helper()
		if !got.Valid || got.String != want {
			t.Fatalf("%s = %+v want %q", name, got, want)
		}
	}

	row := readRun("aaaaaaaaaaaa")
	checkNullable("first_start_id", row.FirstStartID, successStart)
	checkNullable("latest_start_id", row.LatestStartID, successStart)
	checkNullable("latest_finish_id", row.LatestFinishID, successFinish)
	checkNullableString("first_start_ts", row.FirstStartTS, ts(1))
	checkNullableString("latest_finish_ts", row.LatestFinishTS, ts(2))
	checkNullableString("role", row.Role, "builder")
	checkNullableString("caller", row.Caller, "codex")
	checkNullableString("harness_session", row.HarnessSession, "sess-1")
	checkNullableString("kind", row.Kind, "build")
	checkNullableString("branch", row.Branch, "feat/one")
	checkNullableString("status", row.Status, "ok")
	if row.Outcome != "success" {
		t.Fatalf("outcome = %q", row.Outcome)
	}

	row = readRun("bbbbbbbbbbbb")
	if row.FirstStartID.Valid || row.LatestStartID.Valid || row.FirstStartTS.Valid || row.Caller.Valid || row.HarnessSession.Valid || row.Kind.Valid || row.Branch.Valid {
		t.Fatalf("terminal-only builder fabricated start facts: %+v", row)
	}
	checkNullable("latest_finish_id", row.LatestFinishID, terminalBuilder)
	checkNullableString("latest_finish_ts", row.LatestFinishTS, ts(3))
	checkNullableString("role", row.Role, "builder")
	checkNullableString("status", row.Status, "ok")
	if row.Outcome != "failure" {
		t.Fatalf("outcome = %q", row.Outcome)
	}

	row = readRun("cccccccccccc")
	checkNullable("latest_finish_id", row.LatestFinishID, terminalReviewer)
	checkNullableString("role", row.Role, "reviewer")
	checkNullableString("status", row.Status, "ok")
	if row.Outcome != "approve" {
		t.Fatalf("reviewer outcome = %q", row.Outcome)
	}

	row = readRun("task_1.2-abc")
	checkNullable("latest_finish_id", row.LatestFinishID, terminalNonHex)
	checkNullableString("role", row.Role, "reviewer")
	if row.Outcome != "reject" {
		t.Fatalf("non-hex outcome = %q", row.Outcome)
	}

	row = readRun("dddddddddddd")
	checkNullable("first_start_id", row.FirstStartID, absentKindStart)
	checkNullable("latest_finish_id", row.LatestFinishID, absentKindFinish)
	checkNullableString("caller", row.Caller, "codex")
	if row.Kind.Valid {
		t.Fatalf("absent kind fabricated: %+v", row.Kind)
	}
	if row.Branch.Valid {
		t.Fatalf("absent target fabricated: %+v", row.Branch)
	}
	checkNullableString("status", row.Status, "ok")
	if row.Outcome != "success" {
		t.Fatalf("absent kind outcome = %q", row.Outcome)
	}

	row = readRun("eeeeeeeeeeee")
	checkNullable("latest_start_id", row.LatestStartID, missingOutcomeStart)
	checkNullable("latest_finish_id", row.LatestFinishID, missingOutcomeFinish)
	checkNullableString("kind", row.Kind, "build")
	checkNullableString("branch", row.Branch, "feat/y")
	if row.Outcome != "unknown" {
		t.Fatalf("missing outcome = %q", row.Outcome)
	}

	row = readRun("ffffffffffff")
	checkNullableString("status", row.Status, "cancelled")
	if row.Outcome != "cancelled" {
		t.Fatalf("cancelled outcome = %q", row.Outcome)
	}
	checkNullable("latest_finish_id", row.LatestFinishID, cancelledFinish)
	checkNullable("latest_start_id", row.LatestStartID, cancelledStart)

	row = readRun("111111111111")
	checkNullableString("status", row.Status, "interrupted")
	if row.Outcome != "interrupted" {
		t.Fatalf("interrupted outcome = %q", row.Outcome)
	}
	checkNullable("latest_start_id", row.LatestStartID, interruptedStart)
	checkNullable("latest_finish_id", row.LatestFinishID, interruptedFinish)
	if row.Branch.Valid {
		t.Fatalf("non-builder target fabricated branch: %+v", row.Branch)
	}

	row = readRun("222222222222")
	checkNullable("latest_start_id", row.LatestStartID, startOnly)
	checkNullableString("first_start_ts", row.FirstStartTS, ts(14))
	if row.LatestFinishID.Valid || row.Status.Valid || row.Outcome != "open" {
		t.Fatalf("start-only row = %+v", row)
	}
	checkNullableString("kind", row.Kind, "spec")
	if row.Branch.Valid {
		t.Fatalf("spec target fabricated branch: %+v", row.Branch)
	}

	row = readRun("444444444444")
	checkNullable("latest_start_id", row.LatestStartID, planStart)
	checkNullableString("kind", row.Kind, "plan")
	if row.Branch.Valid {
		t.Fatalf("plan target fabricated branch: %+v", row.Branch)
	}

	row = readRun("555555555555")
	checkNullable("latest_start_id", row.LatestStartID, legacyStart)
	checkNullableString("kind", row.Kind, "build")
	checkNullableString("branch", row.Branch, "feat/one")
	checkNullableString("harness_session", row.HarnessSession, "source")

	row = readRun("333333333333")
	checkNullable("latest_finish_id", row.LatestFinishID, invalidFinishTs)
	if row.LatestFinishTS.Valid {
		t.Fatalf("invalid finish ts used: %+v", row.LatestFinishTS)
	}
	checkNullableString("status", row.Status, "ok")
	if row.Outcome != "success" {
		t.Fatalf("invalid ts original outcome = %q", row.Outcome)
	}

	// The older answered question without kind survives migration unchanged.
	var rawPayload string
	if err := w.probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(), "SELECT payload FROM workflow_events WHERE id = ?", answer).Scan(&rawPayload)
	}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(rawPayload, "question_event_id") || !strings.Contains(rawPayload, `"ok":true`) || strings.Contains(rawPayload, `"kind"`) {
		t.Fatalf("older answer payload changed: %s", rawPayload)
	}
}

func TestWorkflowStateRunRuntimeSelection(t *testing.T) {
	h := openMemory(t)
	// Duplicate starts remain accepted at runtime; earliest and latest are kept.
	firstStart := core.IngressEvent{Project: testProject, Role: "builder", Type: "run-started", Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"kind": "build", "target": "feat/a", "caller": "claude", "caller_session": "sess-fallback"},
		RunID:   strPtr("aaaaaaaaaaaa")}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), firstStart, true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	row, err := readWorkflowRunStateRow(testCtx(), h.Writer(), testProject, "aaaaaaaaaaaa")
	if err != nil || row == nil {
		t.Fatalf("run state = %+v err=%v", row, err)
	}
	if !row.FirstStartID.Valid || row.FirstStartID.Int64 != 1 || !row.LatestStartID.Valid || row.LatestStartID.Int64 != 1 {
		t.Fatalf("first start selectors = %+v", row)
	}
	if !row.HarnessSession.Valid || row.HarnessSession.String != "sess-fallback" {
		t.Fatalf("caller-session fallback = %+v", row.HarnessSession)
	}
	if row.Branch.String != "feat/a" || row.Caller.String != "claude" {
		t.Fatalf("first start facts = %+v", row)
	}
	secondStart := firstStart
	secondStart.Payload = map[string]any{"kind": "build", "target": "feat/b", "caller": "codex", "caller_session": "source"}
	secondStart.HarnessSession = strPtr("sess-recorded")
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), secondStart, true, true, baseNow.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	row, err = readWorkflowRunStateRow(testCtx(), h.Writer(), testProject, "aaaaaaaaaaaa")
	if err != nil || row == nil {
		t.Fatalf("run state = %+v err=%v", row, err)
	}
	if !row.FirstStartID.Valid || row.FirstStartID.Int64 != 1 || !row.LatestStartID.Valid || row.LatestStartID.Int64 != 2 {
		t.Fatalf("start selectors = %+v", row)
	}
	if !row.HarnessSession.Valid || row.HarnessSession.String != "sess-recorded" {
		t.Fatalf("recorded harness lost to caller evidence = %+v", row.HarnessSession)
	}
	if row.Branch.String != "feat/b" || row.Caller.String != "codex" {
		t.Fatalf("latest start facts = %+v", row)
	}
	finish := core.IngressEvent{RunID: strPtr("aaaaaaaaaaaa"), Project: testProject, Role: "builder", Type: "run-finished",
		Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{"contract_status": "ok", "result": "success"}}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), finish, true, true, baseNow.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	row, err = readWorkflowRunStateRow(testCtx(), h.Writer(), testProject, "aaaaaaaaaaaa")
	if err != nil || row == nil {
		t.Fatalf("run state = %+v err=%v", row, err)
	}
	if !row.LatestFinishID.Valid || row.LatestFinishID.Int64 != 3 || row.Outcome != "success" || row.Status.String != "ok" {
		t.Fatalf("finish state = %+v", row)
	}
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := rebuildWorkflowStateTx(testCtx(), tx)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	replayed, err := readWorkflowRunStateRow(testCtx(), h.Writer(), testProject, "aaaaaaaaaaaa")
	if err != nil || replayed == nil {
		t.Fatalf("replayed run state = %+v err=%v", replayed, err)
	}
	if *replayed != *row {
		t.Fatalf("replay diverged:\n live %+v\n replay %+v", *row, *replayed)
	}
	// The global second-finish refusal stays by run ID even after projection damage.
	execWrite(t, h.Writer(), "DELETE FROM workflow_run_state")
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), finish, true, true, baseNow.Add(3*time.Second)); err == nil || err.Error() != RunAlreadyFinished {
		t.Fatalf("repeated finish err = %v", err)
	}
}

func TestWorkflowStateRunProjectIsolation(t *testing.T) {
	h := openMemory(t)
	start := func(project, branch, caller string) core.IngressEvent {
		return core.IngressEvent{RunID: strPtr("bbbbbbbbbbbb"), Project: project, Role: "builder", Type: "run-started",
			Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{"kind": "build", "branch": branch, "caller": caller}}
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), start("proj-b", "feat/b", "claude"), true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	startA := start("proj-a", "feat/a", "codex")
	startA.HarnessSession = strPtr("sess-a")
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), startA, true, true, baseNow.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	finishA := core.IngressEvent{RunID: strPtr("bbbbbbbbbbbb"), Project: "proj-a", Role: "builder", Type: "run-finished",
		Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{"contract_status": "ok", "result": "success"}}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), finishA, true, true, baseNow.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	rowA, err := readWorkflowRunStateRow(testCtx(), h.Writer(), "proj-a", "bbbbbbbbbbbb")
	if err != nil || rowA == nil {
		t.Fatalf("A state = %+v err=%v", rowA, err)
	}
	if !rowA.LatestFinishID.Valid || rowA.Outcome != "success" || !rowA.HarnessSession.Valid || rowA.HarnessSession.String != "sess-a" {
		t.Fatalf("A row = %+v", rowA)
	}
	rowB, err := readWorkflowRunStateRow(testCtx(), h.Writer(), "proj-b", "bbbbbbbbbbbb")
	if err != nil || rowB == nil {
		t.Fatalf("B state = %+v err=%v", rowB, err)
	}
	if rowB.LatestFinishID.Valid || rowB.Status.Valid || rowB.Outcome != "open" || !rowB.LatestStartID.Valid {
		t.Fatalf("B row must stay locally open: %+v", rowB)
	}
	// A finish in B is refused globally by run ID.
	finishB := finishA
	finishB.Project = "proj-b"
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), finishB, true, true, baseNow.Add(3*time.Second)); err == nil || err.Error() != RunAlreadyFinished {
		t.Fatalf("finish B err = %v", err)
	}
}

func TestWorkflowStateRunTimestampSelectors(t *testing.T) {
	rows := []workflowRunLifecycleEvent{
		{ID: 1, Ts: "not-a-date", Type: "run-started", Role: "builder", Emitter: "wrapper", Payload: map[string]any{"kind": "build"}},
		{ID: 2, Ts: "2026-12-03T10:01:00.000Z", Type: "run-started", Role: "builder", Emitter: "wrapper", Payload: map[string]any{"kind": "build"}},
		{ID: 3, Ts: "2026-12-03T10:02:00.000Z", Type: "run-finished", Role: "builder", Emitter: "wrapper", Payload: map[string]any{"contract_status": "ok", "result": "failure"}},
		{ID: 4, Ts: "bad-finish", Type: "run-finished", Role: "builder", Emitter: "wrapper", Payload: map[string]any{"contract_status": "ok", "result": "success"}},
	}
	state := deriveWorkflowRunState("p1", "aaaaaaaaaaaa", rows)
	if state == nil {
		t.Fatal("nil state")
	}
	if state.FirstStartID.Int64 != 1 || state.LatestStartID.Int64 != 2 || state.LatestFinishID.Int64 != 4 {
		t.Fatalf("id selectors = %+v", state)
	}
	if state.FirstStartTS.String != "2026-12-03T10:01:00.000Z" {
		t.Fatalf("first start ts = %+v", state.FirstStartTS)
	}
	if state.LatestFinishTS.String != "2026-12-03T10:02:00.000Z" {
		t.Fatalf("latest finish ts = %+v", state.LatestFinishTS)
	}
	// A finish before the latest start is not terminal.
	openState := deriveWorkflowRunState("p1", "cccccccccccc", []workflowRunLifecycleEvent{
		{ID: 1, Ts: "2026-12-03T10:00:00.000Z", Type: "run-finished", Role: "builder", Emitter: "wrapper", Payload: map[string]any{"contract_status": "ok", "result": "success"}},
		{ID: 2, Ts: "2026-12-03T10:01:00.000Z", Type: "run-started", Role: "builder", Emitter: "wrapper", Payload: map[string]any{"kind": "build"}},
	})
	if openState == nil || openState.Outcome != "open" || openState.Status.Valid {
		t.Fatalf("open state = %+v", openState)
	}
}

func TestWorkflowRunOutcomeSharedRules(t *testing.T) {
	const eventTS = "2026-12-03T10:00:00.000Z"
	cases := []struct {
		name          string
		project       string
		runID         string
		startRole     string
		startPayload  map[string]any
		finishRole    string
		finishPayload map[string]any
		wantRole      string
		wantContract  string
		wantOutcome   string
		wantWarnings  string
		wantNilRow    bool
		wantBranch    string
		wantHarness   string
	}{
		{
			name: "builder success", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one", "caller": "codex", "caller_session": "source"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "ok", "result": "success"},
			wantRole: "builder", wantContract: "ok", wantOutcome: "success", wantBranch: "feat/one", wantHarness: "source",
		},
		{
			name: "builder missing result", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one", "caller": "codex", "caller_session": "source"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "ok"},
			wantRole: "builder", wantContract: "ok", wantOutcome: "unknown", wantWarnings: "result-unknown",
			wantBranch: "feat/one", wantHarness: "source",
		},
		{
			name: "reviewer approve", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "reviewer", startPayload: map[string]any{"kind": "diff", "target": "feat/one", "caller": "codex", "caller_session": "source"},
			finishRole: "reviewer", finishPayload: map[string]any{"contract_status": "ok", "verdict": "approve"},
			wantRole: "reviewer", wantContract: "ok", wantOutcome: "approve", wantHarness: "source",
		},
		{
			name: "reviewer missing verdict", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "reviewer", startPayload: map[string]any{"kind": "diff", "target": "feat/one"},
			finishRole: "reviewer", finishPayload: map[string]any{"contract_status": "ok"},
			wantRole: "reviewer", wantContract: "ok", wantOutcome: "unknown", wantWarnings: "verdict-unknown",
		},
		{
			name: "reviewer non-ok contract", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "reviewer", startPayload: map[string]any{"kind": "diff", "target": "feat/one"},
			finishRole: "reviewer", finishPayload: map[string]any{"contract_status": "missing", "verdict": "approve"},
			wantRole: "reviewer", wantContract: "missing", wantOutcome: "unknown", wantWarnings: "verdict-unknown,contract-missing",
		},
		{
			name: "cancelled ignores result", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "cancelled", "result": "success"},
			wantRole: "builder", wantContract: "cancelled", wantOutcome: "cancelled", wantBranch: "feat/one",
		},
		{
			name: "interrupted", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "interrupted", "result": "failure"},
			wantRole: "builder", wantContract: "interrupted", wantOutcome: "interrupted", wantBranch: "feat/one",
		},
		{
			name: "missing contract", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one"},
			finishRole: "builder", finishPayload: map[string]any{"result": "success"},
			wantRole: "builder", wantContract: "invalid", wantOutcome: "success", wantWarnings: "contract-invalid",
			wantBranch: "feat/one",
		},
		{
			name: "terminal-only builder fallback", project: "p1", runID: "aaaaaaaaaaaa",
			finishRole:    "builder",
			finishPayload: map[string]any{"contract_status": "ok", "result": "failure"},
			wantRole:      "builder", wantContract: "ok", wantOutcome: "failure", wantWarnings: "orphan,duration-unknown",
		},
		{
			name: "role conflict", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one"},
			finishRole: "reviewer", finishPayload: map[string]any{"contract_status": "ok", "verdict": "approve"},
			wantRole: "builder", wantContract: "ok", wantOutcome: "unknown", wantWarnings: "role-conflict,result-unknown",
			wantBranch: "feat/one",
		},
		{
			name: "merge excluded from execution reader", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "merge", "target": "main"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "ok", "result": "success"},
			wantRole: "builder", wantContract: "ok", wantOutcome: "success", wantNilRow: true,
		},
		{
			name: "non-hex run id kept in state facts", project: "p1", runID: "task_1.2-abc",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one", "caller_session": "source"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "ok", "result": "success"},
			wantRole: "builder", wantContract: "ok", wantOutcome: "success", wantNilRow: true,
			wantBranch: "feat/one", wantHarness: "source",
		},
		{
			name: "invalid project filtered from execution reader", project: "bad\x01project", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one"},
			finishRole: "builder", finishPayload: map[string]any{"contract_status": "ok", "result": "success"},
			wantRole: "builder", wantContract: "ok", wantOutcome: "success", wantNilRow: true, wantBranch: "feat/one",
		},
		{
			name: "open start only", project: "p1", runID: "aaaaaaaaaaaa",
			startRole: "builder", startPayload: map[string]any{"kind": "build", "target": "feat/one", "caller_session": "source"},
			wantRole: "builder", wantOutcome: "open", wantBranch: "feat/one", wantHarness: "source",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			events := make([]workflowRunLifecycleEvent, 0, 2)
			facts := ExecutionFacts{Project: tc.project, RunID: tc.runID}
			startTS := eventTS
			if tc.startRole != "" {
				role := tc.startRole
				events = append(events, workflowRunLifecycleEvent{
					ID: 1, Ts: eventTS, Type: "run-started", Role: tc.startRole,
					Emitter: "wrapper", Payload: tc.startPayload,
				})
				facts.LatestEventID = 1
				facts.Start = &ExecutionEventFact{ID: 1, Role: &role, Ts: eventTS, Payload: tc.startPayload}
				facts.FirstStartTs = &startTS
			}
			if tc.finishRole != "" {
				role := tc.finishRole
				events = append(events, workflowRunLifecycleEvent{
					ID: 2, Ts: eventTS, Type: "run-finished", Role: tc.finishRole,
					Emitter: "wrapper", Payload: tc.finishPayload,
				})
				facts.LatestEventID = 2
				facts.Finish = &ExecutionEventFact{ID: 2, Role: &role, Ts: eventTS, Payload: tc.finishPayload}
				facts.LastFinishTs = &startTS
			}

			state := deriveWorkflowRunState(tc.project, tc.runID, events)
			if state == nil {
				t.Fatal("state = nil")
			}
			if !state.Role.Valid || state.Role.String != tc.wantRole {
				t.Fatalf("state role = %+v want %q", state.Role, tc.wantRole)
			}
			if tc.wantContract == "" {
				if state.Status.Valid {
					t.Fatalf("state status = %+v want NULL", state.Status)
				}
			} else if !state.Status.Valid || state.Status.String != tc.wantContract {
				t.Fatalf("state status = %+v want %q", state.Status, tc.wantContract)
			}
			if state.Outcome != tc.wantOutcome {
				t.Fatalf("state outcome = %q want %q", state.Outcome, tc.wantOutcome)
			}
			if tc.wantBranch == "" {
				if state.Branch.Valid {
					t.Fatalf("state branch = %+v want NULL", state.Branch)
				}
			} else if !state.Branch.Valid || state.Branch.String != tc.wantBranch {
				t.Fatalf("state branch = %+v want %q", state.Branch, tc.wantBranch)
			}
			if tc.wantHarness == "" {
				if state.HarnessSession.Valid {
					t.Fatalf("state harness = %+v want NULL", state.HarnessSession)
				}
			} else if !state.HarnessSession.Valid || state.HarnessSession.String != tc.wantHarness {
				t.Fatalf("state harness = %+v want %q", state.HarnessSession, tc.wantHarness)
			}

			row := BuildExecutionRow(facts)
			if tc.wantNilRow {
				if row != nil {
					t.Fatalf("execution row = %+v want nil", row)
				}
				return
			}
			if row == nil {
				t.Fatal("execution row = nil")
			}
			if row.Role == nil || *row.Role != tc.wantRole {
				t.Fatalf("execution role = %+v want %q", row.Role, tc.wantRole)
			}
			if tc.wantContract == "" {
				if row.ContractStatus != nil {
					t.Fatalf("execution contract = %+v want nil", row.ContractStatus)
				}
			} else if row.ContractStatus == nil || *row.ContractStatus != tc.wantContract {
				t.Fatalf("execution contract = %+v want %q", row.ContractStatus, tc.wantContract)
			}
			if row.Outcome != tc.wantOutcome {
				t.Fatalf("execution outcome = %q want %q", row.Outcome, tc.wantOutcome)
			}
			if got := strings.Join(row.Warnings, ","); got != tc.wantWarnings {
				t.Fatalf("execution warnings = %q want %q", got, tc.wantWarnings)
			}
		})
	}
}
