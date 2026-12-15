package db

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	testIncarnation = "100:200"
	testProject     = "p1"
)

var baseNow = time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)

func strPtr(v string) *string { return &v }

func runEvent(runID, eventType string, payload map[string]any) core.IngressEvent {
	return core.IngressEvent{
		RunID: strPtr(runID), Project: testProject, Role: "builder", Type: eventType,
		Source: "deterministic", Emitter: "wrapper", Payload: payload,
	}
}

func stopEvent(pane string, payload map[string]any) core.IngressEvent {
	return core.IngressEvent{
		RunID: nil, Project: testProject, Role: "lead", Type: "turn-stopped",
		Source: "deterministic", Emitter: "claude-stop", Payload: payload,
		Pane: strPtr(pane), TmuxIncarnation: strPtr(testIncarnation),
	}
}

func questionEvent(tool string, pane string) core.IngressEvent {
	return core.IngressEvent{
		Project: testProject, Role: "lead", Type: "question", Source: "deterministic",
		Emitter: "claude-pretool", Pane: strPtr(pane), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{
			"tool_use_id": tool,
			"questions": []any{map[string]any{
				"question": "q?", "options": []any{map[string]any{"label": "a"}, map[string]any{"label": "b"}},
			}},
		},
	}
}

func setAfkAllForward(t *testing.T, h *DbHandle) {
	t.Helper()
	if err := SetAfk(testCtx(), h.Writer(), true, baseNow); err != nil {
		t.Fatal(err)
	}
	if err := SetForwardTypes(testCtx(), h.Writer(), []string{"run-finished", "question", "attention-needed"}, baseNow); err != nil {
		t.Fatal(err)
	}
}

func TestInsertWorkflowEventDerivationRungs(t *testing.T) {
	cases := []struct {
		name     string
		setup    func(t *testing.T, h *DbHandle)
		payload  map[string]any
		emitter  string
		classify bool
		want     string
	}{
		{
			name: "merge-question", payload: map[string]any{
				"capsule_rule": "merge-question", "capsule_status": "needs_input", "capsule_attempts": 0,
				"merge_ask": 1, "merge_branch": "feat/x", "merge_target": "main", "merge_head_sha": nil,
			}, want: "merge-question", classify: true,
		},
		{
			name: "tag", payload: map[string]any{"capsule_rule": "tag", "capsule_status": "done"},
			want: "tag", classify: true,
		},
		{
			name: "question_open",
			setup: func(t *testing.T, h *DbHandle) {
				if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu", "%1"), true, true, baseNow); err != nil {
					t.Fatal(err)
				}
			},
			payload: map[string]any{"message_tail": "prose"}, want: "question_open", classify: true,
		},
		{
			name: "attention",
			setup: func(t *testing.T, h *DbHandle) {
				attention := core.IngressEvent{Project: testProject, Role: "lead", Type: "attention-needed",
					Source: "behavioral", Emitter: "claude-notification", Pane: strPtr("%1"),
					TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{"reason": "needs input"}}
				if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), attention, true, true, baseNow); err != nil {
					t.Fatal(err)
				}
			},
			payload: map[string]any{"message_tail": "prose"}, want: "attention", classify: true,
		},
		{
			name: "run_in_flight",
			setup: func(t *testing.T, h *DbHandle) {
				ev := runEvent("aaaaaaaaaaaa", "run-started", map[string]any{"caller": "claude"})
				ev.HarnessSession = strPtr("sess-1")
				if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), ev, true, true, baseNow); err != nil {
					t.Fatal(err)
				}
			},
			payload: map[string]any{"message_tail": "prose"}, want: "run_in_flight", classify: true,
		},
		{
			name: "run_finished",
			setup: func(t *testing.T, h *DbHandle) {
				ev := runEvent("aaaaaaaaaaaa", "run-started", map[string]any{"caller": "claude"})
				ev.HarnessSession = strPtr("sess-1")
				if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), ev, true, true, baseNow); err != nil {
					t.Fatal(err)
				}
				fin := runEvent("aaaaaaaaaaaa", "run-finished", map[string]any{
					"phase": "p", "exit_code": 0, "contract_status": "ok", "report_path": "/r",
					"summary": "ok", "head_sha": nil, "result": "success",
				})
				if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), fin, true, true, baseNow); err != nil {
					t.Fatal(err)
				}
			},
			payload: map[string]any{"message_tail": "prose"}, want: "run_finished", classify: true,
		},
		{
			name: "abandoned empty tail", payload: map[string]any{"message_tail": "   \n  "},
			want: "abandoned", classify: true,
		},
		{
			name: "deferred", payload: map[string]any{"message_tail": "ambiguous prose"},
			want: "deferred", classify: true,
		},
		{
			name: "classifier off", payload: map[string]any{"message_tail": "ambiguous prose"},
			want: "classifier-off", classify: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := openMemory(t)
			if tc.setup != nil {
				tc.setup(t, h)
			}
			ev := stopEvent("%1", tc.payload)
			if tc.name == "run_in_flight" || tc.name == "run_finished" {
				ev.HarnessSession = strPtr("sess-1")
			}
			if tc.emitter != "" {
				ev.Emitter = tc.emitter
			}
			row, err := InsertWorkflowEvent(testCtx(), h.Writer(), ev, true, tc.classify, baseNow)
			if err != nil {
				t.Fatal(err)
			}
			if got := row.Payload["capsule_rule"]; got != tc.want {
				t.Fatalf("rule = %v want %s payload=%v", got, tc.want, row.Payload)
			}
			version := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE id = ?", row.ID)
			if version != 1 {
				t.Fatalf("row missing")
			}
		})
	}
}

func TestInsertWorkflowEventDerivedStatus(t *testing.T) {
	h := openMemory(t)
	row, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "merge-question", "capsule_status": "needs_input", "capsule_attempts": 0,
		"merge_ask": 1, "merge_branch": "feat/x", "merge_target": "main", "merge_head_sha": nil,
	}), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if row.Payload["capsule_status"] != "needs_input" || row.Source != "deterministic" {
		t.Fatalf("row = %#v", row)
	}
	deferred, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%2", map[string]any{"message_tail": "text"}), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if deferred.Payload["capsule_attempts"] != 0 || deferred.Source != "behavioral" {
		t.Fatalf("deferred = %#v", deferred)
	}
}

func TestInsertWorkflowEventDuplicateRunFinished(t *testing.T) {
	h := openMemory(t)
	fin := runEvent("aaaaaaaaaaaa", "run-finished", map[string]any{
		"phase": "p", "exit_code": 0, "contract_status": "ok", "report_path": "/r",
		"summary": "ok", "head_sha": nil, "result": "success",
	})
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), fin, true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), fin, true, true, baseNow); err == nil || err.Error() != RunAlreadyFinished {
		t.Fatalf("err = %v", err)
	}
}

func TestInsertWorkflowEventIdempotentAuditRows(t *testing.T) {
	h := openMemory(t)
	merge := core.IngressEvent{Project: testProject, Role: "lead", Type: "merge-approved", Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"target": "main", "merge_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}
	first, err := InsertWorkflowEvent(testCtx(), h.Writer(), merge, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	second, err := InsertWorkflowEvent(testCtx(), h.Writer(), merge, true, true, baseNow.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if first.ID != second.ID {
		t.Fatalf("merge-approved duplicated: %d %d", first.ID, second.ID)
	}
	pr := core.IngressEvent{Project: testProject, Role: "lead", Type: "pr-opened", Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"branch": "b", "sha": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}
	p1, err := InsertWorkflowEvent(testCtx(), h.Writer(), pr, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	p2, err := InsertWorkflowEvent(testCtx(), h.Writer(), pr, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if p1.ID != p2.ID {
		t.Fatalf("pr-opened duplicated")
	}
}

func TestInsertWorkflowEventDeliveryGating(t *testing.T) {
	h := openMemory(t)
	// pane-less question is terminal local with an audit mutation
	paneLess := questionEvent("tu-1", "%1")
	paneLess.Pane = nil
	paneLess.TmuxIncarnation = nil
	row, err := InsertWorkflowEvent(testCtx(), h.Writer(), paneLess, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if row.Delivery != "local" {
		t.Fatalf("pane-less delivery = %s", row.Delivery)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-question-expired'"); got != 1 {
		t.Fatalf("expired mutations = %d", got)
	}
	// local policy
	local := core.IngressEvent{Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "claude-userprompt", Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{}}
	if row, err := InsertWorkflowEvent(testCtx(), h.Writer(), local, true, true, baseNow); err != nil || row.Delivery != "local" {
		t.Fatalf("local policy row=%#v err=%v", row, err)
	}
	// AFK off
	if err := SetForwardTypes(testCtx(), h.Writer(), []string{"question"}, baseNow); err != nil {
		t.Fatal(err)
	}
	q, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-2", "%2"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if q.Delivery != "local" {
		t.Fatalf("afk off delivery = %s", q.Delivery)
	}
	// AFK on but type not opted in
	if err := SetAfk(testCtx(), h.Writer(), true, baseNow); err != nil {
		t.Fatal(err)
	}
	if err := SetForwardTypes(testCtx(), h.Writer(), []string{"attention-needed"}, baseNow); err != nil {
		t.Fatal(err)
	}
	q, err = InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-3", "%3"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if q.Delivery != "local" {
		t.Fatalf("type gate delivery = %s", q.Delivery)
	}
	// webhook off
	if err := SetForwardTypes(testCtx(), h.Writer(), []string{"question"}, baseNow); err != nil {
		t.Fatal(err)
	}
	q, err = InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-4", "%4"), false, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if q.Delivery != "local" {
		t.Fatalf("webhook gate delivery = %s", q.Delivery)
	}
	// pending
	first, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-5", "%5"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if first.Delivery != "pending" {
		t.Fatalf("pending delivery = %s", first.Delivery)
	}
	if _, err := MarkWorkflowEventsDelivered(testCtx(), h.Writer(), []int64{first.ID}, baseNow); err != nil {
		t.Fatal(err)
	}
	// suppression by a pending/delivered question on the pane
	if err := SetForwardTypes(testCtx(), h.Writer(), []string{"question", "attention-needed"}, baseNow); err != nil {
		t.Fatal(err)
	}
	attention := core.IngressEvent{Project: testProject, Role: "lead", Type: "attention-needed", Source: "behavioral",
		Emitter: "claude-notification", Pane: strPtr("%5"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"reason": "needs input"}}
	row, err = InsertWorkflowEvent(testCtx(), h.Writer(), attention, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if row.Delivery != "suppressed" {
		t.Fatalf("suppressed delivery = %s", row.Delivery)
	}
}

func TestClassifyDeferredAttempts(t *testing.T) {
	h := openMemory(t)
	row, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{"message_tail": "prose"}), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 4; i++ {
		settled, err := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), row.ID, ClassifyOutcome{Failed: true})
		if err != nil || !settled {
			t.Fatalf("attempt %d settled=%v err=%v", i, settled, err)
		}
		payload := scanReaderOne[string](t, h.Reader(), "SELECT json_extract(payload, '$.capsule_rule') FROM workflow_events WHERE id = ?", row.ID)
		attempts := scanReaderOne[int](t, h.Reader(), "SELECT json_extract(payload, '$.capsule_attempts') FROM workflow_events WHERE id = ?", row.ID)
		if payload != "deferred" || attempts != i {
			t.Fatalf("attempt %d rule=%s attempts=%d", i, payload, attempts)
		}
	}
	if settled, err := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), row.ID, ClassifyOutcome{Failed: true}); err != nil || !settled {
		t.Fatalf("fifth settled=%v err=%v", settled, err)
	}
	payload := scanReaderOne[string](t, h.Reader(), "SELECT json_extract(payload, '$.capsule_rule') FROM workflow_events WHERE id = ?", row.ID)
	attempts := scanReaderOne[int](t, h.Reader(), "SELECT json_extract(payload, '$.capsule_attempts') FROM workflow_events WHERE id = ?", row.ID)
	if payload != "abandoned" || attempts != 5 {
		t.Fatalf("after 5: rule=%s attempts=%d", payload, attempts)
	}
	if settled, _ := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), row.ID, ClassifyOutcome{Failed: true}); settled {
		t.Fatal("sixth attempt must not settle")
	}
}

func TestListPendingDeferredAndSessions(t *testing.T) {
	h := openMemory(t)
	setAfkAllForward(t, h)
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu", "%1"), true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	row, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%2", map[string]any{"message_tail": "prose"}), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	pending, err := ListPendingWorkflowEvents(testCtx(), h.Reader(), 50)
	if err != nil {
		t.Fatal(err)
	}
	if len(pending) != 1 || pending[0].Type != "question" {
		t.Fatalf("pending = %#v", pending)
	}
	deferred, err := ListDeferredWorkflowEvents(testCtx(), h.Reader(), 20)
	if err != nil {
		t.Fatal(err)
	}
	if len(deferred) != 1 || deferred[0].MessageTail != "prose" {
		t.Fatalf("deferred = %#v", deferred)
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: testProject, Session: "sess", Pane: "%1", Role: "lead", TmuxIncarnation: testIncarnation,
	}, baseNow); err != nil {
		t.Fatal(err)
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: "p2", Session: "sess2", Pane: "%1", Role: "lead", TmuxIncarnation: testIncarnation,
	}, baseNow.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT project FROM workflow_sessions WHERE pane = '%1'"); got != "p2" {
		t.Fatalf("session project = %s", got)
	}
	_ = row
}

func TestStalenessEvaluationAndDedup(t *testing.T) {
	h := openMemory(t)
	setAfkAllForward(t, h)
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation)
			 VALUES (?, ?, 'lead', 'turn-stopped', 'deterministic', 'claude-stop', ?, 'local', '%1', ?)`,
			FormatTS(baseNow.Add(-3*time.Hour)), testProject,
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, testIncarnation)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	live := map[string]struct{}{"%1": {}}
	result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, live, strPtr(testIncarnation), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if result.Checked != 1 || len(result.Candidates) != 1 || result.Candidates[0].Reason != "no-signal" {
		t.Fatalf("result = %#v", result)
	}
	inserted, err := MaybeInsertStalenessAlert(testCtx(), h.Writer(), result.Candidates[0], baseNow, true, true)
	if err != nil || !inserted {
		t.Fatalf("inserted=%v err=%v", inserted, err)
	}
	inserted, err = MaybeInsertStalenessAlert(testCtx(), h.Writer(), result.Candidates[0], baseNow, true, true)
	if err != nil || inserted {
		t.Fatalf("dedup inserted=%v err=%v", inserted, err)
	}
	alerts := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE emitter = 'jaxos' AND type = 'attention-needed'")
	if alerts != 1 {
		t.Fatalf("alerts = %d", alerts)
	}
	if err := SetAfk(testCtx(), h.Writer(), false, baseNow); err != nil {
		t.Fatal(err)
	}
	inserted, err = MaybeInsertStalenessAlert(testCtx(), h.Writer(), result.Candidates[0], baseNow, true, true)
	if err != nil || inserted {
		t.Fatalf("afk-off inserted=%v err=%v", inserted, err)
	}
}

func TestStalenessEvaluationUsesCommittedWALSnapshot(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	var oldID int64
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		result, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation)
			 VALUES (?, ?, 'lead', 'turn-stopped', 'deterministic', 'claude-stop', ?, 'local', '%1', ?)`,
			FormatTS(baseNow.Add(-3*time.Hour)), testProject,
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, testIncarnation)
		if err != nil {
			return err
		}
		oldID, err = result.LastInsertId()
		return err
	}); err != nil {
		t.Fatal(err)
	}

	live := map[string]struct{}{"%1": {}}
	var candidate StalenessCandidate
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		if _, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation)
			 VALUES (?, ?, 'lead', 'turn-started', 'deterministic', 'claude-pretool', '{}', 'local', '%1', ?)`,
			FormatTS(baseNow.Add(-time.Minute)), testProject, testIncarnation); err != nil {
			return err
		}
		type evalOutcome struct {
			result StalenessResult
			err    error
		}
		evalCh := make(chan evalOutcome, 1)
		go func() {
			result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, live, strPtr(testIncarnation), nil, true)
			evalCh <- evalOutcome{result: result, err: err}
		}()
		select {
		case outcome := <-evalCh:
			if outcome.err != nil {
				return outcome.err
			}
			if len(outcome.result.Candidates) != 1 {
				return fmt.Errorf("candidates = %#v", outcome.result.Candidates)
			}
			candidate = outcome.result.Candidates[0]
			return nil
		case <-time.After(5 * time.Second):
			return errors.New("staleness evaluation blocked on held writer transaction")
		}
	}); err != nil {
		t.Fatal(err)
	}
	if candidate.Reason != "no-signal" || candidate.ReferenceEventID != oldID {
		t.Fatalf("candidate = %#v want reference %d", candidate, oldID)
	}
	inserted, err := MaybeInsertStalenessAlert(testCtx(), h.Writer(), candidate, baseNow, true, true)
	if err != nil || inserted {
		t.Fatalf("stale alert after newer turn committed: inserted=%v err=%v", inserted, err)
	}
}

func TestStalenessBoundaryCases(t *testing.T) {
	insert := func(t *testing.T, h *DbHandle, columns string, args ...any) int64 {
		t.Helper()
		var id int64
		if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			result, err := tx.ExecContext(testCtx(), "INSERT INTO workflow_events "+columns, args...)
			if err != nil {
				return err
			}
			id, err = result.LastInsertId()
			return err
		}); err != nil {
			t.Fatal(err)
		}
		return id
	}
	const eventColumns = `(ts, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation)
		VALUES (?, ?, 'lead', ?, 'deterministic', ?, ?, 'local', '%1', ?)`

	t.Run("no stop", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		startID := insert(t, h, eventColumns,
			FormatTS(baseNow.Add(-3*time.Hour)), testProject, "turn-started", "claude-pretool", "{}", testIncarnation)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{"%1": {}}, strPtr(testIncarnation), nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 1 || result.Candidates[0].Reason != "no-signal" || result.Candidates[0].ReferenceEventID != startID {
			t.Fatalf("result = %#v want no-signal at %d", result, startID)
		}
	})

	t.Run("latest start supersedes stop", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		insert(t, h, eventColumns,
			FormatTS(baseNow.Add(-3*time.Hour)), testProject, "turn-stopped", "claude-stop",
			`{"capsule_status":"waiting","capsule_minutes":10}`, testIncarnation)
		startID := insert(t, h, eventColumns,
			FormatTS(baseNow.Add(-2*time.Hour-30*time.Minute)), testProject, "turn-started", "claude-pretool", "{}", testIncarnation)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{"%1": {}}, strPtr(testIncarnation), nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 1 || result.Candidates[0].Reason != "no-signal" || result.Candidates[0].ReferenceEventID != startID {
			t.Fatalf("result = %#v want no-signal at %d", result, startID)
		}
	})

	t.Run("settled stop skips fallback", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		insert(t, h, eventColumns,
			FormatTS(baseNow.Add(-3*time.Hour)), testProject, "turn-stopped", "claude-stop",
			`{"capsule_status":"done"}`, testIncarnation)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{"%1": {}}, strPtr(testIncarnation), nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 0 {
			t.Fatalf("result = %#v", result)
		}
	})
}

func TestStalenessCodexLaterStartSuppressesPriorStop(t *testing.T) {
	threadID := "0191f0aa-dddd-7000-8000-0000000000ce"
	snap := &core.CodexSnapshot{Ok: true, Threads: []core.CodexThread{{ThreadID: threadID, Status: "idle"}}}
	h := openMemory(t)
	setAfkAllForward(t, h)
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		if _, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, harness_session)
			 VALUES (?, ?, 'lead', 'turn-stopped', 'deterministic', 'codex-stop', ?, 'local', ?)`,
			FormatTS(baseNow.Add(-3*time.Hour)), testProject,
			`{"capsule_status":"waiting","capsule_minutes":10}`, threadID); err != nil {
			return err
		}
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, harness_session)
			 VALUES (?, ?, 'lead', 'turn-started', 'deterministic', 'codex-userprompt', '{}', 'local', ?)`,
			FormatTS(baseNow.Add(-time.Hour)), testProject, threadID)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 0 {
		t.Fatalf("result = %#v", result)
	}
}

func TestStalenessPossiblyStuckWaiting(t *testing.T) {
	h := openMemory(t)
	setAfkAllForward(t, h)
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation)
			 VALUES (?, ?, 'lead', 'turn-stopped', 'deterministic', 'claude-stop', ?, 'local', '%1', ?)`,
			FormatTS(baseNow.Add(-2*time.Hour)), testProject,
			`{"capsule_status":"waiting","capsule_minutes":10}`, testIncarnation)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{"%1": {}}, strPtr(testIncarnation), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 1 || result.Candidates[0].Reason != "possibly-stuck" {
		t.Fatalf("result = %#v", result)
	}
	if result.NullIncarn != 0 {
		t.Fatalf("null incarnation = %d", result.NullIncarn)
	}
}

func TestStalenessCodexExcludesPendingAttentionAndRunInFlight(t *testing.T) {
	threadID := "0191f0aa-dddd-7000-8000-0000000000cd"
	snap := &core.CodexSnapshot{
		Ok:      true,
		Threads: []core.CodexThread{{ThreadID: threadID, Status: "idle"}},
	}
	insertOldCodexStop := func(t *testing.T, h *DbHandle) {
		t.Helper()
		err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			_, err := tx.ExecContext(testCtx(),
				`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, harness_session)
				 VALUES (?, ?, 'lead', 'turn-stopped', 'deterministic', 'codex-stop', ?, 'local', ?)`,
				FormatTS(baseNow.Add(-3*time.Hour)), testProject,
				`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, threadID)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
	}

	t.Run("pendingAttention suppresses evaluate and insert revalidation", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		insertOldCodexStop(t, h)

		// Baseline candidate before permission attention arrives.
		baseRes, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
		if err != nil || len(baseRes.Candidates) != 1 || baseRes.Candidates[0].Reason != "no-signal" {
			t.Fatalf("baseline = %#v err=%v", baseRes, err)
		}

		// Record codex-permission attention with no later turn-started.
		err = h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			_, err := tx.ExecContext(testCtx(),
				`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, harness_session)
				 VALUES (?, ?, 'lead', 'attention-needed', 'deterministic', 'codex-permission', '{"reason":"approval"}', 'local', ?)`,
				FormatTS(baseNow.Add(-3*time.Hour+time.Second)), testProject, threadID)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}

		res, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
		if err != nil || len(res.Candidates) != 0 {
			t.Fatalf("expected 0 candidates with pendingAttention, got %#v err=%v", res, err)
		}
		inserted, err := MaybeInsertStalenessAlert(testCtx(), h.Writer(), baseRes.Candidates[0], baseNow, true, true)
		if err != nil || inserted {
			t.Fatalf("revalidation should suppress alert: inserted=%v err=%v", inserted, err)
		}
	})

	t.Run("runInFlight suppresses evaluate and insert revalidation until run-finished", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		insertOldCodexStop(t, h)

		baseRes, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
		if err != nil || len(baseRes.Candidates) != 1 || baseRes.Candidates[0].Reason != "no-signal" {
			t.Fatalf("baseline = %#v err=%v", baseRes, err)
		}

		// Insert a caller_session-only run-started row with NULL harness_session
		// (matching legacy or caller-linked rows where linkage lives only in payload).
		if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			_, execErr := tx.ExecContext(testCtx(),
				`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, harness_session)
				 VALUES (?, 'bbbbbbbbbbbb', 'p1', 'builder', 'run-started', 'deterministic', 'wrapper', ?, 'local', NULL)`,
				FormatTS(baseNow), `{"caller":"codex","caller_session":"`+threadID+`"}`)
			return execErr
		}); err != nil {
			t.Fatal(err)
		}

		res, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
		if err != nil || len(res.Candidates) != 0 {
			t.Fatalf("expected 0 candidates with runInFlight, got %#v err=%v", res, err)
		}
		inserted, err := MaybeInsertStalenessAlert(testCtx(), h.Writer(), baseRes.Candidates[0], baseNow, true, true)
		if err != nil || inserted {
			t.Fatalf("revalidation should suppress alert: inserted=%v err=%v", inserted, err)
		}

		fin := runEvent("bbbbbbbbbbbb", "run-finished", map[string]any{
			"phase": "p", "exit_code": 0, "contract_status": "ok", "report_path": "/r",
			"summary": "ok", "head_sha": nil, "result": "success",
		})
		if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), fin, true, true, baseNow); err != nil {
			t.Fatal(err)
		}

		res, err = EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
		if err != nil || len(res.Candidates) != 1 {
			t.Fatalf("expected 1 candidate after run-finished, got %#v err=%v", res, err)
		}
		inserted, err = MaybeInsertStalenessAlert(testCtx(), h.Writer(), res.Candidates[0], baseNow, true, true)
		if err != nil || !inserted {
			t.Fatalf("expected alert after run-finished: inserted=%v err=%v", inserted, err)
		}
	})
}

func TestReadSessionNames(t *testing.T) {
	home := t.TempDir()
	write := func(rel, content string) {
		path := home + "/" + rel
		if err := mkdirAndWrite(path, content); err != nil {
			t.Fatal(err)
		}
	}
	write(".claude/sessions/1.json", `{"sessionId":"s1","name":"  My Session  "}`)
	write(".claude-switch/accounts/a/sessions/2.json", `{"sessionId":"s2","name":"Alt"}`)
	write(".codex/session_index.jsonl", "{\"id\":\"s3\",\"thread_name\":\"Codex One\"}\n{\"id\":\"s3\",\"thread_name\":\"\"}\n{\"id\":\"s4\",\"thread_name\":\"Codex Two\"}\n")
	agyPath := filepath.Join(home, ".gemini", "antigravity-cli", "conversation_summaries.db")
	if err := os.MkdirAll(filepath.Dir(agyPath), 0o755); err != nil {
		t.Fatal(err)
	}
	handle, err := sql.Open("sqlite", agyPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := handle.Exec("CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT)"); err != nil {
		t.Fatal(err)
	}
	if _, err := handle.Exec("INSERT INTO conversation_summaries VALUES ('s5', 'Agy Chat')"); err != nil {
		t.Fatal(err)
	}
	_ = handle.Close()
	if names := ReadSessionNames(home); names["s1"] != "My Session" || names["s2"] != "Alt" || names["s4"] != "Codex Two" || names["s3"] != "" || names["s5"] != "Agy Chat" {
		t.Fatalf("names = %v", names)
	}
}

func TestSanitizeSessionNameStripsLineBreaks(t *testing.T) {
	got, ok := SanitizeSessionName("First\nSecond\r\nThird")
	if !ok || got != "FirstSecondThird" {
		t.Fatalf("SanitizeSessionName = %q, %v; want FirstSecondThird, true", got, ok)
	}
	if got, ok := SanitizeSessionName(" \r\n\t\x00\x7f "); ok || got != "" {
		t.Fatalf("control-only SanitizeSessionName = %q, %v; want \"\", false", got, ok)
	}
}

func mkdirAndWrite(path, content string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, []byte(content), 0o644)
}
