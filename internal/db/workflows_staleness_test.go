package db

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func insertStaleEventTx(t *testing.T, tx *Tx, ts, project, role, eventType, emitter, payload string, pane, incarnation, harness *string) int64 {
	t.Helper()
	decoded := parseStoredPayload(payload)
	var runID *string
	if raw, ok := decoded["run_id"].(string); ok && raw != "" {
		runID = &raw
	}
	result, err := tx.ExecContext(testCtx(),
		`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation, harness_session)
		 VALUES (?, ?, ?, ?, ?, 'deterministic', ?, ?, 'local', ?, ?, ?)`,
		ts, runID, project, role, eventType, emitter, payload, pane, incarnation, harness)
	if err != nil {
		t.Fatal(err)
	}
	id, err := result.LastInsertId()
	if err != nil {
		t.Fatal(err)
	}
	if err := applyWorkflowStateChangeTx(testCtx(), tx, workflowStateChange{
		EventID: id, EventType: eventType, Project: project, RunID: runID, Payload: decoded,
	}); err != nil {
		t.Fatal(err)
	}
	return id
}

func insertStaleEvent(t *testing.T, h *DbHandle, ts, project, role, eventType, emitter, payload string, pane, incarnation, harness *string) int64 {
	t.Helper()
	var id int64
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		id = insertStaleEventTx(t, tx, ts, project, role, eventType, emitter, payload, pane, incarnation, harness)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return id
}

func TestListUnfinishedRunStartedProjection(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	ts := func(offset time.Duration) string { return core.FormatTS(now.Add(offset)) }

	firstID := insertHubEvent(t, h, "p1", "run-started", "wrapper", ts(-3*time.Minute), nil, nil, nil,
		map[string]any{"run_id": "aaaaaaaaaaaa", "role": "builder", "phase": "p1"})
	secondID := insertHubEvent(t, h, "p1", "run-started", "wrapper", ts(-2*time.Minute), nil, nil, nil,
		map[string]any{"run_id": "aaaaaaaaaaaa", "role": "builder", "phase": "p2"})
	insertHubEvent(t, h, "p1", "run-started", "jaxos", ts(-time.Minute), nil, nil, nil,
		map[string]any{"run_id": "bbbbbbbbbbbb", "role": "builder"})
	insertHubEvent(t, h, "p1", "run-started", "wrapper", ts(-time.Minute), nil, nil, nil,
		map[string]any{"run_id": "cccccccccccc", "role": "builder"})
	insertHubEvent(t, h, "p1", "run-finished", "jaxos", ts(0), nil, nil, nil,
		map[string]any{"run_id": "cccccccccccc", "role": "builder", "contract_status": "ok", "result": "success"})
	insertHubEvent(t, h, "p1", "run-started", "wrapper", ts(-time.Minute), nil, nil, nil,
		map[string]any{"run_id": "dddddddddddd", "role": "builder"})
	insertHubEvent(t, h, "p2", "run-started", "wrapper", ts(-time.Minute), nil, nil, nil,
		map[string]any{"run_id": "dddddddddddd", "role": "builder"})
	insertHubEvent(t, h, "p2", "run-finished", "wrapper", ts(0), nil, nil, nil,
		map[string]any{"run_id": "dddddddddddd", "role": "builder", "contract_status": "ok", "result": "success"})
	reviewerID := insertHubEvent(t, h, "p1", "run-started", "wrapper", ts(-90*time.Second), nil, nil, nil,
		map[string]any{"run_id": "eeeeeeeeeeee", "role": "reviewer", "phase": "review"})

	candidates, err := ListUnfinishedRunStarted(testCtx(), h.Reader())
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 3 {
		t.Fatalf("candidates = %+v", candidates)
	}
	wantIDs := []int64{firstID, secondID, reviewerID}
	wantRoles := []string{"builder", "builder", "reviewer"}
	wantPhases := []string{"p1", "p2", "review"}
	wantRuns := []string{"aaaaaaaaaaaa", "aaaaaaaaaaaa", "eeeeeeeeeeee"}
	for i, candidate := range candidates {
		if candidate.RunID != wantRuns[i] || candidate.Project != "p1" || candidate.Role != wantRoles[i] {
			t.Fatalf("candidate %d = %+v", i, candidate)
		}
		if candidate.Payload["phase"] != wantPhases[i] {
			t.Fatalf("candidate %d payload = %+v", i, candidate.Payload)
		}
	}
	// Original timestamps and roles survive duplicate starts in ID order.
	if candidates[0].Ts != ts(-3*time.Minute) || candidates[1].Ts != ts(-2*time.Minute) {
		t.Fatalf("candidate timestamps = %q, %q", candidates[0].Ts, candidates[1].Ts)
	}
	if _, ok := candidates[0].Payload["run_id"].(string); !ok {
		t.Fatalf("candidate payload not decoded: %+v", candidates[0].Payload)
	}
	if candidates[0].Payload["run_id"] != "aaaaaaaaaaaa" {
		t.Fatalf("candidate run id payload = %+v", candidates[0].Payload)
	}
	_ = wantIDs

	plan := strings.Join(explainQueryPlan(t, h, unfinishedRunStartedQuery), "\n")
	if !strings.Contains(plan, "SEARCH s USING INDEX workflow_events_executions") {
		t.Fatalf("unfinished query must look up starts through workflow_events_executions:\n%s", plan)
	}
	if strings.Contains(plan, "SCAN workflow_events") {
		t.Fatalf("unfinished query must not scan workflow_events:\n%s", plan)
	}
}

func TestStalenessBatchStatementsHeldConstant(t *testing.T) {
	incarnation := "100:200"
	seedPanes := func(t *testing.T, count int) (*DbHandle, map[string]struct{}) {
		t.Helper()
		h := openMemory(t)
		setAfkAllForward(t, h)
		live := make(map[string]struct{}, count)
		for i := 0; i < count; i++ {
			pane := "%" + string(rune('1'+i))
			live[pane] = struct{}{}
			insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "claude-stop",
				`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, strPtr(pane), &incarnation, nil)
		}
		return h, live
	}
	run := func(t *testing.T, count int) (int, StalenessResult) {
		t.Helper()
		h, live := seedPanes(t, count)
		var observed []string
		h.Reader().onQuery = func(query string) { observed = append(observed, query) }
		defer func() { h.Reader().onQuery = nil }()
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, live, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if result.Checked != count || len(result.Candidates) != count {
			t.Fatalf("count=%d result = %#v", count, result)
		}
		if len(observed) == 0 {
			t.Fatal("no SQL statements observed")
		}
		for i, query := range observed {
			if strings.TrimSpace(query) == "" {
				t.Fatalf("statement %d was empty", i)
			}
		}
		return len(observed), result
	}
	oneCount, _ := run(t, 1)
	nineCount, _ := run(t, 9)
	if oneCount != nineCount {
		t.Fatalf("statement counts differ: one=%d nine=%d", oneCount, nineCount)
	}
	if oneCount != 4 {
		t.Fatalf("pane statement count = %d, want 4", oneCount)
	}
}

func TestStalenessBatchStatementsHeldConstantCodex(t *testing.T) {
	seedThreads := func(t *testing.T, count int) (*DbHandle, *core.CodexSnapshot) {
		t.Helper()
		h := openMemory(t)
		setAfkAllForward(t, h)
		threads := make([]core.CodexThread, 0, count)
		for i := 0; i < count; i++ {
			threadID := fmt.Sprintf("0191f0aa-dddd-7000-8000-0000000000%02d", i+1)
			threads = append(threads, core.CodexThread{ThreadID: threadID, Status: "idle"})
			insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "codex-stop",
				`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, nil, nil, &threadID)
		}
		return h, &core.CodexSnapshot{Ok: true, Threads: threads}
	}
	run := func(t *testing.T, count int) int {
		t.Helper()
		h, snap := seedThreads(t, count)
		var observed []string
		h.Reader().onQuery = func(query string) { observed = append(observed, query) }
		defer func() { h.Reader().onQuery = nil }()
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, snap, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != count {
			t.Fatalf("count=%d result = %#v", count, result)
		}
		if len(observed) != 6 {
			t.Fatalf("codex statement count = %d, want 6", len(observed))
		}
		return len(observed)
	}
	if one, nine := run(t, 1), run(t, 9); one != nine {
		t.Fatalf("codex statement counts differ: one=%d nine=%d", one, nine)
	}
}

func TestStalenessEvidenceProjection(t *testing.T) {
	incarnation := "100:200"
	t.Run("telemetry only and retained telemetry merge", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		pane := "%1"
		telemetryID := insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "tool-used", "claude-toolused", `{}`, &pane, &incarnation, nil)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if result.Checked != 1 || len(result.Candidates) != 1 {
			t.Fatalf("telemetry-only result = %#v", result)
		}
		candidate := result.Candidates[0]
		if candidate.Reason != "no-signal" || candidate.ReferenceEventID != telemetryID || candidate.Role != "lead" {
			t.Fatalf("telemetry-only candidate = %#v", candidate)
		}
		if candidate.Payload["reference_event_id"] != telemetryID {
			t.Fatalf("telemetry-only payload = %#v", candidate.Payload)
		}

		h2 := openMemory(t)
		setAfkAllForward(t, h2)
		stopID := insertStaleEvent(t, h2, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "claude-stop",
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, &pane, &incarnation, nil)
		insertStaleEvent(t, h2, core.FormatTS(baseNow.Add(-time.Hour)), testProject, "lead", "tool-used", "claude-toolused", `{}`, &pane, &incarnation, nil)
		result, err = EvaluateStaleness(testCtx(), h2.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 0 {
			t.Fatalf("newer retained telemetry must keep quiet window open: %#v", result)
		}
		if err := h2.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			_, err := tx.ExecContext(testCtx(), "DELETE FROM workflow_events WHERE type = 'tool-used'")
			return err
		}); err != nil {
			t.Fatal(err)
		}
		result, err = EvaluateStaleness(testCtx(), h2.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 1 || result.Candidates[0].ReferenceEventID != stopID {
			t.Fatalf("pruned telemetry fallback = %#v want ref %d", result, stopID)
		}
	})

	t.Run("null incarnation counted before matching", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		pane := "%1"
		insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "claude-stop",
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, &pane, nil, nil)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if result.Checked != 0 || result.NullIncarn != 1 || len(result.Candidates) != 0 {
			t.Fatalf("null incarnation result = %#v", result)
		}
	})

	t.Run("reused pane selects newest incarnation", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		pane := "%1"
		oldIncarnation := "300:400"
		insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "claude-stop",
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, &pane, &incarnation, nil)
		insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-time.Minute)), testProject, "lead", "turn-started", "claude-pretool", `{}`, &pane, &oldIncarnation, nil)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if result.Checked != 0 || len(result.Candidates) != 0 {
			t.Fatalf("reused pane result = %#v", result)
		}
	})

	t.Run("stop followed by turn in second project", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		pane := "%1"
		insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), "p1", "lead", "turn-stopped", "claude-stop",
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, &pane, &incarnation, nil)
		turnID := insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-time.Hour)), "p2", "lead", "turn-started", "claude-pretool", `{}`, &pane, &incarnation, nil)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 0 || result.Checked != 1 {
			t.Fatalf("cross-project turn result = %#v want turn %d", result, turnID)
		}
	})

	t.Run("settled stops suppress quiet fallback", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		pane := "%1"
		for i, status := range []string{"done", "needs_input", "blocked"} {
			eventPane := "%" + string(rune('1'+i))
			insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "claude-stop",
				`{"capsule_status":"`+status+`"}`, strPtr(eventPane), &incarnation, nil)
			result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{eventPane: {}}, &incarnation, nil, true)
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Candidates) != 0 {
				t.Fatalf("settled stop %s result = %#v", status, result)
			}
		}
		_ = pane
	})

	t.Run("failed and non-idle sources", func(t *testing.T) {
		h := openMemory(t)
		setAfkAllForward(t, h)
		threadID := "0191f0aa-dddd-7000-8000-000000000300"
		insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "codex-stop",
			`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, nil, nil, &threadID)
		result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, &core.CodexSnapshot{Ok: false}, false)
		if err != nil {
			t.Fatal(err)
		}
		if result.CodexSourceOK || result.TmuxSourceOK || len(result.Candidates) != 0 {
			t.Fatalf("failed sources result = %#v", result)
		}
		nonIdle := &core.CodexSnapshot{Ok: true, Threads: []core.CodexThread{
			{ThreadID: threadID, Status: "idle"},
			{ThreadID: threadID, Status: "running"},
		}}
		result, err = EvaluateStaleness(testCtx(), h.Reader(), baseNow, nil, nil, nonIdle, true)
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Candidates) != 0 {
			t.Fatalf("last snapshot entry must win non-idle: %#v", result)
		}
	})
}

func TestStalenessWriteSideRaceAndDedup(t *testing.T) {
	h := openMemory(t)
	setAfkAllForward(t, h)
	pane := "%1"
	incarnation := testIncarnation
	oldID := insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-3*time.Hour)), testProject, "lead", "turn-stopped", "claude-stop",
		`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, &pane, &incarnation, nil)
	result, err := EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
	if err != nil || len(result.Candidates) != 1 || result.Candidates[0].ReferenceEventID != oldID {
		t.Fatalf("baseline = %#v err=%v", result, err)
	}
	newID := insertStaleEvent(t, h, core.FormatTS(baseNow.Add(-2*time.Hour-30*time.Minute)), testProject, "lead", "turn-stopped", "claude-stop",
		`{"capsule_status":"unknown","capsule_rule":"abandoned"}`, &pane, &incarnation, nil)
	inserted, err := MaybeInsertStalenessAlert(testCtx(), h.Writer(), result.Candidates[0], baseNow, true, true)
	if err != nil || inserted {
		t.Fatalf("obsolete candidate inserted=%v err=%v", inserted, err)
	}
	result, err = EvaluateStaleness(testCtx(), h.Reader(), baseNow, map[string]struct{}{pane: {}}, &incarnation, nil, true)
	if err != nil || len(result.Candidates) != 1 || result.Candidates[0].ReferenceEventID != newID {
		t.Fatalf("refreshed = %#v err=%v", result, err)
	}
	inserted, err = MaybeInsertStalenessAlert(testCtx(), h.Writer(), result.Candidates[0], baseNow, true, true)
	if err != nil || !inserted {
		t.Fatalf("refreshed insert=%v err=%v", inserted, err)
	}
	inserted, err = MaybeInsertStalenessAlert(testCtx(), h.Writer(), result.Candidates[0], baseNow, true, true)
	if err != nil || inserted {
		t.Fatalf("duplicate insert=%v err=%v", inserted, err)
	}
}
