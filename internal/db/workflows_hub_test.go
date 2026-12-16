package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func insertRawEvent(t *testing.T, h *DbHandle, project, eventType, emitter, ts string, pane, incarnation, harness *string, payload map[string]any) int64 {
	t.Helper()
	var id int64
	err := h.Writer().WriteTx(context.Background(), func(tx *Tx) error {
		encoded := []byte(nil)
		if payload != nil {
			data, err := json.Marshal(payload)
			if err != nil {
				return err
			}
			encoded = data
		}
		var runID *string
		if raw, ok := payload["run_id"].(string); ok {
			runID = &raw
		}
		role := "lead"
		if raw, ok := payload["role"].(string); ok {
			role = raw
		}
		delivery := "local"
		if raw, ok := payload["delivery"].(string); ok {
			delivery = raw
		}
		result, err := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation, harness_session)
			 VALUES (?, ?, ?, ?, ?, 'deterministic', ?, ?, ?, ?, ?, ?)`,
			ts, runID, project, role, eventType, emitter, encoded, delivery, pane, incarnation, harness)
		if err != nil {
			return err
		}
		id, err = result.LastInsertId()
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func insertHubEvent(t *testing.T, h *DbHandle, project, eventType, emitter, ts string, pane, incarnation, harness *string, payload map[string]any) int64 {
	t.Helper()
	var id int64
	err := h.Writer().WriteTx(context.Background(), func(tx *Tx) error {
		encoded := []byte(nil)
		if payload != nil {
			data, err := json.Marshal(payload)
			if err != nil {
				return err
			}
			encoded = data
		}
		var runID *string
		if raw, ok := payload["run_id"].(string); ok {
			runID = &raw
		}
		role := "lead"
		if raw, ok := payload["role"].(string); ok {
			role = raw
		}
		delivery := "local"
		if raw, ok := payload["delivery"].(string); ok {
			delivery = raw
		}
		result, err := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation, harness_session)
			 VALUES (?, ?, ?, ?, ?, 'deterministic', ?, ?, ?, ?, ?, ?)`,
			ts, runID, project, role, eventType, emitter, encoded, delivery, pane, incarnation, harness)
		if err != nil {
			return err
		}
		id, err = result.LastInsertId()
		if err != nil {
			return err
		}
		return applyWorkflowStateChangeTx(context.Background(), tx, workflowStateChange{
			EventID: id, EventType: eventType, Project: project, RunID: runID, Payload: payload,
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func testLive(pane, incarnation string) LiveSnapshot {
	value := incarnation
	return LiveSnapshot{
		PaneIDs:      map[string]struct{}{pane: {}},
		Incarnation:  &value,
		PaneCommands: map[string]string{pane: "claude"},
		PaneDead:     map[string]bool{},
	}
}

func TestHubNativeAgyCountSelection(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	pane := strPtr("%3")
	incarnation := strPtr("10:20")
	insertHubEvent(t, h, "app", "turn-started", "agy-userprompt", core.FormatTS(now.Add(-3*time.Minute)), pane, incarnation, &session, map[string]any{})
	insertHubEvent(t, h, "app", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-2*time.Minute)), pane, incarnation, &session, map[string]any{"agent_id": "a1"})

	native := func(project, conversation string, count int) map[string]core.AgyStatusObservation {
		return map[string]core.AgyStatusObservation{core.PaneKey("%3", "10:20"): {
			Project: project, Pane: "%3", TmuxIncarnation: "10:20",
			PID: 100, StartTime: 200, ConversationID: conversation, RunningCount: count, ObservedAt: now,
		}}
	}
	live := testLive("%3", "10:20")
	live.PaneCommands["%3"] = "agy"
	counts := func(live LiveSnapshot) int {
		t.Helper()
		panes, err := GetProjectPanes(testCtx(), h.Reader(), "app", live, now.UnixMilli(), nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(panes) != 1 {
			t.Fatalf("panes = %d", len(panes))
		}
		return panes[0].SubagentCount
	}

	if got := counts(live); got != 1 {
		t.Fatalf("event-derived fallback = %d", got)
	}
	live.AgyStatuses = native("app", session, 2)
	if got := counts(live); got != 2 {
		t.Fatalf("native count = %d", got)
	}
	live.AgyStatuses = native("other", session, 5)
	if got := counts(live); got != 1 {
		t.Fatalf("foreign project count = %d", got)
	}
	live.AgyStatuses = native("", "", 0)
	if got := counts(live); got != 0 {
		t.Fatalf("startup clear = %d", got)
	}
	live.PaneDead = map[string]bool{"%3": true}
	live.AgyStatuses = native("app", session, 2)
	if got := counts(live); got != 1 {
		t.Fatalf("dead pane count = %d", got)
	}
	live.PaneDead = map[string]bool{}
	live.Incarnation = strPtr("11:21")
	if got := counts(live); got != 1 {
		t.Fatalf("stale incarnation count = %d", got)
	}
}

func TestHubMembershipHistoricalCap(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	live := testLive("%1", "10:20")
	insertHubEvent(t, h, "live", "turn-started", "claude-userprompt", core.FormatTS(now), strPtr("%1"), strPtr("10:20"), nil, map[string]any{"message_tail": "x"})
	for i := 0; i < HistoricalCap+3; i++ {
		project := fmt.Sprintf("hist%02d", i)
		insertHubEvent(t, h, project, "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Duration(i)*time.Minute)), nil, nil, nil, map[string]any{"message_tail": "x"})
	}
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !data.HistoricalTruncated {
		t.Fatalf("expected truncation")
	}
	if _, ok := data.ByProject["live"]; !ok {
		t.Fatalf("live project missing")
	}
	if len(data.ByProject) != HistoricalCap+1 {
		t.Fatalf("expected %d projects, got %d", HistoricalCap+1, len(data.ByProject))
	}
}

func TestHubPanesCapsuleQuestionAndTimelineFiltering(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-2*time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{"message_tail": "x"})
	insertHubEvent(t, h, "p1", "turn-stopped", "claude-stop", core.FormatTS(now.Add(-time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified", "message_tail": "secret tail\nwhat now?",
	})
	insertHubEvent(t, h, "p1", "question", "claude-pretool", core.FormatTS(now.Add(-30*time.Second)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{
		"tool_use_id": "tu1", "questions": []any{}, "delivery": "pending",
	})
	data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	project := data.ByProject["p1"]
	if len(project.Panes) != 1 {
		t.Fatalf("expected 1 pane, got %d", len(project.Panes))
	}
	pane := project.Panes[0]
	if pane.Working || pane.Capsule == nil || pane.Capsule.Question == nil || *pane.Capsule.Question != "what now?" {
		t.Fatalf("unexpected pane %+v", pane)
	}
	if pane.PendingQuestion == nil || pane.QuestionAnswerable == nil || !*pane.QuestionAnswerable {
		t.Fatalf("expected answerable question, got %+v", pane)
	}
	for _, event := range project.Timeline {
		if event.Type != "turn-stopped" {
			continue
		}
		if event.Payload == nil {
			continue
		}
		payload := event.Payload.(map[string]any)
		if _, leaked := payload["message_tail"]; leaked {
			t.Fatalf("timeline leaked message_tail")
		}
	}
}

func TestHubDropsOldCardWhenCodexTakesOverPane(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	live := testLive("%1", "10:20")
	live.PaneIDs["%2"] = struct{}{}
	live.PaneCommands["%2"] = "claude"
	for emitter, commands := range map[string][]string{"claude-stop": {"codex", "agy"}, "agy-stop": {"codex", "claude"}} {
		project := emitter
		insertHubEvent(t, h, project, "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Second)), strPtr("%2"), strPtr("10:20"), nil, nil)
		insertHubEvent(t, h, project, "turn-stopped", emitter, core.FormatTS(now), strPtr("%1"), strPtr("10:20"), nil,
			map[string]any{"capsule_status": "needs_input", "capsule_rule": "classified"})
		for _, command := range commands {
			live.PaneCommands["%1"] = command
			panes, err := GetProjectPanes(testCtx(), h.Reader(), project, live, now.UnixMilli(), nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if command != "codex" {
				if len(panes) != 2 || panes[0].Pane != "%1" || !panes[0].Live || panes[0].Capsule != nil {
					t.Errorf("%s followed by %s: expected %%1 without stale attention, got %+v", emitter, command, panes)
				}
				continue
			}
			if len(panes) != 1 || panes[0].Pane != "%2" || !panes[0].Live {
				t.Errorf("%s followed by %s: expected only the live Claude card in %%2, got %+v", emitter, command, panes)
			}
			seats := SessionSeats(panes, []HubCodexSession{{ThreadID: "new-thread", Status: "active", SourceOk: true}})
			if len(seats) != 2 || seats[1].Transport != "codex" {
				t.Errorf("%s followed by Codex: expected a Claude seat in %%2 and a Codex seat, got %+v", emitter, seats)
			}
		}
	}
}

func TestOpenSubagentCountSingleQuery(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	pane := strPtr("%1")
	incarnation := strPtr("10:20")
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-5*time.Minute)), pane, incarnation, nil, map[string]any{"agent_id": "a1"})
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-6*time.Minute)), pane, incarnation, nil, map[string]any{"agent_id": "a2"})
	insertHubEvent(t, h, "p1", "subagent-stopped", "claude-subagentstop", core.FormatTS(now.Add(-4*time.Minute)), pane, incarnation, nil, map[string]any{"agent_id": "a2"})
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-31*time.Minute)), pane, incarnation, nil, map[string]any{"agent_id": "a3"})
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", "2026-12-03T12:15+01:00", pane, incarnation, nil, map[string]any{"agent_id": "a4"})
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-30*time.Minute)), pane, incarnation, nil, map[string]any{"agent_id": "a5"})
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", "not-a-date", pane, incarnation, nil, map[string]any{"agent_id": "a6"})
	var count int
	err = withHubSnapshot(testCtx(), h.Reader(), func(s *hubSnapshot) error {
		projectsJSON, err := hubJSONList([]string{"p1"})
		if err != nil {
			return err
		}
		rows, err := s.loadHubTelemetry(projectsJSON)
		if err != nil {
			return err
		}
		count = computeHubSubagentCounts(rows, now.UnixMilli()).forPane("p1", "%1:10:20", nil)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if count != 3 {
		t.Fatalf("expected a1,a5,a6 (3), got %d", count)
	}
}

func TestHeartbeatSixtyBuckets(t *testing.T) {
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	rows := map[string]int{"2026-12-03T12:00": 2}
	heartbeat := heartbeatFromRows(rows, now.UnixMilli())
	if len(heartbeat) != 60 || heartbeat[59] != 2 || heartbeat[0] != 0 {
		t.Fatalf("unexpected heartbeat %v", heartbeat)
	}
}

func TestLoopSummaryRoundsAndApproved(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	runStub := func(runID, role, kind, phase, branch string, offset time.Duration, extra map[string]any) {
		payload := map[string]any{"kind": kind, "phase": phase, "target": branch, "role": role}
		for key, value := range extra {
			payload[key] = value
		}
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(offset)), nil, nil, nil, mergePayload(payload, runID))
	}
	runStub("111111111111", "builder", "build", "wave2c", "feat/wave2c", -10*time.Minute, nil)
	runStub("222222222222", "reviewer", "diff", "wave2c-diff", "feat/wave2c", -9*time.Minute, map[string]any{"builder_run_id": "111111111111"})
	insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-8*time.Minute)), nil, nil, nil, mergePayload(map[string]any{
		"contract_status": "ok", "verdict": "approve-with-changes", "role": "reviewer",
	}, "222222222222"))
	summary, err := getLoopSummary(testCtx(), h.Reader(), "p1")
	if err != nil {
		t.Fatal(err)
	}
	if summary == nil || summary.BuildCount != 1 || summary.DiffCount != 1 || summary.Rounds != 1 || !summary.Approved {
		t.Fatalf("unexpected summary %+v", summary)
	}
}

func mergePayload(payload map[string]any, runID string) map[string]any {
	payload["run_id"] = runID
	return payload
}

func TestSessionSplitCrossProjectBinding(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	insertHubEvent(t, h, "p2", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-2*time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{})
	insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-time.Minute)), nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "caller_session": session, "role": "builder",
	})
	live := testLive("%1", "10:20")
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	split := data.ByProject["p2"].Split
	if split == nil || len(split.Seats) != 1 {
		t.Fatalf("expected one seat, got %+v", split)
	}
	seat := split.Seats[0]
	if seat.SessionID == nil || *seat.SessionID != session {
		t.Fatalf("unexpected seat %+v", seat)
	}
	found := false
	for _, run := range seat.Activity.ActiveRuns {
		if run.RunID == "aaaaaaaaaaaa" && run.DestinationProject == "p1" {
			found = true
		}
	}
	if !found {
		t.Fatalf("cross-project run missing from seat activity %+v", seat.Activity.ActiveRuns)
	}
	if data.ByProject["p1"].Split != nil {
		t.Fatalf("bound foreign run must not create an unlinked split in the destination")
	}
}

func TestPendingQuestionProjectsLocalOnlyFields(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	insertHubEvent(t, h, "p1", "question", "claude-pretool", core.FormatTS(now), strPtr("%1"), strPtr("10:20"), &session, map[string]any{
		"tool_use_id": "tu-secret",
		"tmux_target": "$1:@1.%1",
		"questions":   []any{map[string]any{"question": "Ship?"}},
		"delivery":    "pending",
	})
	data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	proj := data.ByProject["p1"]
	if proj.PendingQuestion == nil {
		t.Fatalf("expected project-level pendingQuestion")
	}
	if len(proj.Panes) != 1 || proj.Panes[0].PendingQuestion == nil {
		t.Fatalf("expected pane-level pendingQuestion, got %+v", proj.Panes)
	}
	for label, pq := range map[string]*PendingQuestion{
		"project": proj.PendingQuestion,
		"pane":    proj.Panes[0].PendingQuestion,
	} {
		if _, leaked := pq.Payload["tool_use_id"]; leaked {
			t.Fatalf("%s pendingQuestion leaked tool_use_id: %+v", label, pq.Payload)
		}
		if _, leaked := pq.Payload["tmux_target"]; leaked {
			t.Fatalf("%s pendingQuestion leaked tmux_target: %+v", label, pq.Payload)
		}
		if _, ok := pq.Payload["questions"]; !ok {
			t.Fatalf("%s pendingQuestion dropped questions field: %+v", label, pq.Payload)
		}
	}
}

func TestHubDataComputesPaneOwnershipOncePerPass(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	inc := "10:20"
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now), strPtr("%1"), strPtr(inc), nil, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now), strPtr("%2"), strPtr(inc), nil, map[string]any{})
	insertHubEvent(t, h, "p2", "turn-started", "claude-userprompt", core.FormatTS(now), strPtr("%3"), strPtr(inc), nil, map[string]any{})

	live := LiveSnapshot{
		PaneIDs:      map[string]struct{}{"%1": {}, "%2": {}, "%3": {}},
		Incarnation:  &inc,
		PaneCommands: map[string]string{"%1": "claude", "%2": "claude", "%3": "claude"},
		PaneDead:     map[string]bool{},
	}
	var sessionOwnerQueries, eventOwnerQueries int
	h.Reader().onQuery = func(q string) {
		if q == "SELECT project, registered_at FROM workflow_sessions WHERE pane_key = ?" {
			sessionOwnerQueries++
		}
		if strings.HasPrefix(q, "SELECT project, ts FROM workflow_events WHERE pane_key = ?") {
			eventOwnerQueries++
		}
	}
	defer func() { h.Reader().onQuery = nil }()

	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(data.ByProject) != 2 {
		t.Fatalf("expected 2 projects, got %d", len(data.ByProject))
	}
	if sessionOwnerQueries != 0 || eventOwnerQueries != 0 {
		t.Fatalf("expected no per-pane ownership queries, got sessions=%d events=%d", sessionOwnerQueries, eventOwnerQueries)
	}
	for project, want := range map[string][]string{"p1": {"%1", "%2"}, "p2": {"%3"}} {
		panes := data.ByProject[project].Panes
		if len(panes) != len(want) {
			t.Fatalf("%s panes = %+v, want %v", project, panes, want)
		}
		for i, pane := range panes {
			if pane.Pane != want[i] || !pane.Live {
				t.Fatalf("%s pane[%d] = %+v, want live %s", project, i, pane, want[i])
			}
		}
	}
}

func TestCapsuleMergeAskPreservesFractionalFloats(t *testing.T) {
	frac := capsuleFrom("needs_input", map[string]any{
		"merge_ask":    0.05,
		"merge_branch": "feat/x",
		"merge_target": "main",
	}, 10, "2026-12-03T12:00:00.000Z", true)
	rawFrac, err := json.Marshal(frac)
	if err != nil {
		t.Fatal(err)
	}
	var fracJSON map[string]any
	if err := json.Unmarshal(rawFrac, &fracJSON); err != nil {
		t.Fatal(err)
	}
	if fracJSON["mergeAsk"] != 0.05 {
		t.Fatalf("expected mergeAsk=0.05, got %v (%s)", fracJSON["mergeAsk"], string(rawFrac))
	}
	if _, hasBranch := fracJSON["mergeBranch"]; hasBranch {
		t.Fatalf("fractional mergeAsk must not attach mergeBranch: %s", string(rawFrac))
	}
	if _, hasTarget := fracJSON["mergeTarget"]; hasTarget {
		t.Fatalf("fractional mergeAsk must not attach mergeTarget: %s", string(rawFrac))
	}

	full := capsuleFrom("needs_input", map[string]any{
		"merge_ask":    1.0,
		"merge_branch": "feat/x",
		"merge_target": "main",
	}, 11, "2026-12-03T12:00:00.000Z", true)
	rawFull, err := json.Marshal(full)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rawFull), `"mergeAsk":1`) {
		t.Fatalf("expected mergeAsk:1 in JSON, got %s", string(rawFull))
	}
	if full.MergeBranch != "feat/x" || full.MergeTarget != "main" {
		t.Fatalf("expected mergeBranch/mergeTarget when merge_ask=1, got %+v", full)
	}
}

func TestWithQueryObserverIsolatesReader(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertHubEvent(t, h, "app", "turn-started", "claude-userprompt", core.FormatTS(now), strPtr("%1"), strPtr("10:20"), nil, map[string]any{})
	live := LiveSnapshot{
		PaneIDs: map[string]struct{}{}, PaneCommands: map[string]string{}, PaneDead: map[string]bool{},
		CodexTerminals: []core.CodexTerminalObservation{},
	}
	run := func(reader *DbReader) error {
		_, err := GetHubData(testCtx(), reader, live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		return err
	}
	const wantQueries = 17

	var sharedCalls int
	h.Reader().onQuery = func(string) { sharedCalls++ }
	var observedCalls int
	observed := h.Reader().WithQueryObserver(func() { observedCalls++ })
	if observed == h.Reader() {
		t.Fatal("WithQueryObserver returned the shared reader")
	}
	if err := run(observed); err != nil {
		t.Fatal(err)
	}
	if observedCalls != wantQueries {
		t.Fatalf("observed queries = %d, want %d", observedCalls, wantQueries)
	}
	if sharedCalls != wantQueries {
		t.Fatalf("existing hook was not chained: %d calls, want %d", sharedCalls, wantQueries)
	}

	observedCalls, sharedCalls = 0, 0
	if err := run(h.Reader()); err != nil {
		t.Fatal(err)
	}
	if sharedCalls != wantQueries || observedCalls != 0 {
		t.Fatalf("shared reader work: shared=%d observed=%d, want %d/0", sharedCalls, observedCalls, wantQueries)
	}

	h.Reader().onQuery = nil
	observedCalls = 0
	observed = h.Reader().WithQueryObserver(func() { observedCalls++ })
	start := make(chan struct{})
	errs := make(chan error, 2)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		<-start
		errs <- run(observed)
	}()
	go func() {
		defer wg.Done()
		<-start
		errs <- run(h.Reader())
	}()
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	if observedCalls != wantQueries {
		t.Fatalf("observed queries with simultaneous shared work = %d, want %d", observedCalls, wantQueries)
	}
}

func TestHubQuestionOwnershipUsesNewestEventSession(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "session-old"
	pane := strPtr("%1")
	incarnation := strPtr("10:20")
	insertHubEvent(t, h, "p1", "question", "claude-pretool", core.FormatTS(now.Add(-2*time.Minute)), pane, incarnation, &session, map[string]any{
		"tool_use_id": "tu1", "questions": []any{}, "delivery": "pending",
	})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Minute)), pane, incarnation, nil, map[string]any{})
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", testLive("%1", "10:20"), now.UnixMilli(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 {
		t.Fatalf("expected 1 pane, got %d", len(panes))
	}
	paneView := panes[0]
	if paneView.HarnessSession == nil || *paneView.HarnessSession != session {
		t.Fatalf("expected last populated session %q, got %+v", session, paneView.HarnessSession)
	}
	if paneView.PendingQuestion == nil || paneView.QuestionAnswerable == nil || *paneView.QuestionAnswerable {
		t.Fatalf("expected unanswerable question after sessionless event, got %+v", paneView)
	}
	if paneView.QuestionSession == nil || *paneView.QuestionSession != session {
		t.Fatalf("expected question session %q, got %+v", session, paneView.QuestionSession)
	}
}

func TestHubRegistrationTieWinsForCurrentProject(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	pane := strPtr("%1")
	incarnation := strPtr("10:20")
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now), pane, incarnation, nil, map[string]any{})
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: "p2", Session: "sess", Pane: "%1", Role: "lead", TmuxIncarnation: "10:20",
	}, now); err != nil {
		t.Fatal(err)
	}
	live := testLive("%1", "10:20")
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	p2Panes := data.ByProject["p2"].Panes
	if len(p2Panes) != 1 || !p2Panes[0].Live || p2Panes[0].Session == nil || *p2Panes[0].Session != "sess" {
		t.Fatalf("expected live registration pane in p2, got %+v", p2Panes)
	}
	p1Panes := data.ByProject["p1"].Panes
	if len(p1Panes) != 1 || p1Panes[0].Live {
		t.Fatalf("expected non-live historical pane in p1, got %+v", p1Panes)
	}
}

func TestHubPaneDisplayUsesMaxTimestampAndOrdering(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertHubEvent(t, h, "p1", "turn-started", "agy-userprompt", core.FormatTS(now), strPtr("%1"), strPtr("10:20"), nil, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-10*time.Minute)), strPtr("%1"), strPtr("10:20"), nil, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-20*time.Minute)), strPtr("%2"), strPtr("10:20"), nil, map[string]any{})
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", LiveSnapshot{}, now.UnixMilli(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 2 || panes[0].Pane != "%1" || panes[1].Pane != "%2" {
		t.Fatalf("unexpected pane order %+v", panes)
	}
	if panes[0].LastEventTs != core.FormatTS(now) || panes[0].Runtime != "agy" {
		t.Fatalf("expected max-ts event display, got %+v", panes[0])
	}
	if panes[1].Runtime != "claude" {
		t.Fatalf("unexpected second pane %+v", panes[1])
	}
}

func TestHubIncludesTelemetryOnlyPane(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "sess-telemetry"
	insertHubEvent(t, h, "p1", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{"agent_id": "a1"})
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", LiveSnapshot{}, now.UnixMilli(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 {
		t.Fatalf("expected 1 telemetry-only pane, got %+v", panes)
	}
	pane := panes[0]
	if pane.Pane != "%1" || pane.Runtime != "claude" || pane.SubagentCount != 1 {
		t.Fatalf("unexpected telemetry-only pane %+v", pane)
	}
	if pane.HarnessSession == nil || *pane.HarnessSession != session {
		t.Fatalf("expected telemetry session %q, got %+v", session, pane.HarnessSession)
	}
	if pane.LastEventTs != core.FormatTS(now.Add(-time.Minute)) {
		t.Fatalf("unexpected last event ts %q", pane.LastEventTs)
	}
}

func TestHubLaterPromptSuppressesCapsule(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	oldSession, newSession := "old-session", "new-session"
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-3*time.Minute)), strPtr("%1"), strPtr("10:20"), &oldSession, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-stopped", "claude-stop", core.FormatTS(now.Add(-2*time.Minute)), strPtr("%1"), strPtr("10:20"), &oldSession, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified",
	})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Minute)), strPtr("%1"), strPtr("10:20"), &newSession, map[string]any{})
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", LiveSnapshot{}, now.UnixMilli(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 || panes[0].Capsule != nil {
		t.Fatalf("expected later prompt to suppress capsule, got %+v", panes)
	}
	if panes[0].HarnessSession == nil || *panes[0].HarnessSession != newSession {
		t.Fatalf("expected new session %q, got %+v", newSession, panes[0].HarnessSession)
	}
}

func TestHubAnswerFollowedByAnotherQuestion(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "sess"
	pane := strPtr("%1")
	incarnation := strPtr("10:20")
	stopID := insertHubEvent(t, h, "p1", "turn-stopped", "claude-stop", core.FormatTS(now.Add(-3*time.Minute)), pane, incarnation, &session, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified",
	})
	insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, nil, map[string]any{
		"question_event_id": stopID, "ok": true,
	})
	questionID := insertHubEvent(t, h, "p1", "question", "claude-pretool", core.FormatTS(now.Add(-time.Minute)), pane, incarnation, &session, map[string]any{
		"tool_use_id": "tu1", "questions": []any{}, "delivery": "pending",
	})
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", testLive("%1", "10:20"), now.UnixMilli(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 {
		t.Fatalf("expected 1 pane, got %d", len(panes))
	}
	if panes[0].Capsule != nil {
		t.Fatalf("answered stop must not show a capsule: %+v", panes[0].Capsule)
	}
	if panes[0].PendingQuestion == nil || panes[0].PendingQuestion.EventID != questionID {
		t.Fatalf("expected newer pending question %d, got %+v", questionID, panes[0].PendingQuestion)
	}
	if panes[0].QuestionAnswerable == nil || !*panes[0].QuestionAnswerable {
		t.Fatalf("expected answerable newer question, got %+v", panes[0])
	}
}

func TestHubCapsuleAnsweredWhenAnswerSourceIsNewerQuestion(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "sess"
	pane := strPtr("%1")
	incarnation := strPtr("10:20")
	stopID := insertHubEvent(t, h, "p1", "turn-stopped", "claude-stop", core.FormatTS(now.Add(-3*time.Minute)), pane, incarnation, &session, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified",
	})
	questionID := insertHubEvent(t, h, "p1", "question", "claude-pretool", core.FormatTS(now.Add(-2*time.Minute)), pane, incarnation, &session, map[string]any{
		"tool_use_id": "tu1", "questions": []any{}, "delivery": "pending",
	})
	insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-time.Minute)), nil, nil, nil, map[string]any{
		"question_event_id": stopID, "ok": true,
	})
	var sourceID sql.NullInt64
	var successID sql.NullInt64
	err = h.Writer().probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(),
			"SELECT answer_source_id, successful_answer_event_id FROM workflow_session_state WHERE transport = 'pane' AND project = 'p1' AND session_key = '%1:10:20'").
			Scan(&sourceID, &successID)
	})
	if err != nil {
		t.Fatal(err)
	}
	if !sourceID.Valid || sourceID.Int64 != questionID || successID.Valid {
		t.Fatalf("fixture must move answer source to newer question %d: source=%+v success=%+v", questionID, sourceID, successID)
	}
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", testLive("%1", "10:20"), now.UnixMilli(), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 || panes[0].Capsule != nil {
		t.Fatalf("expected answered stop to clear capsule, got %+v", panes)
	}
	if panes[0].PendingQuestion == nil || panes[0].PendingQuestion.EventID != questionID {
		t.Fatalf("expected pending newer question %d, got %+v", questionID, panes[0].PendingQuestion)
	}
}

func TestHubCapsuleWaitingAndWatcherGating(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "sess"
	pane := strPtr("%1")
	incarnation := strPtr("10:20")
	insertHubEvent(t, h, "p1", "turn-stopped", "claude-stop", core.FormatTS(now.Add(-3*time.Minute)), pane, incarnation, &session, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified",
	})
	live := testLive("%1", "10:20")
	panes, err := GetProjectPanes(testCtx(), h.Reader(), "p1", live, now.UnixMilli(), func(string, int64) bool { return false }, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 || panes[0].Capsule == nil || panes[0].Capsule.Answerable {
		t.Fatalf("expected watcher-gated unanswerable capsule, got %+v", panes)
	}
	panes, err = GetProjectPanes(testCtx(), h.Reader(), "p1", live, now.UnixMilli(), func(string, int64) bool { return true }, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 || panes[0].Capsule == nil || !panes[0].Capsule.Answerable {
		t.Fatalf("expected watcher-answerable capsule, got %+v", panes)
	}
	runTS := core.FormatTS(now.Add(-2 * time.Minute))
	insertHubEvent(t, h, "p1", "run-started", "wrapper", runTS, nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude",
	})
	panes, err = GetProjectPanes(testCtx(), h.Reader(), "p1", live, now.UnixMilli(), func(string, int64) bool { return true }, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 || panes[0].Capsule == nil || panes[0].Capsule.Status != "waiting" || panes[0].Capsule.DeclaredAt != runTS {
		t.Fatalf("expected waiting capsule for open run, got %+v", panes)
	}
	insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success",
	})
	panes, err = GetProjectPanes(testCtx(), h.Reader(), "p1", live, now.UnixMilli(), func(string, int64) bool { return true }, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(panes) != 1 || panes[0].Capsule != nil {
		t.Fatalf("expected finished run to clear waiting capsule, got %+v", panes)
	}
}
