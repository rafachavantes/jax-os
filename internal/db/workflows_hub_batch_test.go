package db

import (
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func codexThreadIDs(sessions []HubCodexSession) []string {
	out := make([]string, 0, len(sessions))
	for _, session := range sessions {
		out = append(out, session.ThreadID)
	}
	return out
}

func TestHubCodexSessionTieOrder(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	tie := core.FormatTS(now.Add(-5 * time.Minute))
	for _, thread := range []string{"s-b", "s-a", "s-d", "s-c"} {
		insertHubEvent(t, h, "app", "turn-started", "codex-userprompt", tie, nil, nil, strPtr(thread), map[string]any{})
	}
	insertHubEvent(t, h, "app", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-time.Minute)), nil, nil, strPtr("s-z"), map[string]any{})
	want := "s-z,s-d,s-c,s-b,s-a"
	standalone, err := GetCodexSessions(testCtx(), h.Reader(), "app", &core.CodexSnapshot{Ok: true}, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(codexThreadIDs(standalone.Sessions), ","); got != want {
		t.Fatalf("standalone codex order = %s, want %s", got, want)
	}
	live := LiveSnapshot{PaneIDs: map[string]struct{}{}, PaneCommands: map[string]string{}, PaneDead: map[string]bool{}}
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(codexThreadIDs(data.ByProject["app"].CodexSessions), ","); got != want {
		t.Fatalf("hub codex order = %s, want %s", got, want)
	}
}

func TestHubTelemetryLoadAndActivity(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	toolTS := core.FormatTS(now.Add(-2 * time.Minute))
	toolID := insertHubEvent(t, h, "app", "tool-used", "claude-tool", toolTS, nil, nil, nil, map[string]any{"tool": "Bash"})
	insertHubEvent(t, h, "app", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-3*time.Minute)), strPtr("%2"), strPtr("10:20"), strPtr("sess-1"), map[string]any{"agent_id": "a1"})
	emptyID := insertHubEvent(t, h, "app", "subagent-started", "claude-subagentstart", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, strPtr(""), map[string]any{"agent_id": "a-empty"})
	var loaded []hubTelemetryRow
	err := withHubSnapshot(testCtx(), h.Reader(), func(s *hubSnapshot) error {
		projectsJSON, err := hubJSONList([]string{"app"})
		if err != nil {
			return err
		}
		loaded, err = s.loadHubTelemetry(projectsJSON)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	seen := make(map[int64]hubTelemetryRow, len(loaded))
	for _, row := range loaded {
		seen[row.ID] = row
	}
	if _, ok := seen[toolID]; ok {
		t.Fatalf("tool event with no pane key must be skipped: %+v", loaded)
	}
	emptyRow, ok := seen[emptyID]
	if !ok || !emptyRow.Harness.Valid || emptyRow.Harness.String != "" {
		t.Fatalf("empty-string session key must remain distinct from NULL: %+v", emptyRow)
	}
	live := LiveSnapshot{PaneIDs: map[string]struct{}{}, PaneCommands: map[string]string{}, PaneDead: map[string]bool{}}
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	project := data.ByProject["app"]
	if project.LastAction == nil || project.LastAction.Tool != "Bash" || project.LastAction.Ts != toolTS {
		t.Fatalf("project activity lost tool event: %+v", project.LastAction)
	}
	if project.NewestEventTs == nil || *project.NewestEventTs != toolTS {
		t.Fatalf("project newest = %+v, want %s", project.NewestEventTs, toolTS)
	}
	total := 0
	for _, count := range project.Heartbeat {
		total += count
	}
	if total != 3 {
		t.Fatalf("project heartbeat total = %d, want 3", total)
	}
	if len(project.Panes) != 1 || project.Panes[0].Pane != "%2" || project.Panes[0].SubagentCount != 1 ||
		project.Panes[0].HarnessSession == nil || *project.Panes[0].HarnessSession != "sess-1" {
		t.Fatalf("retained telemetry-only pane = %+v", project.Panes)
	}
}

func TestProjectPanesQueryCountIndependentOfSessions(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	live := testLive("%1", "10:20")
	measure := func(n int) int {
		t.Helper()
		calls := 0
		r := h.Reader().WithQueryObserver(func() { calls++ })
		panes, err := GetProjectPanes(testCtx(), r, "app", live, now.UnixMilli(), nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(panes) != n {
			t.Fatalf("panes = %d, want %d", len(panes), n)
		}
		if calls == 0 {
			t.Fatal("no queries counted")
		}
		return calls
	}
	var one int
	for i := 1; i <= 9; i++ {
		pane := fmt.Sprintf("%%%d", i)
		session := fmt.Sprintf("agent-%d", i)
		live.PaneIDs[pane] = struct{}{}
		live.PaneCommands[pane] = "claude"
		insertHubEvent(t, h, "app", "turn-started", "claude-userprompt", core.FormatTS(now), &pane, live.Incarnation, &session, nil)
		if i == 1 {
			one = measure(1)
		}
	}
	if many := measure(9); many != one {
		t.Fatalf("one seat %d queries, nine seats %d", one, many)
	}
}

func seedForeignSeat(t *testing.T, h *DbHandle, session string, now time.Time) {
	t.Helper()
	insertHubEvent(t, h, "p2", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-5*time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{})
}

func TestHubRunOwnershipSharedAcrossViews(t *testing.T) {
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	t.Run("completed foreign run then newer open retry", func(t *testing.T) {
		h := openTestHandle(t)
		seedForeignSeat(t, h, session, now)
		live := testLive("%1", "10:20")
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "target": "feat/x", "role": "builder",
		})
		insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
		})
		queries := make([]string, 0)
		h.Reader().onQuery = func(q string) { queries = append(queries, q) }
		defer func() { h.Reader().onQuery = nil }()
		data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		seenRunState := false
		for _, q := range queries {
			if strings.Contains(q, "workflow_run_state") {
				seenRunState = true
				break
			}
		}
		if !seenRunState {
			t.Fatalf("expected queries over workflow_run_state, got %v", queries)
		}
		split := data.ByProject["p2"].Split
		if split == nil || len(split.Seats) != 1 || split.Seats[0].Activity.LastRun == nil {
			t.Fatalf("expected completed foreign run at owner, got %+v", split)
		}
		last := split.Seats[0].Activity.LastRun
		if last.RunID != "aaaaaaaaaaaa" || last.DestinationProject != "p1" || last.Outcome == nil || *last.Outcome != "success" {
			t.Fatalf("unexpected owner lastRun %+v", last)
		}
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "bbbbbbbbbbbb", "kind": "build", "caller": "claude", "target": "feat/y", "role": "builder",
		})
		data, err = GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		split = data.ByProject["p2"].Split
		if split == nil || len(split.Seats) != 1 {
			t.Fatalf("expected owner split, got %+v", split)
		}
		activity := split.Seats[0].Activity
		if activity.LastRun != nil {
			t.Fatalf("newer open retry must remove old result, got %+v", activity.LastRun)
		}
		if activity.ActiveRun == nil || activity.ActiveRun.RunID != "bbbbbbbbbbbb" ||
			activity.ActiveRun.DestinationProject != "p1" || activity.ActiveRun.Count != 1 {
			t.Fatalf("unexpected active headline %+v", activity.ActiveRun)
		}
		if len(activity.ActiveRuns) != 1 || activity.ActiveRuns[0].RunID != "bbbbbbbbbbbb" ||
			activity.ActiveRuns[0].DestinationProject != "p1" {
			t.Fatalf("unexpected active list %+v", activity.ActiveRuns)
		}
	})

	t.Run("missing raw harness ignores caller_session fallback", func(t *testing.T) {
		h := openTestHandle(t)
		seedForeignSeat(t, h, session, now)
		live := testLive("%1", "10:20")
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, nil, map[string]any{
			"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "caller_session": session, "role": "builder",
		})
		insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, nil, map[string]any{
			"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
		})
		data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if split := data.ByProject["p2"].Split; split != nil {
			for _, seat := range split.Seats {
				if seat.Activity.LastRun != nil {
					t.Fatalf("fallback caller_session must not bind a foreign run: %+v", seat.Activity.LastRun)
				}
			}
		}
		last := data.ByProject["p1"].LastRun
		if last == nil || last.RunID != "aaaaaaaaaaaa" {
			t.Fatalf("expected destination project lastRun, got %+v", last)
		}
	})

	t.Run("failed tmux source marks ownership unknown", func(t *testing.T) {
		h := openTestHandle(t)
		seedForeignSeat(t, h, session, now)
		live := testLive("%1", "10:20")
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
		})
		insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
		})
		data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), false, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		last := data.ByProject["p1"].LastRun
		if last == nil || !last.OwnershipUnknown {
			t.Fatalf("expected unknown ownership with failed tmux source, got %+v", last)
		}
		if split := data.ByProject["p2"].Split; split != nil && len(split.Seats) > 0 && split.Seats[0].Activity.LastRun != nil {
			t.Fatalf("failed source must not bind foreign run: %+v", split.Seats[0].Activity.LastRun)
		}
	})

	t.Run("truncated codex source marks ownership unknown", func(t *testing.T) {
		h := openTestHandle(t)
		thread := "11111111-2222-3333-4444-555555555555"
		insertHubEvent(t, h, "p2", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-5*time.Minute)), nil, nil, &thread, map[string]any{})
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &thread, map[string]any{
			"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "codex", "role": "builder",
		})
		insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, &thread, map[string]any{
			"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
		})
		snapshot := &core.CodexSnapshot{Ok: true, Truncated: true, Threads: []core.CodexThread{{ThreadID: thread, Status: "active"}}}
		data, err := GetHubData(testCtx(), h.Reader(), LiveSnapshot{}, nil, snapshot, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		last := data.ByProject["p1"].LastRun
		if last == nil || !last.OwnershipUnknown {
			t.Fatalf("expected unknown ownership for truncated codex source, got %+v", last)
		}
	})

	t.Run("duplicate local seat identities across projects", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-5*time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{})
		insertHubEvent(t, h, "p2", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-5*time.Minute)), strPtr("%2"), strPtr("10:20"), &session, map[string]any{})
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
		})
		insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, &session, map[string]any{
			"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
		})
		live := LiveSnapshot{
			PaneIDs: map[string]struct{}{"%1": {}, "%2": {}}, Incarnation: strPtr("10:20"),
			PaneCommands: map[string]string{"%1": "claude", "%2": "claude"}, PaneDead: map[string]bool{},
		}
		data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		p1Split := data.ByProject["p1"].Split
		if p1Split == nil || len(p1Split.Seats) != 1 || p1Split.Seats[0].Activity.LastRun == nil {
			t.Fatalf("expected local seat to keep local run, got %+v", p1Split)
		}
		p2Split := data.ByProject["p2"].Split
		if p2Split != nil && len(p2Split.Seats) > 0 && p2Split.Seats[0].Activity.LastRun != nil {
			t.Fatalf("duplicate local seat identity must not bind remote run: %+v", p2Split.Seats[0].Activity.LastRun)
		}
	})

	t.Run("terminal-only finish creates no owner", func(t *testing.T) {
		h := openTestHandle(t)
		seedForeignSeat(t, h, session, now)
		live := testLive("%1", "10:20")
		insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, nil, map[string]any{
			"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
		})
		data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if split := data.ByProject["p2"].Split; split != nil && len(split.Seats) > 0 && split.Seats[0].Activity.LastRun != nil {
			t.Fatalf("terminal-only finish must create no owner: %+v", split.Seats[0].Activity.LastRun)
		}
		last := data.ByProject["p1"].LastRun
		if last == nil || last.RunID != "aaaaaaaaaaaa" || last.Kind != nil || last.Outcome == nil || *last.Outcome != "success" {
			t.Fatalf("unexpected terminal-only project lastRun %+v", last)
		}
	})
}

func TestHubLocalFinishExcludesDuplicateStart(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
	})
	insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
	})
	insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
	})
	data, err := GetHubData(testCtx(), h.Reader(), LiveSnapshot{}, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	project := data.ByProject["p1"]
	if project.ActiveRun != nil || len(project.ActiveRuns) != 0 || project.LastRun != nil {
		t.Fatalf("matching finish must exclude duplicate start: active=%+v runs=%+v last=%+v", project.ActiveRun, project.ActiveRuns, project.LastRun)
	}
}

func TestHubQueryCountIndependentOfSessions(t *testing.T) {
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	t.Run("panes", func(t *testing.T) {
		h := openTestHandle(t)
		live := testLive("%1", "10:20")
		measure := func(n int) int {
			t.Helper()
			calls := 0
			r := h.Reader().WithQueryObserver(func() { calls++ })
			data, err := GetHubData(testCtx(), r, live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			split := data.ByProject["app"].Split
			if split == nil || len(split.Seats) != n || calls == 0 {
				t.Fatalf("seats %d, calls %d, split %+v", n, calls, split)
			}
			return calls
		}
		var one int
		for i := 1; i <= 9; i++ {
			pane, session := fmt.Sprintf("%%%d", i), fmt.Sprintf("agent-%d", i)
			live.PaneIDs[pane] = struct{}{}
			live.PaneCommands[pane] = "claude"
			insertHubEvent(t, h, "app", "turn-started", "claude-userprompt", core.FormatTS(now), &pane, live.Incarnation, &session, nil)
			if i == 1 {
				one = measure(1)
			}
		}
		if many := measure(9); many != one {
			t.Fatalf("one seat %d queries, nine seats %d", one, many)
		}
	})

	t.Run("codex threads", func(t *testing.T) {
		h := openTestHandle(t)
		live := LiveSnapshot{
			PaneIDs: map[string]struct{}{}, Incarnation: nil,
			PaneCommands: map[string]string{}, PaneDead: map[string]bool{},
		}
		measure := func(n int) int {
			t.Helper()
			threads := make([]core.CodexThread, 0, n)
			for i := 1; i <= n; i++ {
				threads = append(threads, core.CodexThread{ThreadID: fmt.Sprintf("thread-%d", i), Status: "active"})
			}
			snapshot := &core.CodexSnapshot{Ok: true, Threads: threads}
			calls := 0
			r := h.Reader().WithQueryObserver(func() { calls++ })
			data, err := GetHubData(testCtx(), r, live, nil, snapshot, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			split := data.ByProject["app"].Split
			if split == nil || len(split.Seats) != n || calls == 0 {
				t.Fatalf("seats %d, calls %d, split %+v", n, calls, split)
			}
			return calls
		}
		var one int
		for i := 1; i <= 9; i++ {
			thread := fmt.Sprintf("thread-%d", i)
			insertHubEvent(t, h, "app", "turn-started", "codex-userprompt", core.FormatTS(now), nil, nil, &thread, map[string]any{})
			if i == 1 {
				one = measure(1)
			}
		}
		if many := measure(9); many != one {
			t.Fatalf("one thread %d queries, nine threads %d", one, many)
		}
	})
}

func TestHubQuietSeatKeepsOwnTimeline(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	quietSession, busySession := "quiet-session", "busy-session"
	quietID := insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-3*time.Hour)), strPtr("%1"), strPtr("10:20"), &quietSession, map[string]any{})
	for i := 0; i < 21; i++ {
		insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Duration(21-i)*time.Minute)), strPtr("%2"), strPtr("10:20"), &busySession, map[string]any{})
	}
	live := LiveSnapshot{
		PaneIDs: map[string]struct{}{"%1": {}, "%2": {}}, Incarnation: strPtr("10:20"),
		PaneCommands: map[string]string{"%1": "claude", "%2": "claude"}, PaneDead: map[string]bool{},
	}
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	project := data.ByProject["p1"]
	if project.Split == nil || len(project.Split.Seats) != 2 {
		t.Fatalf("expected two seats, got %+v", project.Split)
	}
	for _, seat := range project.Split.Seats {
		if seat.SessionID == nil {
			t.Fatalf("unexpected unnamed seat %+v", seat)
		}
		switch *seat.SessionID {
		case quietSession:
			if len(seat.Activity.Timeline) != 1 || seat.Activity.Timeline[0].ID != quietID {
				t.Fatalf("quiet seat lost its timeline: %+v", seat.Activity.Timeline)
			}
		case busySession:
			if len(seat.Activity.Timeline) != timelineLimit {
				t.Fatalf("busy seat timeline = %d, want %d", len(seat.Activity.Timeline), timelineLimit)
			}
		}
	}
	if len(project.Timeline) != timelineLimit {
		t.Fatalf("project timeline = %d, want %d", len(project.Timeline), timelineLimit)
	}
	for _, event := range project.Timeline {
		if event.ID == quietID {
			t.Fatalf("project timeline unexpectedly retained the quiet event")
		}
	}
}

func TestHubSyntheticEventsStayScoped(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	sessionA, sessionB := "session-a", "session-b"
	eventA := insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-3*time.Minute)), strPtr("%1"), strPtr("10:20"), &sessionA, map[string]any{})
	eventB := insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-2*time.Minute)), strPtr("%2"), strPtr("10:20"), &sessionB, map[string]any{})
	questionSyn := insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-90*time.Second)), nil, nil, nil, map[string]any{
		"question_event_id": eventA, "ok": true,
	})
	referenceSyn := insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-time.Minute)), nil, nil, nil, map[string]any{
		"reference_event_id": eventB, "ok": true,
	})
	foreignSyn := insertHubEvent(t, h, "p2", "question-answered", "jaxos", core.FormatTS(now.Add(-30*time.Second)), nil, nil, nil, map[string]any{
		"reference_event_id": eventA, "ok": true,
	})
	live := LiveSnapshot{
		PaneIDs: map[string]struct{}{"%1": {}, "%2": {}}, Incarnation: strPtr("10:20"),
		PaneCommands: map[string]string{"%1": "claude", "%2": "claude"}, PaneDead: map[string]bool{},
	}
	data, err := GetHubData(testCtx(), h.Reader(), live, nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	split := data.ByProject["p1"].Split
	if split == nil || len(split.Seats) != 2 {
		t.Fatalf("expected two seats, got %+v", split)
	}
	contains := func(events []HubTimelineEvent, id int64) bool {
		for _, event := range events {
			if event.ID == id {
				return true
			}
		}
		return false
	}
	for _, seat := range split.Seats {
		if seat.SessionID == nil {
			t.Fatalf("unexpected unnamed seat")
		}
		switch *seat.SessionID {
		case sessionA:
			if !contains(seat.Activity.Timeline, eventA) || !contains(seat.Activity.Timeline, questionSyn) {
				t.Fatalf("session A timeline missing own events: %+v", seat.Activity.Timeline)
			}
			if contains(seat.Activity.Timeline, referenceSyn) || contains(seat.Activity.Timeline, foreignSyn) || contains(seat.Activity.Timeline, eventB) {
				t.Fatalf("session A timeline leaked foreign events: %+v", seat.Activity.Timeline)
			}
		case sessionB:
			if !contains(seat.Activity.Timeline, eventB) || !contains(seat.Activity.Timeline, referenceSyn) {
				t.Fatalf("session B timeline missing own events: %+v", seat.Activity.Timeline)
			}
			if contains(seat.Activity.Timeline, questionSyn) || contains(seat.Activity.Timeline, foreignSyn) || contains(seat.Activity.Timeline, eventA) {
				t.Fatalf("session B timeline leaked foreign events: %+v", seat.Activity.Timeline)
			}
		}
	}
}

func timelineCount(events []HubTimelineEvent, id int64) int {
	count := 0
	for _, event := range events {
		if event.ID == id {
			count++
		}
	}
	return count
}

func seatActivity(t *testing.T, split *HubSessionSplit, session string) HubScopedActivity {
	t.Helper()
	if split == nil {
		t.Fatalf("missing split for seat %s", session)
	}
	for _, seat := range split.Seats {
		if seat.SessionID != nil && *seat.SessionID == session {
			return seat.Activity
		}
	}
	t.Fatalf("missing seat %s in %+v", session, split)
	return HubScopedActivity{}
}

func TestHubScopedActivityReferences(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "session-a"
	pane, incarnation := strPtr("%1"), strPtr("10:20")
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-2*time.Hour)), pane, incarnation, &session, map[string]any{})
	oldQuestion := insertHubEvent(t, h, "p1", "question", "claude-pretool", core.FormatTS(now.Add(-90*time.Minute)), pane, incarnation, &session, map[string]any{
		"tool_use_id": "tu-old", "questions": []any{}, "delivery": "pending",
	})
	for i := 0; i < 25; i++ {
		insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Duration(80-i)*time.Minute)), nil, nil, &session, map[string]any{})
	}
	repeated := insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, nil, map[string]any{
		"question_event_id": oldQuestion, "reference_event_id": oldQuestion, "ok": true,
	})
	second := insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, nil, map[string]any{
		"reference_event_id": oldQuestion, "ok": true,
	})
	foreign := insertHubEvent(t, h, "p2", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &session, map[string]any{})
	wrongProject := insertHubEvent(t, h, "p1", "question-answered", "jaxos", core.FormatTS(now.Add(-time.Minute)), nil, nil, nil, map[string]any{
		"reference_event_id": foreign, "ok": true,
	})
	data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	activity := seatActivity(t, data.ByProject["p1"].Split, session)
	if timelineCount(activity.Timeline, repeated) != 1 {
		t.Fatalf("repeated reference must appear once: %+v", activity.Timeline)
	}
	if timelineCount(activity.Timeline, second) != 1 {
		t.Fatalf("second reference must appear once: %+v", activity.Timeline)
	}
	if timelineCount(activity.Timeline, oldQuestion) != 0 {
		t.Fatalf("older referenced question must stay below the cutoff: %+v", activity.Timeline)
	}
	if timelineCount(activity.Timeline, wrongProject) != 0 {
		t.Fatalf("cross-project reference must not match the seat: %+v", activity.Timeline)
	}
}

func TestHubUnlinkedActivityTracksLatestStart(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	pane, incarnation := strPtr("%1"), strPtr("10:20")
	sessionA, sessionB := "session-a", "session-b"
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-10*time.Minute)), pane, incarnation, &sessionA, map[string]any{})
	olderStart := insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-8*time.Minute)), nil, nil, &sessionA, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
	})
	finish := insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-7*time.Minute)), nil, nil, &sessionA, map[string]any{
		"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
	})
	read := func() HubEnvelopeData {
		t.Helper()
		data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	data := read()
	if activity := seatActivity(t, data.ByProject["p1"].Split, sessionA); timelineCount(activity.Timeline, olderStart) != 1 || timelineCount(activity.Timeline, finish) != 1 {
		t.Fatalf("open seat must own its run events: %+v", activity.Timeline)
	}
	if timelineCount(data.ByProject["p1"].Split.Unlinked.Timeline, olderStart) != 0 || timelineCount(data.ByProject["p1"].Split.Unlinked.Timeline, finish) != 0 {
		t.Fatalf("unlinked scope must exclude open-seat runs: %+v", data.ByProject["p1"].Split.Unlinked.Timeline)
	}
	newerStart := insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-6*time.Minute)), nil, nil, &sessionB, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
	})
	data = read()
	unlinked := data.ByProject["p1"].Split.Unlinked
	for _, id := range []int64{olderStart, finish, newerStart} {
		if timelineCount(unlinked.Timeline, id) != 1 {
			t.Fatalf("unlinked timeline missing %d: %+v", id, unlinked.Timeline)
		}
	}
	if unlinked.NewestEventTs == nil || *unlinked.NewestEventTs != core.FormatTS(now.Add(-6*time.Minute)) {
		t.Fatalf("unlinked newest = %+v", unlinked.NewestEventTs)
	}
	total := 0
	for _, count := range unlinked.Heartbeat {
		total += count
	}
	if total != 3 {
		t.Fatalf("unlinked heartbeat total = %d, want 3", total)
	}
	seat := seatActivity(t, data.ByProject["p1"].Split, sessionA)
	for _, id := range []int64{olderStart, finish, newerStart} {
		if timelineCount(seat.Timeline, id) != 0 {
			t.Fatalf("newer start with another session must release seat run event %d: %+v", id, seat.Timeline)
		}
	}
}

func TestHubRecentToolAndHeartbeatBoundary(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 30, 500_000_000, time.UTC)
	pane, incarnation := strPtr("%1"), strPtr("10:20")
	session, other := "session-a", "other-session"
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-2*time.Hour)), pane, incarnation, &session, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", "2026-12-03T11:00:59.999Z", nil, nil, &other, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", "2026-12-03T11:01:00.000Z", nil, nil, &other, map[string]any{})
	insertHubEvent(t, h, "p1", "turn-started", "claude-userprompt", "2026-12-03T11:59:59.999Z", nil, nil, &other, map[string]any{})
	toolTS := "2026-12-03T12:00:00.000Z"
	toolID := insertHubEvent(t, h, "p1", "tool-used", "claude-tool", toolTS, pane, incarnation, &session, map[string]any{"tool": "Bash"})
	data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	project := data.ByProject["p1"]
	if timelineCount(project.Timeline, toolID) != 0 {
		t.Fatalf("tool event must not appear in the timeline: %+v", project.Timeline)
	}
	if project.LastAction == nil || project.LastAction.Tool != "Bash" || project.LastAction.Ts != toolTS {
		t.Fatalf("project last action = %+v", project.LastAction)
	}
	for index, want := range map[int]int{0: 1, 58: 1, 59: 1} {
		if project.Heartbeat[index] != want {
			t.Fatalf("project heartbeat[%d] = %d, want %d: %v", index, project.Heartbeat[index], want, project.Heartbeat)
		}
	}
	total := 0
	for _, count := range project.Heartbeat {
		total += count
	}
	if total != 3 {
		t.Fatalf("project heartbeat total = %d, want 3", total)
	}
	seat := seatActivity(t, project.Split, session)
	if timelineCount(seat.Timeline, toolID) != 0 {
		t.Fatalf("tool event must not appear in seat timeline: %+v", seat.Timeline)
	}
	if seat.LastAction == nil || seat.LastAction.Tool != "Bash" || seat.LastAction.Ts != toolTS {
		t.Fatalf("seat last action = %+v", seat.LastAction)
	}
	seatTotal := 0
	for _, count := range seat.Heartbeat {
		seatTotal += count
	}
	if seatTotal != 1 || seat.Heartbeat[59] != 1 {
		t.Fatalf("seat heartbeat total = %d buckets=%v", seatTotal, seat.Heartbeat)
	}
}

func TestHubRemoteBindingChangesOnlyRunFields(t *testing.T) {
	h := openTestHandle(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	localID := insertHubEvent(t, h, "p2", "turn-started", "claude-userprompt", core.FormatTS(now.Add(-5*time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{})
	insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "build", "caller": "claude", "role": "builder",
	})
	insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, &session, map[string]any{
		"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "role": "builder",
	})
	data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true, nil, nil, false, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	split := data.ByProject["p2"].Split
	if split == nil || len(split.Seats) != 1 {
		t.Fatalf("expected owner seat, got %+v", split)
	}
	activity := split.Seats[0].Activity
	if activity.LastRun == nil || activity.LastRun.RunID != "aaaaaaaaaaaa" || activity.LastRun.DestinationProject != "p1" {
		t.Fatalf("expected remote lastRun, got %+v", activity.LastRun)
	}
	if len(activity.Timeline) != 1 || activity.Timeline[0].ID != localID {
		t.Fatalf("remote binding changed local timeline: %+v", activity.Timeline)
	}
	if activity.NewestEventTs == nil || *activity.NewestEventTs != core.FormatTS(now.Add(-5*time.Minute)) {
		t.Fatalf("remote binding changed newest event ts: %+v", activity.NewestEventTs)
	}
	total := 0
	for _, count := range activity.Heartbeat {
		total += count
	}
	if total != 1 {
		t.Fatalf("remote binding changed heartbeat counts: %+v", activity.Heartbeat)
	}
	if activity.Status != nil {
		t.Fatalf("remote binding changed local session status: %+v", activity.Status)
	}
}

func TestLoopSummaryStopsRoundsAtFirstApproval(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	start := func(runID, role, kind, phase, branch string, offset time.Duration, extra map[string]any) {
		payload := map[string]any{"kind": kind, "phase": phase, "target": branch, "role": role}
		for key, value := range extra {
			payload[key] = value
		}
		insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(offset)), nil, nil, nil, mergePayload(payload, runID))
	}
	start("111111111111", "builder", "build", "wave2c", "feat/wave2c", -10*time.Minute, nil)
	start("222222222222", "reviewer", "diff", "wave2c-diff", "feat/wave2c", -9*time.Minute, map[string]any{"builder_run_id": "111111111111"})
	insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-8*time.Minute)), nil, nil, nil, mergePayload(map[string]any{
		"contract_status": "ok", "verdict": "approve", "role": "reviewer",
	}, "222222222222"))
	start("333333333333", "reviewer", "diff", "wave2c-diff", "feat/wave2c", -7*time.Minute, map[string]any{"builder_run_id": "111111111111"})
	summary, err := getLoopSummary(testCtx(), h.Reader(), "p1")
	if err != nil {
		t.Fatal(err)
	}
	if summary == nil || summary.DiffCount != 2 || summary.Rounds != 1 || !summary.Approved {
		t.Fatalf("expected rounds to stop at first approval, got %+v", summary)
	}
}

func TestHubProjectionCallbacksCanReenterMemoryReader(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "sess"
	insertHubEvent(t, h, "p1", "turn-stopped", "claude-stop", core.FormatTS(now.Add(-2*time.Minute)), strPtr("%1"), strPtr("10:20"), &session, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified",
	})
	insertHubEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "aaaaaaaaaaaa", "kind": "spec", "target": "specs/x.md", "caller": "claude", "role": "builder",
	})
	insertHubEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "aaaaaaaaaaaa", "contract_status": "ok", "result": "success", "report_path": "report.md", "role": "builder",
	})
	insertHubEvent(t, h, "p2", "run-started", "wrapper", core.FormatTS(now.Add(-time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "bbbbbbbbbbbb", "kind": "build", "repo": "repo", "caller": "claude", "role": "builder",
	})
	var aliveCalls, tailCalls, relCalls atomic.Int32
	reentry := func() { _, _ = GetProjectPrefs(testCtx(), h.Reader()) }
	dataCh := make(chan HubEnvelopeData, 1)
	errCh := make(chan error, 1)
	go func() {
		data, err := GetHubData(testCtx(), h.Reader(), testLive("%1", "10:20"), nil, nil, now.UnixMilli(), true,
			func(repo, runID string) *string { tailCalls.Add(1); reentry(); value := "tail"; return &value },
			func(project, target string) *string { relCalls.Add(1); reentry(); value := "rel"; return &value },
			false, nil, nil,
			func(session string, eventID int64) bool { aliveCalls.Add(1); reentry(); return true },
		)
		if err != nil {
			errCh <- err
			return
		}
		dataCh <- data
	}()
	select {
	case err := <-errCh:
		t.Fatal(err)
	case <-dataCh:
	case <-time.After(3 * time.Second):
		t.Fatal("GetHubData hung when projection callbacks re-entered the in-memory reader")
	}
	if aliveCalls.Load() == 0 || tailCalls.Load() == 0 || relCalls.Load() == 0 {
		t.Fatalf("callbacks not exercised: alive=%d tail=%d rel=%d", aliveCalls.Load(), tailCalls.Load(), relCalls.Load())
	}
}
