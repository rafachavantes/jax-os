package db

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	codexCardA = "11111111-2222-3333-4444-555555555555"
	codexCardB = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
)

func codexCardThread(id, owner, status string) core.CodexThread {
	return core.CodexThread{ThreadID: id, Owner: strPtr(owner), Source: "cli", Status: status}
}

func codexCardBinding(project, pane, incarnation string) core.CodexTerminalBinding {
	return core.CodexTerminalBinding{
		Project: project,
		Terminal: core.CodexTerminal{
			Pane: pane, TmuxIncarnation: incarnation, Session: "agent",
		},
	}
}

func codexCardSnapshot(loaded []string, threads ...core.CodexThread) *core.CodexSnapshot {
	return &core.CodexSnapshot{Ok: true, LoadedThreadIDs: loaded, Threads: threads}
}

func codexCardSessionIDs(sessions []HubCodexSession) []string {
	ids := make([]string, 0, len(sessions))
	for _, session := range sessions {
		ids = append(ids, session.ThreadID)
	}
	return ids
}

func codexCardSeatIDs(split *HubSessionSplit) []string {
	if split == nil {
		return nil
	}
	ids := make([]string, 0, len(split.Seats))
	for _, seat := range split.Seats {
		if seat.SessionID != nil {
			ids = append(ids, *seat.SessionID)
		}
	}
	return ids
}

func assertCodexCardIDs(t *testing.T, project HubProject, wantSessions, wantSeats []string) {
	t.Helper()
	gotSessions := codexCardSessionIDs(project.CodexSessions)
	if len(gotSessions) != len(wantSessions) {
		t.Fatalf("codex sessions = %v, want %v", gotSessions, wantSessions)
	}
	for i := range wantSessions {
		if gotSessions[i] != wantSessions[i] {
			t.Fatalf("codex sessions = %v, want %v", gotSessions, wantSessions)
		}
	}
	gotSeats := codexCardSeatIDs(project.Split)
	if len(gotSeats) != len(wantSeats) {
		t.Fatalf("split seats = %v, want %v", gotSeats, wantSeats)
	}
	for i := range wantSeats {
		if gotSeats[i] != wantSeats[i] {
			t.Fatalf("split seats = %v, want %v", gotSeats, wantSeats)
		}
	}
}

func codexCardZeroHeartbeat(heartbeat []int) bool {
	if len(heartbeat) != 60 {
		return false
	}
	for _, count := range heartbeat {
		if count != 0 {
			return false
		}
	}
	return true
}

func codexCardEmptyActivity(activity HubScopedActivity) bool {
	return len(activity.Timeline) == 0 && activity.ActiveRun == nil && len(activity.ActiveRuns) == 0 &&
		activity.LastRun == nil && codexCardZeroHeartbeat(activity.Heartbeat) &&
		activity.LastAction == nil && activity.NewestEventTs == nil && activity.Status == nil
}

func getCodexCardHub(t *testing.T, h *DbHandle, live LiveSnapshot, statusMtimes map[string]string, snapshot *core.CodexSnapshot, now time.Time, terminals map[string]core.CodexTerminalBinding, names map[string]string) HubEnvelopeData {
	t.Helper()
	data, err := GetHubData(testCtx(), h.Reader(), live, statusMtimes, snapshot, now.UnixMilli(), true, nil, nil, false, names, terminals, nil)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestHubCodexCards(t *testing.T) {
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)

	t.Run("verified pre-event session appears once and first prompt enriches it", func(t *testing.T) {
		h := openTestHandle(t)
		snapshot := codexCardSnapshot([]string{codexCardA}, codexCardThread(codexCardA, "p", "idle"))
		terminals := map[string]core.CodexTerminalBinding{codexCardA: codexCardBinding("p", "%1", "10:20")}
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}
		names := map[string]string{codexCardA: "Real Name"}

		data := getCodexCardHub(t, h, LiveSnapshot{}, statusMtimes, snapshot, now, terminals, names)
		project, ok := data.ByProject["p"]
		if !ok {
			t.Fatalf("expected verified pre-event project, got %v", data.ByProject)
		}
		assertCodexCardIDs(t, project, []string{codexCardA}, []string{codexCardA})
		session := project.CodexSessions[0]
		if !session.PreEvent || session.ThreadID != codexCardA || session.Status != "idle" {
			t.Fatalf("unexpected pre-event session %+v", session)
		}
		if session.Terminal == nil || session.Terminal.Pane != "%1" || session.Terminal.TmuxIncarnation != "10:20" || session.Terminal.Session != "agent" {
			t.Fatalf("pre-event session terminal = %+v", session.Terminal)
		}
		if !session.SourceOk || session.Working || session.Attention || session.PendingAttention || session.RunInFlight ||
			session.Capsule != nil || session.LastEventTs != nil || session.SubagentCount != 0 {
			t.Fatalf("pre-event session carried history %+v", session)
		}
		seat := project.Split.Seats[0]
		if seat.Transport != "codex" || seat.SessionID == nil || *seat.SessionID != codexCardA || len(seat.Panes) != 0 {
			t.Fatalf("unexpected pre-event seat %+v", seat)
		}
		if seat.Name == nil || *seat.Name != "Real Name" {
			t.Fatalf("pre-event seat name = %v", seat.Name)
		}
		if !codexCardEmptyActivity(seat.Activity) || !codexCardEmptyActivity(project.Split.Unlinked) {
			t.Fatalf("pre-event split activity not empty: seat=%+v unlinked=%+v", seat.Activity, project.Split.Unlinked)
		}
		if len(project.Panes) != 0 || len(project.Timeline) != 0 || !codexCardZeroHeartbeat(project.Heartbeat) ||
			project.NewestEventTs != nil || project.FreshnessCount != 0 || project.PendingQuestion != nil ||
			len(project.ActiveRuns) != 0 || project.ActiveRun != nil || project.LastRun != nil {
			t.Fatalf("pre-event project carried history %+v", project)
		}
		membership, err := GetCodexSessions(testCtx(), h.Reader(), "p", snapshot, now.UnixMilli())
		if err != nil {
			t.Fatal(err)
		}
		if len(membership.Sessions) != 0 {
			t.Fatalf("pre-event session promoted membership: %+v", membership.Sessions)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); got != 0 {
			t.Fatalf("pre-event card wrote events: %d", got)
		}

		_, err = InsertWorkflowEvent(context.Background(), h.Writer(), core.IngressEvent{
			Project: "p", Role: "lead", Type: "turn-started", Source: "deterministic",
			Emitter: "codex-userprompt", HarnessSession: strPtr(codexCardA), Payload: map[string]any{},
		}, true, true, now)
		if err != nil {
			t.Fatal(err)
		}
		data = getCodexCardHub(t, h, LiveSnapshot{}, statusMtimes, snapshot, now.Add(time.Second), terminals, names)
		project = data.ByProject["p"]
		assertCodexCardIDs(t, project, []string{codexCardA}, []string{codexCardA})
		session = project.CodexSessions[0]
		if session.PreEvent || session.ThreadID != codexCardA || session.Terminal == nil {
			t.Fatalf("event-backed session wrong after first prompt: %+v", session)
		}
		membership, err = GetCodexSessions(testCtx(), h.Reader(), "p", snapshot, now.UnixMilli())
		if err != nil {
			t.Fatal(err)
		}
		if len(membership.Sessions) != 1 || membership.Sessions[0].ThreadID != codexCardA {
			t.Fatalf("membership after first prompt = %+v", membership.Sessions)
		}
	})

	t.Run("pre-event keeps tmux-first UUID order names and unlinked activity", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-time.Minute)), nil, nil, strPtr(codexCardB), map[string]any{})
		// A wrapper event alone must not let a display-only session claim a run.
		insertHubEvent(t, h, "p", "run-started", "wrapper", core.FormatTS(now.Add(-30*time.Second)), nil, nil, strPtr(codexCardA), map[string]any{
			"run_id": "bbbbbbbbbbbb", "kind": "build", "caller": "claude", "role": "builder",
		})
		snapshot := codexCardSnapshot([]string{codexCardA, codexCardB}, codexCardThread(codexCardA, "p", "idle"), codexCardThread(codexCardB, "p", "active"))
		terminals := map[string]core.CodexTerminalBinding{codexCardA: codexCardBinding("p", "%1", "10:20")}
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}
		data := getCodexCardHub(t, h, LiveSnapshot{}, statusMtimes, snapshot, now, terminals, map[string]string{
			codexCardA: "Fresh", codexCardB: "Existing",
		})
		project := data.ByProject["p"]
		assertCodexCardIDs(t, project, []string{codexCardA, codexCardB}, []string{codexCardA, codexCardB})
		byID := make(map[string]HubSessionSeat)
		for _, seat := range project.Split.Seats {
			byID[*seat.SessionID] = seat
		}
		if byID[codexCardA].Name == nil || *byID[codexCardA].Name != "Fresh" || byID[codexCardB].Name == nil || *byID[codexCardB].Name != "Existing" {
			t.Fatalf("seat names = %+v", byID)
		}
		if !codexCardEmptyActivity(byID[codexCardA].Activity) {
			t.Fatal("pre-event seat claimed activity")
		}
		if len(project.Split.Unlinked.ActiveRuns) != 1 || project.Split.Unlinked.ActiveRuns[0].RunID != "bbbbbbbbbbbb" {
			t.Fatalf("unlinked activity = %+v", project.Split.Unlinked)
		}
	})

	t.Run("departed idle session and codex seat filter together, active native work and tmux seats stay", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{})
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, strPtr(codexCardB), map[string]any{})
		snapshot := codexCardSnapshot([]string{codexCardA, codexCardB}, codexCardThread(codexCardA, "p", "idle"), codexCardThread(codexCardB, "p", "active"))
		terminals := map[string]core.CodexTerminalBinding{}
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}

		data := getCodexCardHub(t, h, LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}, statusMtimes, snapshot, now, terminals, nil)
		assertCodexCardIDs(t, data.ByProject["p"], []string{codexCardB}, []string{codexCardB})
		again := getCodexCardHub(t, h, LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}, statusMtimes, snapshot, now, terminals, nil)
		assertCodexCardIDs(t, again.ByProject["p"], []string{codexCardB}, []string{codexCardB})
		outage, err := GetHubData(testCtx(), h.Reader(), LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}, statusMtimes, snapshot, now.UnixMilli(), false, nil, nil, false, nil, terminals, nil)
		if err != nil || outage.TmuxSource != "failed" {
			t.Fatalf("expected tmux warning, got %q, %v", outage.TmuxSource, err)
		}
		assertCodexCardIDs(t, outage.ByProject["p"], []string{codexCardB}, []string{codexCardB})

		active := codexCardSnapshot([]string{codexCardA, codexCardB}, codexCardThread(codexCardA, "p", "active"), codexCardThread(codexCardB, "p", "active"))
		activeData := getCodexCardHub(t, h, LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}, statusMtimes, active, now, terminals, nil)
		assertCodexCardIDs(t, activeData.ByProject["p"], []string{codexCardB, codexCardA}, []string{codexCardA, codexCardB})
	})

	t.Run("failed or incomplete snapshots never hide or add pre-event rows", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "existing", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, strPtr(codexCardB), map[string]any{})
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}
		terminals := map[string]core.CodexTerminalBinding{codexCardA: codexCardBinding("p", "%1", "10:20")}
		threads := []core.CodexThread{codexCardThread(codexCardA, "p", "idle")}
		cases := map[string]*core.CodexSnapshot{
			"failed":          {Ok: false, LoadedThreadIDs: []string{codexCardA}, Threads: threads},
			"truncated":       {Ok: true, Truncated: true, LoadedThreadIDs: []string{codexCardA}, Threads: threads},
			"no loaded proof": {Ok: true, Threads: threads},
			"invalid loaded":  {Ok: true, LoadedThreadIDs: []string{"bad"}, Threads: threads},
			"ambiguous root":  codexCardSnapshot([]string{codexCardA}, codexCardThread(codexCardA, "p", "idle"), codexCardThread(codexCardA, "p", "active")),
			"wrong owner":     codexCardSnapshot([]string{codexCardA}, codexCardThread(codexCardA, "other", "idle")),
		}
		for name, snapshot := range cases {
			t.Run(name, func(t *testing.T) {
				data := getCodexCardHub(t, h, LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}, statusMtimes, snapshot, now, terminals, nil)
				if _, ok := data.ByProject["p"]; ok {
					t.Fatalf("pre-event project leaked on %s: %+v", name, data.ByProject["p"])
				}
				existing, ok := data.ByProject["existing"]
				if !ok || len(existing.CodexSessions) != 1 || existing.CodexSessions[0].ThreadID != codexCardB {
					t.Fatalf("existing event-backed policy changed on %s: %+v", name, existing)
				}
			})
		}
		remote := getCodexCardHub(t, h, LiveSnapshot{}, statusMtimes, codexCardSnapshot([]string{codexCardA}, threads...), now, nil, nil)
		if _, ok := remote.ByProject["p"]; ok {
			t.Fatalf("remote-only thread added pre-event project")
		}
		unscanned := getCodexCardHub(t, h, LiveSnapshot{}, map[string]string{}, codexCardSnapshot([]string{codexCardA}, threads...), now, terminals, nil)
		if _, ok := unscanned.ByProject["p"]; ok {
			t.Fatalf("unscanned project added pre-event row")
		}
	})

	t.Run("departed idle session retained for own foreign run clears capsule and leaves when finished", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-5*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{})
		insertHubEvent(t, h, "p", "turn-stopped", "codex-stop", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{
			"capsule_status": "needs_input", "capsule_rule": "classified", "message_tail": "still waiting?",
		})
		insertHubEvent(t, h, "p", "attention-needed", "codex-permission", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{})
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, strPtr(codexCardB), map[string]any{})
		insertHubEvent(t, h, "p", "turn-stopped", "codex-stop", core.FormatTS(now.Add(-time.Minute)), nil, nil, strPtr(codexCardB), map[string]any{
			"capsule_status": "needs_input", "capsule_rule": "classified", "message_tail": "b question?",
		})
		insertHubEvent(t, h, "q", "run-started", "wrapper", core.FormatTS(now.Add(-30*time.Second)), nil, nil, strPtr(codexCardA), map[string]any{
			"run_id": "cccccccccccc", "kind": "build", "caller": "codex", "role": "builder",
		})
		snapshot := codexCardSnapshot([]string{codexCardA, codexCardB}, codexCardThread(codexCardA, "p", "idle"), codexCardThread(codexCardB, "p", "active"))
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}
		departures := LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}

		baseline := getCodexCardHub(t, h, LiveSnapshot{}, statusMtimes, snapshot, now, nil, nil)
		if baseline.ByProject["p"].CodexSessions[0].Capsule == nil {
			t.Fatalf("fixture missing capsule: %+v", baseline.ByProject["p"].CodexSessions)
		}
		data := getCodexCardHub(t, h, departures, statusMtimes, snapshot, now, nil, nil)
		project := data.ByProject["p"]
		assertCodexCardIDs(t, project, []string{codexCardB, codexCardA}, []string{codexCardA, codexCardB})
		var retained, other *HubCodexSession
		for i := range project.CodexSessions {
			if project.CodexSessions[i].ThreadID == codexCardA {
				retained = &project.CodexSessions[i]
			} else {
				other = &project.CodexSessions[i]
			}
		}
		if retained.Capsule != nil || retained.PendingAttention || retained.Working || retained.Attention || retained.Status != "idle" {
			t.Fatalf("retained departed session kept stale state: %+v", retained)
		}
		if other == nil || other.Capsule == nil {
			t.Fatalf("peer session changed: %+v", other)
		}
		seatFound := false
		for _, seat := range project.Split.Seats {
			if seat.SessionID != nil && *seat.SessionID == codexCardA {
				seatFound = true
				if len(seat.Activity.ActiveRuns) != 1 || seat.Activity.ActiveRuns[0].RunID != "cccccccccccc" || seat.Activity.ActiveRuns[0].DestinationProject != "q" {
					t.Fatalf("retained seat activity = %+v", seat.Activity)
				}
			}
		}
		if !seatFound {
			t.Fatalf("retained seat missing")
		}
		outage, err := GetHubData(testCtx(), h.Reader(), departures, statusMtimes, snapshot, now.UnixMilli(), false, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		assertCodexCardIDs(t, outage.ByProject["p"], []string{codexCardB}, []string{codexCardB})
		if q := outage.ByProject["q"].Split; q == nil || len(q.Unlinked.ActiveRuns) != 1 || q.Unlinked.ActiveRuns[0].RunID != "cccccccccccc" {
			t.Fatal("tmux outage lost the foreign run")
		}

		_, err = InsertWorkflowEvent(context.Background(), h.Writer(), core.IngressEvent{
			Project: "q", Role: "builder", RunID: strPtr("cccccccccccc"), Type: "run-finished",
			Source: "deterministic", Emitter: "wrapper", HarnessSession: strPtr(codexCardA),
			Payload: map[string]any{"contract_status": "ok", "result": "success"},
		}, true, true, now.Add(time.Minute))
		if err != nil {
			t.Fatal(err)
		}
		finished := getCodexCardHub(t, h, departures, statusMtimes, snapshot, now.Add(time.Minute), nil, nil)
		assertCodexCardIDs(t, finished.ByProject["p"], []string{codexCardB}, []string{codexCardB})
		if finished.ByProject["p"].CodexSessions[0].Capsule == nil {
			t.Fatalf("peer capsule changed after A completed: %+v", finished.ByProject["p"].CodexSessions[0])
		}

		insertHubEvent(t, h, "p", "run-started", "wrapper", core.FormatTS(now.Add(2*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{
			"run_id": "eeeeeeeeeeee", "kind": "review", "caller": "codex", "role": "reviewer",
		})
		local, err := GetHubData(testCtx(), h.Reader(), departures, statusMtimes, snapshot, now.Add(3*time.Minute).UnixMilli(), false, nil, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		assertCodexCardIDs(t, local.ByProject["p"], []string{codexCardB, codexCardA}, []string{codexCardA, codexCardB})
		if a := local.ByProject["p"].CodexSessions[1]; a.Capsule != nil || a.PendingAttention {
			t.Fatal("tmux outage restored a stale question")
		}
	})

	t.Run("replacement B before its first prompt and first prompt does not inherit A", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{})
		insertHubEvent(t, h, "p", "turn-stopped", "codex-stop", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{
			"capsule_status": "needs_input", "capsule_rule": "classified", "message_tail": "a question?",
		})
		snapshot := codexCardSnapshot([]string{codexCardA, codexCardB}, codexCardThread(codexCardA, "p", "idle"), codexCardThread(codexCardB, "p", "idle"))
		terminals := map[string]core.CodexTerminalBinding{codexCardB: codexCardBinding("p", "%1", "10:20")}
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}
		departures := LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}
		names := map[string]string{codexCardA: "A Title"}

		data := getCodexCardHub(t, h, departures, statusMtimes, snapshot, now, terminals, names)
		project := data.ByProject["p"]
		assertCodexCardIDs(t, project, []string{codexCardB}, []string{codexCardB})
		session := project.CodexSessions[0]
		if session.ThreadID != codexCardB || !session.PreEvent || session.Capsule != nil || session.PendingAttention ||
			session.LastEventTs != nil || session.SubagentCount != 0 {
			t.Fatalf("replacement pre-event session inherited A: %+v", session)
		}
		if project.Split.Seats[0].Name != nil {
			t.Fatalf("replacement inherited a name: %v", *project.Split.Seats[0].Name)
		}
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(time.Second)), nil, nil, strPtr(codexCardB), map[string]any{})
		after := getCodexCardHub(t, h, departures, statusMtimes, snapshot, now.Add(time.Second), terminals, names)
		project = after.ByProject["p"]
		assertCodexCardIDs(t, project, []string{codexCardB}, []string{codexCardB})
		if project.CodexSessions[0].PreEvent || project.CodexSessions[0].ThreadID != codexCardB || project.CodexSessions[0].Capsule != nil {
			t.Fatalf("first B prompt did not enrich cleanly: %+v", project.CodexSessions[0])
		}
	})

	t.Run("unloaded departed owner leaves one unlinked run", func(t *testing.T) {
		h := openTestHandle(t)
		insertHubEvent(t, h, "p", "turn-started", "codex-userprompt", core.FormatTS(now.Add(-5*time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{})
		insertHubEvent(t, h, "p", "run-started", "wrapper", core.FormatTS(now.Add(-time.Minute)), nil, nil, strPtr(codexCardA), map[string]any{
			"run_id": "dddddddddddd", "kind": "build", "caller": "codex", "role": "builder",
		})
		snapshot := codexCardSnapshot([]string{})
		statusMtimes := map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}
		data := getCodexCardHub(t, h, LiveSnapshot{DepartedCodex: map[string]bool{codexCardA: true}}, statusMtimes, snapshot, now, nil, nil)
		project := data.ByProject["p"]
		if project.Split == nil {
			t.Fatalf("unlinked split missing: %+v", project)
		}
		if len(project.Split.Seats) != 0 {
			t.Fatalf("unloaded session still has seat: %+v", project.Split.Seats)
		}
		if len(project.Split.Unlinked.ActiveRuns) != 1 || project.Split.Unlinked.ActiveRuns[0].RunID != "dddddddddddd" {
			t.Fatalf("unlinked run lost or duplicated: %+v", project.Split.Unlinked.ActiveRuns)
		}
	})

	t.Run("historical cap and verified new project both hold", func(t *testing.T) {
		h := openTestHandle(t)
		for i := 0; i < HistoricalCap+3; i++ {
			project := fmt.Sprintf("hist%02d", i)
			insertHubEvent(t, h, project, "turn-started", "claude-userprompt", core.FormatTS(now.Add(-time.Duration(i)*time.Minute)), strPtr("%1"), strPtr("10:20"), nil, map[string]any{"message_tail": "x"})
		}
		snapshot := codexCardSnapshot([]string{codexCardA}, codexCardThread(codexCardA, "fresh", "idle"))
		terminals := map[string]core.CodexTerminalBinding{codexCardA: codexCardBinding("fresh", "%2", "10:20")}
		statusMtimes := map[string]string{"fresh": core.FormatTS(now.Add(-time.Minute))}
		data := getCodexCardHub(t, h, LiveSnapshot{}, statusMtimes, snapshot, now, terminals, nil)
		if !data.HistoricalTruncated {
			t.Fatalf("expected historical truncation")
		}
		if _, ok := data.ByProject["fresh"]; !ok {
			t.Fatalf("verified new project missing")
		}
		if len(data.ByProject) != HistoricalCap+1 {
			t.Fatalf("projects = %d, want %d", len(data.ByProject), HistoricalCap+1)
		}
	})

	t.Run("pre-event cards add no per-thread queries or events", func(t *testing.T) {
		countQueries := func(threads []core.CodexThread, terminals map[string]core.CodexTerminalBinding) (int, HubEnvelopeData) {
			h := openTestHandle(t)
			loaded := make([]string, 0, len(threads))
			for _, thread := range threads {
				loaded = append(loaded, thread.ThreadID)
			}
			snapshot := codexCardSnapshot(loaded, threads...)
			queries := 0
			reader := h.Reader().WithQueryObserver(func() { queries++ })
			data, err := GetHubData(testCtx(), reader, LiveSnapshot{}, map[string]string{"p": core.FormatTS(now.Add(-time.Minute))}, snapshot, now.UnixMilli(), true, nil, nil, false, nil, terminals, nil)
			if err != nil {
				t.Fatal(err)
			}
			if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); got != 0 {
				t.Fatalf("pre-event card wrote events: %d", got)
			}
			return queries, data
		}
		oneTerminals := map[string]core.CodexTerminalBinding{codexCardA: codexCardBinding("p", "%1", "10:20")}
		twoTerminals := map[string]core.CodexTerminalBinding{
			codexCardA: codexCardBinding("p", "%1", "10:20"),
			codexCardB: codexCardBinding("p", "%2", "10:20"),
		}
		oneQueries, oneData := countQueries([]core.CodexThread{codexCardThread(codexCardA, "p", "idle")}, oneTerminals)
		twoQueries, twoData := countQueries([]core.CodexThread{codexCardThread(codexCardA, "p", "idle"), codexCardThread(codexCardB, "p", "active")}, twoTerminals)
		if oneQueries != twoQueries {
			t.Fatalf("queries grew per thread: one=%d two=%d", oneQueries, twoQueries)
		}
		assertCodexCardIDs(t, oneData.ByProject["p"], []string{codexCardA}, []string{codexCardA})
		assertCodexCardIDs(t, twoData.ByProject["p"], []string{codexCardA, codexCardB}, []string{codexCardA, codexCardB})
	})
}
