package workflow

import (
	"sort"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	presenceA = "11111111-2222-3333-4444-555555555555"
	presenceB = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
)

func presenceSnapshotWith(loaded []string, threads ...core.CodexThread) *core.CodexSnapshot {
	return &core.CodexSnapshot{Ok: true, LoadedThreadIDs: loaded, Threads: threads}
}

func presenceThread(id, status string) core.CodexThread {
	owner := "proj"
	return core.CodexThread{ThreadID: id, Owner: &owner, Source: "cli", Status: status}
}

func presenceRow(id, pane, incarnation, command string) core.CodexTerminalObservation {
	return core.CodexTerminalObservation{
		Pane: pane, TmuxIncarnation: incarnation, Session: "agent",
		Command: command, Title: "work | proj | " + id, Eligible: true,
	}
}

func presenceShellRow(pane, incarnation, command string) core.CodexTerminalObservation {
	return core.CodexTerminalObservation{
		Pane: pane, TmuxIncarnation: incarnation, Session: "agent",
		Command: command, Title: "shell", Eligible: true,
	}
}

type presenceStep struct {
	snapshot   *core.CodexSnapshot
	rows       []core.CodexTerminalObservation
	tmuxFailed bool
	want       []string
}

func presenceOfStep(step presenceStep) *core.CodexSnapshot {
	snapshot := step.snapshot
	if snapshot == nil {
		threads := []core.CodexThread{presenceThread(presenceA, "active"), presenceThread(presenceB, "active")}
		snapshot = presenceSnapshotWith([]string{presenceA, presenceB}, threads...)
	}
	return snapshot
}

func runPresenceSteps(t *testing.T, steps []presenceStep) {
	t.Helper()
	var presence CodexPresence
	for index, step := range steps {
		snapshot := presenceOfStep(step)
		bindings := CodexTerminalBindings(snapshot, step.rows)
		departed := presence.Observe(snapshot, step.rows, !step.tmuxFailed, bindings)
		got := make([]string, 0, len(departed))
		for id, value := range departed {
			if value {
				got = append(got, id)
			}
		}
		sort.Strings(got)
		want := append([]string{}, step.want...)
		sort.Strings(want)
		if len(got) != len(want) {
			t.Fatalf("step %d: departed = %v, want %v", index, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("step %d: departed = %v, want %v", index, got, want)
			}
		}
	}
}

func TestCodexPresenceTransitions(t *testing.T) {
	bindA := presenceStep{
		rows: []core.CodexTerminalObservation{presenceRow(presenceA, "%1", "10:20", "codex")},
		want: nil,
	}

	t.Run("bind A then exit variants", func(t *testing.T) {
		variants := map[string][]core.CodexTerminalObservation{
			"shell":           {presenceShellRow("%1", "10:20", "bash")},
			"other non-codex": {presenceShellRow("%1", "10:20", "python")},
			"dead pane":       {{Pane: "%1", TmuxIncarnation: "10:20", Session: "agent", Command: "codex", Title: "work | proj | " + presenceA, Eligible: true, Dead: true}},
			"empty pane list": {},
		}
		for name, rows := range variants {
			t.Run(name, func(t *testing.T) {
				runPresenceSteps(t, []presenceStep{
					bindA,
					{rows: rows, want: []string{presenceA}},
				})
			})
		}
	})

	t.Run("B verifies on A pane then A rebinds elsewhere", func(t *testing.T) {
		bStep := presenceStep{
			rows: []core.CodexTerminalObservation{presenceRow(presenceB, "%1", "10:20", "codex")},
			want: []string{presenceA},
		}
		rebind := presenceStep{
			rows: []core.CodexTerminalObservation{
				presenceRow(presenceB, "%1", "10:20", "codex"),
				presenceRow(presenceA, "%2", "10:20", "codex"),
			},
			want: nil,
		}
		runPresenceSteps(t, []presenceStep{bindA, bStep, bStep, rebind})
	})

	t.Run("recycled pane number with new incarnation", func(t *testing.T) {
		runPresenceSteps(t, []presenceStep{
			bindA,
			{
				rows: []core.CodexTerminalObservation{presenceRow(presenceB, "%1", "11:21", "codex")},
				want: []string{presenceA},
			},
		})
	})

	t.Run("incomplete observations do not prove exit", func(t *testing.T) {
		threads := []core.CodexThread{presenceThread(presenceA, "active"), presenceThread(presenceB, "active")}
		validSnapshot := presenceSnapshotWith([]string{presenceA, presenceB}, threads...)
		badSteps := map[string]presenceStep{
			"tmux failed": {
				snapshot: validSnapshot, rows: []core.CodexTerminalObservation{}, tmuxFailed: true,
			},
			"codex failed": {
				snapshot: &core.CodexSnapshot{Ok: false, Ts: "t", Error: "down"}, rows: []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")},
			},
			"codex truncated": {
				snapshot: &core.CodexSnapshot{Ok: true, Truncated: true, LoadedThreadIDs: []string{presenceA}, Threads: threads},
				rows:     []core.CodexTerminalObservation{presenceRow(presenceA, "%1", "10:20", "codex")},
			},
			"loaded IDs omitted": {
				snapshot: &core.CodexSnapshot{Ok: true, Threads: threads},
				rows:     []core.CodexTerminalObservation{presenceRow(presenceA, "%1", "10:20", "codex")},
			},
			"loaded IDs invalid": {
				snapshot: presenceSnapshotWith([]string{"not-a-uuid"}, threads...),
				rows:     []core.CodexTerminalObservation{presenceRow(presenceA, "%1", "10:20", "codex")},
			},
			"loaded IDs duplicated": {
				snapshot: presenceSnapshotWith([]string{presenceA, presenceA}, threads...),
				rows:     []core.CodexTerminalObservation{presenceRow(presenceA, "%1", "10:20", "codex")},
			},
			"ambiguous title": {
				snapshot: validSnapshot,
				rows: []core.CodexTerminalObservation{{
					Pane: "%1", TmuxIncarnation: "10:20", Session: "agent",
					Command: "codex", Title: "work | proj | ambiguous", Eligible: true,
				}},
			},
			"missing title": {
				snapshot: validSnapshot,
				rows: []core.CodexTerminalObservation{{
					Pane: "%1", TmuxIncarnation: "10:20", Session: "agent",
					Command: "codex", Title: "", Eligible: false,
				}},
			},
			"empty command": {
				snapshot: validSnapshot,
				rows: []core.CodexTerminalObservation{{
					Pane: "%1", TmuxIncarnation: "10:20", Session: "agent",
					Command: "", Title: "work | proj | " + presenceA, Eligible: true,
				}},
			},
			"inconsistent incarnations": {
				snapshot: validSnapshot,
				rows: []core.CodexTerminalObservation{
					presenceShellRow("%1", "10:20", "bash"),
					presenceShellRow("%2", "11:21", "bash"),
				},
			},
		}
		for name, bad := range badSteps {
			t.Run(name, func(t *testing.T) {
				runPresenceSteps(t, []presenceStep{
					bindA,
					bad,
					{
						snapshot: validSnapshot,
						rows:     []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")},
						want:     []string{presenceA},
					},
				})
			})
		}
	})

	t.Run("never bound idle with B bound", func(t *testing.T) {
		runPresenceSteps(t, []presenceStep{{
			snapshot: presenceSnapshotWith([]string{presenceA, presenceB}, presenceThread(presenceA, "idle"), presenceThread(presenceB, "active")),
			rows:     []core.CodexTerminalObservation{presenceRow(presenceB, "%1", "10:20", "codex")},
			want:     nil,
		}})
	})

	t.Run("departure retained until active observation after detached idle", func(t *testing.T) {
		active := presenceSnapshotWith([]string{presenceA}, presenceThread(presenceA, "active"))
		idle := presenceSnapshotWith([]string{presenceA}, presenceThread(presenceA, "idle"))
		exit := []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")}
		runPresenceSteps(t, []presenceStep{
			bindA,
			{snapshot: active, rows: entryRowsFor(presenceA), want: nil},
			{snapshot: active, rows: exit, want: []string{presenceA}},
			{snapshot: active, rows: exit, want: []string{presenceA}},
			{snapshot: idle, rows: exit, want: []string{presenceA}},
			{snapshot: idle, rows: exit, want: []string{presenceA}},
			{snapshot: active, rows: exit, want: nil},
		})
	})

	t.Run("bind while idle then active unbound forgets", func(t *testing.T) {
		idle := presenceSnapshotWith([]string{presenceA}, presenceThread(presenceA, "idle"))
		active := presenceSnapshotWith([]string{presenceA}, presenceThread(presenceA, "active"))
		runPresenceSteps(t, []presenceStep{
			{snapshot: idle, rows: entryRowsFor(presenceA), want: nil},
			{snapshot: idle, rows: []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")}, want: []string{presenceA}},
			{snapshot: active, rows: []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")}, want: nil},
		})
	})

	t.Run("departed unloads then reappears unbound", func(t *testing.T) {
		runPresenceSteps(t, []presenceStep{
			bindA,
			{rows: []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")}, want: []string{presenceA}},
			{snapshot: presenceSnapshotWith([]string{}, presenceThread(presenceA, "active")), rows: []core.CodexTerminalObservation{}, want: nil},
			{snapshot: presenceSnapshotWith([]string{presenceA}, presenceThread(presenceA, "active")), rows: []core.CodexTerminalObservation{}, want: nil},
		})
	})
}

func entryRowsFor(id string) []core.CodexTerminalObservation {
	return []core.CodexTerminalObservation{presenceRow(id, "%1", "10:20", "codex")}
}

func TestCodexPresenceServersAndReturnedMapsAreIndependent(t *testing.T) {
	snapshot := presenceOfStep(presenceStep{})
	rows := entryRowsFor(presenceA)
	bindings := CodexTerminalBindings(snapshot, rows)
	var one, two CodexPresence
	if got := one.Observe(snapshot, rows, true, bindings); len(got) != 0 {
		t.Fatalf("one initial = %v", got)
	}
	if got := two.Observe(snapshot, rows, true, bindings); len(got) != 0 {
		t.Fatalf("two initial = %v", got)
	}

	exitRows := []core.CodexTerminalObservation{presenceShellRow("%1", "10:20", "bash")}
	exitBindings := CodexTerminalBindings(snapshot, exitRows)
	oneDeparted := one.Observe(snapshot, exitRows, true, exitBindings)
	if !oneDeparted[presenceA] {
		t.Fatalf("one departure = %v", oneDeparted)
	}
	if got := two.Observe(snapshot, rows, true, bindings); got[presenceA] {
		t.Fatalf("independent server two saw departure: %v", got)
	}
	delete(oneDeparted, presenceA)
	oneDeparted["bogus"] = true
	again := one.Observe(snapshot, exitRows, true, exitBindings)
	if !again[presenceA] || again["bogus"] {
		t.Fatalf("returned map mutated presence state: %v", again)
	}
}
