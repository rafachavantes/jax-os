package host

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func statFixture(pid, ppid int, start int64) *ProcStat {
	return &ProcStat{PID: pid, Comm: "comm", State: "S", PPID: ppid, StartTime: start}
}

func phase(stats ...*ProcStat) IdentityPhase {
	phase := IdentityPhase{Stats: make(map[int]*ProcStat), Attempted: make(map[int]bool)}
	for _, stat := range stats {
		phase.Stats[stat.PID] = stat
		phase.Attempted[stat.PID] = true
	}
	return phase
}

func TestParseProcStatSpacesAndParens(t *testing.T) {
	raw := "123 (comm with (parens)) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 9999"
	stat := ParseProcStat(raw)
	if stat == nil || stat.PID != 123 || stat.Comm != "comm with (parens)" || stat.PPID != 1 || stat.StartTime != 9999 {
		t.Fatalf("stat = %+v", stat)
	}
	if ParseProcStat("bad") != nil {
		t.Fatal("malformed stat accepted")
	}
}

func TestParsePsWorkloadsFullCommand(t *testing.T) {
	raw := "  PID  PPID   UID STAT ELAPSED   RSS COMMAND\n" +
		"  100     1  1000 Sl     120   512 parent command with spaces\n" +
		"  101   100  1000 Z       30     0 zombie child\n"
	snapshot := ParsePsWorkloads(raw)
	if len(snapshot.Processes) != 2 || snapshot.Partial {
		t.Fatalf("snapshot = %+v", snapshot)
	}
	if snapshot.Processes[0].Comm != "parent command with spaces" || snapshot.Processes[1].Stat != "Z" ||
		snapshot.Processes[1].RSSKB == nil || *snapshot.Processes[1].RSSKB != 0 {
		t.Fatalf("processes = %+v", snapshot.Processes)
	}
}

func TestNormalizeFamily(t *testing.T) {
	cases := map[string]string{
		"Google Chrome Helper":  "chrome",
		"firefox-bin":           "firefox",
		"/usr/bin/codex":        "codex",
		"":                      "unknown",
		strings.Repeat("x", 80): strings.Repeat("x", 64),
	}
	for input, want := range cases {
		if got := NormalizeFamily(input); got != want {
			t.Fatalf("NormalizeFamily(%q) = %q, want %q", input, got, want)
		}
	}
}

func workloadSnapshot() ProcSnapshot {
	rssParent, rssChild := int64(1024), int64(2048)
	return ProcSnapshot{Processes: []ProcRow{
		{PID: 200, PPID: 1, UID: 1000, Stat: "Ss", AgeSeconds: 500, RSSKB: &rssParent, Comm: "bash"},
		{PID: 201, PPID: 200, UID: 1000, Stat: "S", AgeSeconds: 100, RSSKB: &rssChild, Comm: "node"},
	}, Total: 2}
}

func ownedInput() AttributeInput {
	return AttributeInput{
		Snapshot:        workloadSnapshot(),
		PanePIDs:        map[string]int64{"%1": 200},
		PaneIncarnation: "1:2",
		Before:          phase(statFixture(200, 1, 10), statFixture(201, 200, 11)),
		After:           phase(statFixture(200, 1, 10), statFixture(201, 200, 11)),
		Live: &LivePaneSnapshot{
			PaneIDs: map[string]bool{"%1": true}, Incarnation: "1:2",
			PanePIDs: map[string]int64{"%1": 200}, PaneDead: map[string]bool{"%1": false},
		},
		PaneDead: map[string]bool{"%1": false}, PaneSnapshotKnown: true,
	}
}

func TestAttributeOwnersPaneOwned(t *testing.T) {
	attribution := AttributeOwners(ownedInput())
	if attribution.OwnerByPID[201] != "%1" || attribution.OwnerByPID[200] != "%1" {
		t.Fatalf("owners = %+v", attribution)
	}
	if len(attribution.ReasonByPID) != 0 || attribution.Partial {
		t.Fatalf("attribution = %+v", attribution)
	}
}

func TestAttributeOwnersRaceCrossUIDBudgetAndDeadPane(t *testing.T) {
	input := ownedInput()
	input.After = phase(statFixture(200, 1, 10), statFixture(201, 200, 99))
	attribution := AttributeOwners(input)
	if attribution.ReasonByPID[201] != ReasonRace {
		t.Fatalf("race = %+v", attribution.ReasonByPID)
	}

	input = ownedInput()
	input.Snapshot.Processes[0].UID = 999
	attribution = AttributeOwners(input)
	if attribution.ReasonByPID[201] != ReasonCrossUID {
		t.Fatalf("cross-uid = %+v", attribution.ReasonByPID)
	}

	input = ownedInput()
	input.Before = IdentityPhase{Stats: map[int]*ProcStat{}, Attempted: map[int]bool{}}
	input.After = input.Before
	attribution = AttributeOwners(input)
	if attribution.ReasonByPID[201] != ReasonBudget {
		t.Fatalf("budget = %+v", attribution.ReasonByPID)
	}

	input = ownedInput()
	input.PaneDead = map[string]bool{"%1": true}
	attribution = AttributeOwners(input)
	if attribution.ReasonByPID[201] != ReasonRace {
		t.Fatalf("dead pane = %+v", attribution.ReasonByPID)
	}
}

func TestAttributeOwnersCycle(t *testing.T) {
	rss := int64(1)
	snapshot := ProcSnapshot{Processes: []ProcRow{
		{PID: 10, PPID: 11, UID: 1000, Stat: "S", AgeSeconds: 1, RSSKB: &rss, Comm: "a"},
		{PID: 11, PPID: 10, UID: 1000, Stat: "S", AgeSeconds: 1, RSSKB: &rss, Comm: "b"},
	}, Total: 2}
	input := AttributeInput{
		Snapshot: snapshot, PanePIDs: map[string]int64{}, PaneIncarnation: "1:1",
		Before:            phase(statFixture(10, 11, 1), statFixture(11, 10, 2)),
		After:             phase(statFixture(10, 11, 1), statFixture(11, 10, 2)),
		Live:              &LivePaneSnapshot{PaneIDs: map[string]bool{}, Incarnation: "1:1", PanePIDs: map[string]int64{}, PaneDead: map[string]bool{}},
		PaneSnapshotKnown: true,
	}
	attribution := AttributeOwners(input)
	if attribution.ReasonByPID[10] != ReasonCycle {
		t.Fatalf("cycle = %+v", attribution.ReasonByPID)
	}
}

func TestWorkloadsEmptyJSONShape(t *testing.T) {
	section := BuildWorkloadGroups(time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC), ProcSnapshot{Processes: []ProcRow{}}, Attribution{
		OwnerByPID: map[int]string{}, RootByPID: map[int]int{}, ReasonByPID: map[int]OwnerReason{},
	}, map[string]PaneContext{}, nil)
	payload, err := json.Marshal(section)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"groups":[]`, `"reasons":{}`, `"warning":null`, `"observedAt":"2026-12-03T10:00:00.000Z"`} {
		if !strings.Contains(string(payload), want) {
			t.Fatalf("payload missing %s: %s", want, payload)
		}
	}
}

func TestWorkloadGroupEqualRSSTieBreak(t *testing.T) {
	rss := int64(1024)
	snapshot := ProcSnapshot{Processes: []ProcRow{
		{PID: 1, PPID: 1, UID: 0, Stat: "S", AgeSeconds: 1, RSSKB: &rss, Comm: "alpha+x"},
		{PID: 2, PPID: 1, UID: 0, Stat: "S", AgeSeconds: 1, RSSKB: &rss, Comm: "Alpha"},
		{PID: 3, PPID: 1, UID: 0, Stat: "S", AgeSeconds: 1, RSSKB: &rss, Comm: "alpha"},
	}, Total: 3}
	attribution := Attribution{OwnerByPID: map[int]string{}, RootByPID: map[int]int{}, ReasonByPID: map[int]OwnerReason{}}
	section := BuildWorkloadGroups(time.Now(), snapshot, attribution, map[string]PaneContext{}, nil)
	keys := make([]string, len(section.Groups))
	for i, group := range section.Groups {
		keys[i] = group.Key
	}
	want := []string{"unknown:0:Alpha:2", "unknown:0:alpha+x:1", "unknown:0:alpha:3"}
	if strings.Join(keys, ",") != strings.Join(want, ",") {
		t.Fatalf("keys = %v", keys)
	}
}
