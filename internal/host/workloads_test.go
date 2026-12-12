package host

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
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

func TestReadProcStat(t *testing.T) {
	pid := os.Getpid()
	stat, err := ReadProcStat(pid)
	if err != nil {
		t.Fatal(err)
	}
	if stat.PID != pid || stat.Comm == "" || stat.State == "" || stat.StartTime <= 0 {
		t.Fatalf("stat = %+v", stat)
	}
	if _, err := ReadProcStat(0); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("invalid pid error = %v", err)
	}
}

func TestIsLiveAgyStat(t *testing.T) {
	if !IsLiveAgyStat(&ProcStat{Comm: "agy", State: "S"}) {
		t.Fatal("agy process rejected")
	}
	for _, stat := range []*ProcStat{
		nil,
		{Comm: "bash", State: "S"},
		{Comm: "agy", State: "Z"},
		{Comm: "agy", State: "X"},
	} {
		if IsLiveAgyStat(stat) {
			t.Fatalf("stat %+v accepted", stat)
		}
	}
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

func TestReadIdentityPhasePreservesPriorityOverBlockedReads(t *testing.T) {
	rss := int64(512)
	processes := []ProcRow{
		{PID: 200, PPID: 1, UID: 1000, Stat: "Ss", AgeSeconds: 500, RSSKB: &rss, Comm: "bash"},
		{PID: 201, PPID: 200, UID: 1000, Stat: "S", AgeSeconds: 400, RSSKB: &rss, Comm: "node"},
		{PID: 202, PPID: 201, UID: 1000, Stat: "S", AgeSeconds: 300, RSSKB: &rss, Comm: "worker"},
		{PID: 203, PPID: 202, UID: 1000, Stat: "S", AgeSeconds: 200, RSSKB: &rss, Comm: "child"},
	}
	for pid := 10; pid < 30; pid++ {
		processes = append(processes, ProcRow{PID: pid, PPID: 1, UID: 1000, Stat: "S", AgeSeconds: 10, RSSKB: &rss, Comm: "other"})
	}
	snapshot := ProcSnapshot{Processes: processes, Total: len(processes)}
	panePIDs := map[string]int64{"%1": 200}
	ordered := OrderIdentityPids(snapshot, panePIDs)
	if len(ordered) < 4 || ordered[0] != 200 || ordered[1] != 201 || ordered[2] != 202 || ordered[3] != 203 {
		t.Fatalf("ordered prefix = %v", ordered[:4])
	}

	unblock := make(chan struct{})
	defer close(unblock)

	start := time.Now()
	now := func() time.Duration { return time.Since(start) }
	readProc := func(pid int) (string, error) {
		switch pid {
		case 200:
			return statLine(200, 1, "S", 10), nil
		case 201:
			return statLine(201, 200, "S", 11), nil
		case 202:
			return statLine(202, 201, "S", 12), nil
		case 203:
			return statLine(203, 202, "S", 13), nil
		default:
			<-unblock
			return statLine(pid, 1, "S", int64(pid)), nil
		}
	}

	beforeReader := NewIdentityReader(readProc, now, 2)
	before := ReadIdentityPhase(ordered, beforeReader, now()+120*time.Millisecond, now)
	afterReader := NewIdentityReader(readProc, now, 2)
	after := ReadIdentityPhase(ordered, afterReader, now()+120*time.Millisecond, now)

	for _, pid := range []int{200, 201, 202, 203} {
		if before.Stats[pid] == nil || after.Stats[pid] == nil {
			t.Fatalf("priority pid %d lost to budget: before=%v after=%v", pid, before.Stats[pid], after.Stats[pid])
		}
	}

	attribution := AttributeOwners(AttributeInput{
		Snapshot:        snapshot,
		PanePIDs:        panePIDs,
		PaneIncarnation: "1:2",
		Before:          before,
		After:           after,
		Live: &LivePaneSnapshot{
			PaneIDs: map[string]bool{"%1": true}, Incarnation: "1:2",
			PanePIDs: panePIDs, PaneDead: map[string]bool{"%1": false},
		},
		PaneDead:          map[string]bool{"%1": false},
		PaneSnapshotKnown: true,
	})
	for _, pid := range []int{200, 201, 202, 203} {
		if attribution.OwnerByPID[pid] != "%1" {
			t.Fatalf("pid %d owner = %q reason = %q, want %%1", pid, attribution.OwnerByPID[pid], attribution.ReasonByPID[pid])
		}
	}
	if attribution.ReasonByPID[10] != ReasonBudget {
		t.Fatalf("blocked unrelated pid 10 reason = %q, want %q", attribution.ReasonByPID[10], ReasonBudget)
	}
}
