package host

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"
)

func pkgTime() time.Time { return time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC) }

func TestParsePackageListing(t *testing.T) {
	raw := "Listing...\n" +
		"aaa/stable-security 2.0 amd64 [upgradable from: 1.0]\n" +
		"garbage line\n" +
		"bbb/stable 3.0 all [upgradable from: 2.0]\n"
	rows, recognized := ParsePackageListing(raw)
	if recognized {
		t.Fatal("unrecognized line must flag partial listing")
	}
	if len(rows) != 2 || rows[0].Name != "aaa" || rows[0].Arch != "amd64" || rows[0].Key != "aaa:amd64" ||
		rows[0].FromVersion != "1.0" || rows[0].ToVersion != "2.0" || !rows[0].Security {
		t.Fatalf("rows = %+v", rows)
	}
	if rows[1].Security {
		t.Fatalf("rows = %+v", rows)
	}
}

func TestParseHoldAndSimulation(t *testing.T) {
	holds, recognized := ParseHoldListing("aaa\nbbb:amd64\n")
	if !recognized || len(holds) != 2 || holds[0].Arch != nil || holds[1].Arch == nil || *holds[1].Arch != "amd64" {
		t.Fatalf("holds = %+v, %v", holds, recognized)
	}
	empty, recognized := ParseHoldListing("")
	if !recognized || len(empty) != 0 {
		t.Fatalf("empty holds = %+v, %v", empty, recognized)
	}

	out := "NOTE: This is only a simulation!\nReading package lists...\n" +
		"Inst aaa [1.0] (2.0 stable [amd64])\nInst bbb:arm64 [1.0] (2.0 stable)\n" +
		"2 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.\n"
	sim, recognized := ParseSimulationListing(out)
	if !recognized || len(sim) != 2 {
		t.Fatalf("simulation = %+v, %v", sim, recognized)
	}
	if sim[0].Name != "aaa" || sim[0].Arch == nil || *sim[0].Arch != "amd64" || sim[0].Version == nil || *sim[0].Version != "2.0" {
		t.Fatalf("first = %+v", sim[0])
	}
	if sim[1].Name != "bbb" || sim[1].Arch == nil || *sim[1].Arch != "arm64" {
		t.Fatalf("second = %+v", sim[1])
	}
	if _, ok := ParseSimulationListing("random prose\n"); ok {
		t.Fatal("prose must not prove a simulation")
	}
	if rows, ok := ParseSimulationListing("0 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.\n"); !ok || len(rows) != 0 {
		t.Fatalf("zero summary = %+v, %v", rows, ok)
	}
}

func packageFakeRunner(t *testing.T) *fakeRunner {
	return &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		switch cmd.Name {
		case "apt":
			return CommandResult{Stdout: "zeta/stable 2.0 amd64 [upgradable from: 1.0]\n" +
				"alpha+plus/stable 2.0 amd64 [upgradable from: 1.0]\n" +
				"alpha/stable 2.0 amd64 [upgradable from: 1.0]\n"}, nil
		case "apt-mark":
			return CommandResult{Stdout: "zeta\n"}, nil
		case "apt-get":
			return CommandResult{Stdout: "Inst zeta [1.0] (2.0 stable [amd64])\n"}, nil
		case "dpkg":
			return CommandResult{Stdout: "amd64\n"}, nil
		}
		t.Fatalf("unexpected command %s", cmd.Name)
		return CommandResult{}, nil
	}}
}

func TestNormalizePackageCandidatesSortAndSelection(t *testing.T) {
	runner := packageFakeRunner(t)
	observer := NewPackageObserver(runner, func(string) (string, error) { return "/usr/bin/tool", nil }, pkgTime)
	obs := observer.Read(context.Background())
	if obs.State != "ok" || obs.LastGoodAt == nil || obs.ToolsMissing {
		t.Fatalf("observation = %+v", obs)
	}
	normalized := NormalizePackageCandidates(obs)
	keys := make([]string, len(normalized.Candidates))
	for i, candidate := range normalized.Candidates {
		keys[i] = candidate.Key
	}
	if strings.Join(keys, ",") != "alpha+plus:amd64,alpha:amd64,zeta:amd64" {
		t.Fatalf("keys = %v", keys)
	}
	zeta := normalized.Candidates[2]
	if !zeta.Held || zeta.SelectedNow {
		t.Fatalf("zeta = %+v", zeta)
	}
	if zeta.Reason != ReasonUnknown || zeta.Conflict != true {
		t.Fatalf("held+selected must stay unknown: %+v", zeta)
	}
	if !normalized.SelectionKnown {
		t.Fatal("selection must be known with both child probes ok")
	}
	section := BuildPackageSection(obs)
	if section.State != "partial" || section.Counts == nil || section.Counts.Total != 3 {
		t.Fatalf("section = %+v", section)
	}
}

func TestPackageLastGoodRetention(t *testing.T) {
	now := pkgTime()
	var fail bool
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		if fail && (cmd.Name == "apt" || cmd.Name == "apt-mark" || cmd.Name == "apt-get" || cmd.Name == "dpkg") {
			return CommandResult{}, errors.New("probe failed")
		}
		return packageFakeRunner(t).respond(cmd)
	}}
	observer := NewPackageObserver(runner, func(string) (string, error) { return "/usr/bin/tool", nil }, func() time.Time { return now })
	first := observer.Read(context.Background())
	if first.State != "ok" {
		t.Fatalf("first = %+v", first)
	}
	fail = true
	now = now.Add(6 * time.Minute)
	second := observer.Read(context.Background())
	if second.State != "failed" || len(second.Rows) == 0 || second.LastGoodAt == nil {
		t.Fatalf("second = %+v", second)
	}
	section := BuildPackageSection(second)
	if section.State != "partial" || len(section.Candidates) == 0 || section.LastGoodAt == nil {
		t.Fatalf("section = %+v", section)
	}
}

func TestNonDebianPackagesWireShape(t *testing.T) {
	var calls int
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		calls++
		return CommandResult{}, errors.New("must not run")
	}}
	lookPath := func(string) (string, error) { return "", errors.New("missing") }
	observer := NewPackageObserver(runner, lookPath, pkgTime)
	obs := observer.Read(context.Background())
	if calls != 0 {
		t.Fatalf("spawned %d Debian probes", calls)
	}
	if !observer.DebianToolsMissing() || obs.State != "failed" {
		t.Fatalf("observation = %+v", obs)
	}
	section := observer.ToPackagesSection(pkgTime())
	payload, err := json.Marshal(section)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"observedAt":"2026-12-03T10:00:00.000Z","lastGoodAt":null,"state":"unavailable","candidates":[],"counts":null,"truncated":false,"warnings":["package-query-failed"]}`
	if string(payload) != want {
		t.Fatalf("section = %s", payload)
	}
}
