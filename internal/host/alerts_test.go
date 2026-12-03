package host

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

func TestParseDfAlertsThreshold(t *testing.T) {
	out := "Filesystem 1024-blocks Used Available Capacity Mounted on\n" +
		"/dev/sda1 100 90 10 90% /\n" +
		"/dev/sdb1 100 80 20 80% /data\n" +
		"/run/lock 100 95 5 95% /run/lock\n"
	alerts := ParseDfOutput(out)
	if len(alerts) != 1 || alerts[0].Kind != "disk" || alerts[0].Mount != "/" ||
		alerts[0].UsedPercent == nil || *alerts[0].UsedPercent != 90 {
		t.Fatalf("alerts = %+v", alerts)
	}
}

func TestParseLoadAlert(t *testing.T) {
	if alert := ParseLoadAvg("0.1 4.0 0.2 1/100 1\n", 4); alert != nil {
		t.Fatalf("equal load must not alert: %+v", alert)
	}
	alert := ParseLoadAvg("0.1 5.5 0.2 1/100 1\n", 4)
	if alert == nil || alert.Load5 == nil || *alert.Load5 != 5.5 || alert.Cores == nil || *alert.Cores != 4 {
		t.Fatalf("alert = %+v", alert)
	}
}

func TestParseZombieRowsFullCommand(t *testing.T) {
	out := "  PID  PPID STAT ELAPSED COMMAND\n" +
		"  100     1 Sl     120 parent proc with spaces\n" +
		"  101   100 Z       30 zombie child proc\n"
	rows := ParseZombieRows(out)
	if len(rows) != 1 || rows[0].PID != 101 || rows[0].PPID != 100 || rows[0].AgeSeconds != 30 {
		t.Fatalf("rows = %+v", rows)
	}
	if rows[0].ParentCommand == nil || *rows[0].ParentCommand != "parent proc with spaces" {
		t.Fatalf("parent = %+v", rows[0])
	}
}

func TestGetAlertsHostProbesAndQuietNonDebian(t *testing.T) {
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		switch cmd.Name {
		case "df":
			return CommandResult{Stdout: "Filesystem Blocks Used Avail Cap Mount\n/dev/sda1 100 90 10 90% /\n"}, nil
		case "ps":
			return CommandResult{Stdout: "PID PPID STAT ELAPSED COMMAND\n101 1 Z 30 zombie proc\n"}, nil
		}
		return CommandResult{}, errors.New("unexpected")
	}}
	observer := NewPackageObserver(runner, func(string) (string, error) { return "", errors.New("missing") }, pkgTime)
	alerts := GetAlerts(context.Background(), runner, observer, 4, func() (string, error) {
		return "0.1 9.0 0.2 1/100 1\n", nil
	})
	kinds := make([]string, 0)
	for _, alert := range alerts {
		kinds = append(kinds, alert.Kind+"/"+alert.Source+"/"+alert.State)
	}
	if len(alerts) != 3 {
		t.Fatalf("alerts = %+v", alerts)
	}
	if alerts[0].Kind != "disk" || alerts[1].Kind != "load" || alerts[2].Kind != "zombies" {
		t.Fatalf("order = %v", kinds)
	}
	for _, alert := range alerts {
		if alert.Kind == "source" && alert.Source == "packages" {
			t.Fatalf("non-Debian must stay quiet: %+v", alerts)
		}
	}
}

func TestGetAlertsPendingDoesNotCancelFlight(t *testing.T) {
	release := make(chan struct{})
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		<-release
		switch cmd.Name {
		case "apt":
			return CommandResult{Stdout: ""}, nil
		case "apt-mark":
			return CommandResult{Stdout: ""}, nil
		case "apt-get":
			return CommandResult{Stdout: "0 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.\n"}, nil
		case "dpkg":
			return CommandResult{Stdout: "amd64\n"}, nil
		}
		return CommandResult{}, errors.New("unexpected")
	}}
	observer := NewPackageObserver(runner, func(string) (string, error) { return "/usr/bin/tool", nil }, pkgTime)
	started := time.Now()
	alerts := GetAlerts(context.Background(), &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		switch cmd.Name {
		case "df":
			return CommandResult{Stdout: "Filesystem Blocks Used Avail Cap Mount\n"}, nil
		case "ps":
			return CommandResult{Stdout: "PID PPID STAT ELAPSED COMMAND\n"}, nil
		}
		return CommandResult{}, errors.New("unexpected")
	}}, observer, 4, func() (string, error) { return "0.1 0.1 0.1 1/1 1\n", nil })
	if elapsed := time.Since(started); elapsed < 900*time.Millisecond {
		t.Fatalf("returned too early: %s", elapsed)
	}
	foundPending := false
	for _, alert := range alerts {
		if alert.Kind == "source" && alert.Source == "packages" && alert.State == "pending" {
			foundPending = true
		}
		if alert.Kind == "source" && alert.Source == "packages" && alert.State == "failed" {
			t.Fatalf("timeout must not claim failure: %+v", alerts)
		}
	}
	if !foundPending {
		t.Fatalf("alerts = %+v", alerts)
	}
	close(release)
	done, pending := observer.Await(context.Background(), 5*time.Second)
	if pending || done == nil {
		t.Fatalf("flight was cancelled: pending=%v obs=%+v", pending, done)
	}
}

func TestGetAlertsOverlapsHostAndPackageProbes(t *testing.T) {
	hostEntered := make(chan struct{})
	pkgEntered := make(chan struct{})
	var pkgOnce sync.Once

	hostRunner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		switch cmd.Name {
		case "df":
			close(hostEntered)
			select {
			case <-pkgEntered:
			case <-time.After(2 * time.Second):
				return CommandResult{}, errors.New("package probe did not overlap with host probes")
			}
			return CommandResult{Stdout: "Filesystem Blocks Used Avail Cap Mount\n/dev/sda1 100 90 10 90% /\n"}, nil
		case "ps":
			return CommandResult{Stdout: "PID PPID STAT ELAPSED COMMAND\n101 1 Z 30 zombie proc\n"}, nil
		}
		return CommandResult{}, errors.New("unexpected")
	}}

	pkgRunner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		pkgOnce.Do(func() { close(pkgEntered) })
		select {
		case <-hostEntered:
		case <-time.After(2 * time.Second):
			return CommandResult{}, errors.New("host probe did not overlap with package probe")
		}
		switch cmd.Name {
		case "apt":
			return CommandResult{Stdout: "Listing...\ncurl/stable 8.0-2 amd64 [upgradable from: 8.0-1]\n"}, nil
		case "apt-mark":
			return CommandResult{Stdout: ""}, nil
		case "apt-get":
			return CommandResult{Stdout: "Inst curl [8.0-1] (8.0-2 Debian:12/stable [amd64])\n1 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.\n"}, nil
		case "dpkg":
			return CommandResult{Stdout: "amd64\n"}, nil
		}
		return CommandResult{}, errors.New("unexpected")
	}}

	observer := NewPackageObserver(pkgRunner, func(string) (string, error) { return "/usr/bin/tool", nil }, pkgTime)
	alerts := GetAlerts(context.Background(), hostRunner, observer, 4, func() (string, error) {
		return "0.1 9.0 0.2 1/100 1\n", nil
	})
	if len(alerts) != 4 {
		t.Fatalf("alerts = %+v, want 4", alerts)
	}
	wantKinds := []string{"disk", "load", "zombies", "updates"}
	for i, want := range wantKinds {
		if alerts[i].Kind != want {
			t.Fatalf("alerts[%d].Kind = %q, want %q (all=%+v)", i, alerts[i].Kind, want, alerts)
		}
	}
}
