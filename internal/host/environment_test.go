package host

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func decodeComponents(t *testing.T, section ComponentsSection) map[string]ComponentResult {
	t.Helper()
	out := make(map[string]ComponentResult, len(section.Components))
	for _, component := range section.Components {
		out[string(component.ID)] = component
	}
	return out
}

func TestParseMountInfoAndSelectMount(t *testing.T) {
	text := "100 1 8:1 / / rw - ext4 /dev/sda1 rw\n" +
		"101 100 0:26 / /tmp rw - tmpfs tmpfs rw\n" +
		"102 100 8:2 / /space\\040dir rw - ext4 /dev/sdb1 rw\n" +
		"103 100 8:9 / /tmp rw - ext4 /dev/over rw\n"
	mounts := ParseMountInfo(text)
	if len(mounts) != 4 || mounts[2].MountPoint != "/space dir" {
		t.Fatalf("mounts = %+v", mounts)
	}
	if selected := SelectMount(mounts, "/tmp/x"); selected == nil || selected.MajorMinor != "8:9" {
		t.Fatalf("overmount = %+v", selected)
	}
	if selected := SelectMount(mounts, "/space dir/file"); selected == nil || selected.MajorMinor != "8:2" {
		t.Fatalf("space mount = %+v", selected)
	}
}

func baseEnvironmentDeps(now time.Time, mono *time.Duration) EnvironmentDeps {
	return EnvironmentDeps{
		Now:       func() time.Time { return now },
		Monotonic: func() time.Duration { return *mono },
		Settings: func() (core.GeneralSettings, error) {
			return core.DefaultSettings("/home/test"), nil
		},
		Presence: func() KeyPresence { return KeyPresence{} },
		OwnDB: func(context.Context) (OwnDBSnapshot, error) {
			latest := "2026-12-03T09:59:00.000Z"
			return OwnDBSnapshot{SchemaVersion: 19, LatestMetricTS: &latest}, nil
		},
		PaneContextDB:    func(context.Context, string) (*LastKnownPaneContext, error) { return nil, nil },
		CheckProjects:    func(context.Context, string) error { return nil },
		ListPanes:        func(context.Context) ([]LivePane, error) { return []LivePane{}, nil },
		TtydTransport:    func() (string, string) { return "", "" },
		HTTPOK:           func(context.Context, string) bool { return true },
		CLI:              func(string) ComponentState { return StateUnknown },
		LinearCredential: func() bool { return false },
		EnvFile:          func() core.EnvFileState { return core.EnvFileOK },
		ReadMountInfo: func() (string, error) {
			return "100 1 8:1 / / rw - ext4 /dev/sda1 rw\n101 100 8:1 / /tmp rw - ext4 /dev/sda1 rw\n", nil
		},
		Statfs: func(string) (StatfsFacts, error) {
			return StatfsFacts{Bsize: 4096, Blocks: 1000, Bfree: 250, Bavail: 200}, nil
		},
		Realpath: func(string) (string, error) { return "/tmp", nil },
		PS:       func(context.Context) (string, error) { return "  1     0     0 S 10 100 init\n", nil },
		ReadProc: func(pid int) (string, error) {
			return statLine(pid, 0, "S", 1), nil
		},
	}
}

func statLine(pid, ppid int, state string, start int64) string {
	fields := []string{state, fmt.Sprint(ppid)}
	for len(fields) < 19 {
		fields = append(fields, "0")
	}
	fields = append(fields, fmt.Sprint(start))
	return fmt.Sprintf("%d (comm) %s", pid, strings.Join(fields, " "))
}

func TestGetResourcesAndStaleFallback(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mono := time.Duration(0)
	deps := baseEnvironmentDeps(now, &mono)
	runtime := NewEnvironmentRuntime(deps, nil)
	section := runtime.GetResources(context.Background())
	if section.State != "ok" || section.Tmp == nil || section.Tmp.FSType != "ext4" || !section.Tmp.SharedRoot ||
		section.Tmp.UsedGB != float64(750*4096)/1e9 || section.Tmp.TotalGB != float64(1000*4096)/1e9 {
		t.Fatalf("section = %+v", section)
	}
	if section.Tmp == nil || section.Tmp.AvailableGB != float64(200*4096)/1e9 {
		t.Fatalf("capacity = %+v", section.Tmp)
	}
	mono += 10 * time.Second
	deps.Statfs = func(string) (StatfsFacts, error) { return StatfsFacts{}, errors.New("statfs failed") }
	runtime.deps = deps
	stale := runtime.GetResources(context.Background())
	if stale.State != "unavailable" || !stale.Stale || stale.Tmp == nil || stale.Warning == nil || *stale.Warning != "statfs-failed" {
		t.Fatalf("stale = %+v", stale)
	}
}

func TestBuildComponentsStatesAndOrder(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	presence := KeyPresence{}
	presence.Linear = true
	presence.Agents.Agy = true
	settings := core.DefaultSettings("/home/test")
	settings.Integrations.Agents.Claude = true
	settings.Integrations.Agents.Codex = true
	deps := baseEnvironmentDeps(now, new(time.Duration))
	deps.Settings = func() (core.GeneralSettings, error) { return settings, nil }
	deps.Presence = func() KeyPresence { return presence }
	deps.CLI = func(name string) ComponentState {
		switch name {
		case "claude":
			return StateHealthy
		case "codex":
			return StateNeedsConfiguration
		}
		return StateUnknown
	}
	runtime := NewEnvironmentRuntime(deps, nil)
	components := runtime.GetComponents(context.Background()).Components
	order := make([]string, len(components))
	for i, component := range components {
		order[i] = string(component.ID)
	}
	wantOrder := "database,projects,tmux,ttyd,github,linear,claude,codex,opencode,agy,metrics,host-probes,env-file"
	if strings.Join(order, ",") != wantOrder {
		t.Fatalf("order = %v", order)
	}
	byID := decodeComponents(t, ComponentsSection{Components: components})
	if byID["database"].State != StateHealthy || byID["metrics"].State != StateHealthy ||
		byID["projects"].State != StateHealthy || byID["tmux"].State != StateHealthy ||
		byID["env-file"].State != StateHealthy {
		t.Fatalf("healthy rows = %+v", byID)
	}
	if byID["github"].State != StateDisabledDefault || byID["linear"].State != StateDisabledExplicit {
		t.Fatalf("disabled rows = %+v", byID)
	}
	if byID["claude"].Detail == nil || *byID["claude"].Detail != "cli-present" {
		t.Fatalf("claude = %+v", byID["claude"])
	}
	if byID["codex"].State != StateNeedsConfiguration || byID["codex"].Detail == nil || *byID["codex"].Detail != "cli-missing" {
		t.Fatalf("codex = %+v", byID["codex"])
	}
	if byID["agy"].State != StateDisabledExplicit {
		t.Fatalf("agy = %+v", byID["agy"])
	}
	if byID["host-probes"].Detail == nil || *byID["host-probes"].Detail != "not-checked" {
		t.Fatalf("host-probes = %+v", byID["host-probes"])
	}
}

func TestComponentsStaleMetrics(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	deps := baseEnvironmentDeps(now, new(time.Duration))
	deps.OwnDB = func(context.Context) (OwnDBSnapshot, error) {
		latest := "2026-12-03T09:00:00.000Z"
		return OwnDBSnapshot{SchemaVersion: 19, LatestMetricTS: &latest}, nil
	}
	runtime := NewEnvironmentRuntime(deps, nil)
	byID := decodeComponents(t, runtime.GetComponents(context.Background()))
	if byID["metrics"].State != StateUnavailable || byID["metrics"].Detail == nil || *byID["metrics"].Detail != "stale" {
		t.Fatalf("metrics = %+v", byID["metrics"])
	}
}

func TestLoopbackBaseGate(t *testing.T) {
	for _, value := range []string{"http://127.0.0.1:7681", "http://localhost:7681", "https://[::1]:8443", "http://example.com:1"} {
		_, ok := LoopbackBase(value)
		want := !strings.Contains(value, "example.com")
		if ok != want {
			t.Fatalf("LoopbackBase(%q) = %v", value, ok)
		}
	}
	if _, ok := LoopbackBase("ftp://127.0.0.1/x"); ok {
		t.Fatal("non-http scheme accepted")
	}
}

func TestComponentsTtydExternalUnverifiedAndLoopbackProbe(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	settings := core.DefaultSettings("/home/test")
	settings.Integrations.Ttyd = true
	presence := KeyPresence{Ttyd: true}
	probeCalls := 0
	deps := baseEnvironmentDeps(now, new(time.Duration))
	deps.Settings = func() (core.GeneralSettings, error) { return settings, nil }
	deps.Presence = func() KeyPresence { return presence }
	deps.TtydTransport = func() (string, string) { return "http://203.0.113.5:7681", "https://203.0.113.6:7681" }
	deps.HTTPOK = func(context.Context, string) bool {
		probeCalls++
		return true
	}
	runtime := NewEnvironmentRuntime(deps, nil)
	byID := decodeComponents(t, runtime.GetComponents(context.Background()))
	if byID["ttyd"].State != StateUnknown || byID["ttyd"].Detail == nil ||
		*byID["ttyd"].Detail != "external-unverified-ro-rw" {
		t.Fatalf("external = %+v", byID["ttyd"])
	}
	if probeCalls != 0 {
		t.Fatalf("external probe ran %d times", probeCalls)
	}

	deps.TtydTransport = func() (string, string) { return "http://127.0.0.1:7681", "http://localhost:7681" }
	runtime = NewEnvironmentRuntime(deps, nil)
	byID = decodeComponents(t, runtime.GetComponents(context.Background()))
	if byID["ttyd"].State != StateHealthy || byID["ttyd"].Detail == nil || *byID["ttyd"].Detail != "http-ok-both" {
		t.Fatalf("loopback = %+v", byID["ttyd"])
	}
	if probeCalls != 2 {
		t.Fatalf("loopback probes = %d", probeCalls)
	}
}

func TestHostProbesProgression(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mono := time.Duration(0)
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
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
	packages := NewPackageObserver(runner, func(string) (string, error) { return "/usr/bin/tool", nil }, func() time.Time { return now })
	deps := baseEnvironmentDeps(now, &mono)
	deps.ListPanes = func(context.Context) ([]LivePane, error) { return []LivePane{}, nil }
	runtime := NewEnvironmentRuntime(deps, packages)

	before := decodeComponents(t, runtime.GetComponents(context.Background()))
	if before["host-probes"].Detail == nil || *before["host-probes"].Detail != "not-checked" {
		t.Fatalf("before = %+v", before["host-probes"])
	}
	if section := runtime.GetResources(context.Background()); section.State != "ok" {
		t.Fatalf("resources = %+v", section)
	}
	partial := decodeComponents(t, runtime.GetComponents(context.Background()))
	if partial["host-probes"].State != StateUnknown || *partial["host-probes"].Detail != "sections-partial" {
		t.Fatalf("partial = %+v", partial["host-probes"])
	}
	if section := runtime.GetPackages(context.Background()); section.State != "ok" {
		t.Fatalf("packages = %+v", section)
	}
	if section := runtime.GetWorkloads(context.Background()); section.State != "ok" {
		t.Fatalf("workloads = %+v", section)
	}
	observed := decodeComponents(t, runtime.GetComponents(context.Background()))
	if observed["host-probes"].State != StateHealthy || *observed["host-probes"].Detail != "sections-observed" {
		t.Fatalf("observed = %+v", observed["host-probes"])
	}
}

func TestGetPackagesCancelledJoiningFirstFlight(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mono := time.Duration(0)
	started := make(chan struct{})
	var startOnce sync.Once
	release := make(chan struct{})

	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		startOnce.Do(func() { close(started) })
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
	packages := NewPackageObserver(runner, func(string) (string, error) { return "/usr/bin/tool", nil }, func() time.Time { return now })
	runtime := NewEnvironmentRuntime(baseEnvironmentDeps(now, &mono), packages)

	firstDone := make(chan *PackageObservation, 1)
	go func() {
		firstDone <- packages.Read(context.Background())
	}()
	<-started

	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()

	section := runtime.GetPackages(cancelledCtx)
	if section.ObservedAt != core.FormatTS(now) || section.LastGoodAt != nil || section.State != "unavailable" ||
		section.Candidates == nil || len(section.Candidates) != 0 || section.Counts != nil || section.Truncated ||
		len(section.Warnings) != 1 || section.Warnings[0] != WarningPackageQueryFailed {
		t.Fatalf("section = %+v", section)
	}

	runtime.obsMu.Lock()
	pkgObserved := runtime.observedSections.packages
	runtime.obsMu.Unlock()
	if pkgObserved == nil || *pkgObserved {
		t.Fatalf("observedSections.packages = %v, want false", pkgObserved)
	}

	components := decodeComponents(t, runtime.GetComponents(context.Background()))
	if components["host-probes"].State != StateUnavailable {
		t.Fatalf("host-probes = %+v, want unavailable", components["host-probes"])
	}

	close(release)
	if obs := <-firstDone; obs == nil || obs.State != "ok" {
		t.Fatalf("first flight = %+v, want ok", obs)
	}
}
