package executions

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type fakeProc struct {
	stats    map[int]string
	children map[int][]int
	cmdline  map[int][]string
	cwd      map[int]string
	exe      map[int]string
}

func (f fakeProc) Stat(pid int) (string, bool) { value, ok := f.stats[pid]; return value, ok }
func (f fakeProc) Children(pid int) ([]int, bool) {
	value, ok := f.children[pid]
	return value, ok
}
func (f fakeProc) Cmdline(pid int) ([]string, bool) {
	value, ok := f.cmdline[pid]
	return value, ok
}
func (f fakeProc) Cwd(pid int) (string, bool) { value, ok := f.cwd[pid]; return value, ok }
func (f fakeProc) Exe(pid int) (string, bool) { value, ok := f.exe[pid]; return value, ok }

func fakeStat(pid int, ticks string) string {
	return fmt.Sprintf("%d (jaxos) S %s %s", pid, strings.Repeat("0 ", 18), ticks)
}

func TestParsePaneSnapshotAndProcStat(t *testing.T) {
	panes := ParsePaneSnapshot("%1 123 agent\nbad\n%2 0 x\n")
	if len(panes) != 1 || panes[0].PaneID != "%1" || panes[0].PanePID != 123 {
		t.Fatalf("unexpected panes %+v", panes)
	}
	stat := ParseProcStat(fakeStat(42, "999"))
	if stat == nil || stat.Pid != 42 || stat.StartTicks != "999" {
		t.Fatalf("unexpected stat %+v", stat)
	}
}

func workerFixture(t *testing.T) (root, repo, manifest, launcher string) {
	t.Helper()
	root = t.TempDir()
	repo = filepath.Join(root, "repo")
	manifest = filepath.Join(root, "manifest.json")
	launcher = filepath.Join(root, "bin", "jaxos")
	alias := filepath.Join(root, "bin", "jaxflow")
	writeFile(t, manifest, "{}")
	writeFile(t, launcher, "#!/bin/sh\n")
	if err := os.Chmod(launcher, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(launcher, alias); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(repo, ".keep"), "")
	return root, repo, manifest, launcher
}

func TestInspectWorkersLauncherMatch(t *testing.T) {
	_, repo, manifest, launcher := workerFixture(t)
	start := time.Now().Add(-2 * time.Minute)
	proc := fakeProc{
		stats:    map[int]string{100: fakeStat(100, "777")},
		children: map[int][]int{},
		cmdline:  map[int][]string{100: {launcher, "flow", "--run-worker", manifest}},
		cwd:      map[int]string{100: repo},
		exe:      map[int]string{100: launcher},
	}
	target := WorkerTarget{
		Destination: "proj", RunID: "111111111111",
		StartEventID: intPtr64(5), StartTs: startTS(start),
		Session: strPtrW("agent"), ManifestPath: strPtrW(manifest), Repo: strPtrW(repo),
	}
	observations := InspectWorkers(context.Background(), []WorkerTarget{target}, WorkerDeps{
		Tmux: func(context.Context) (string, error) { return "%1 100 agent\n", nil },
		Proc: proc, Now: time.Now, LauncherPath: launcher,
		Cache: map[string]lastGoodEntry{},
	})
	observation := observations[WorkerKey(target)]
	if observation.Status != "observed" || observation.Pid == nil || *observation.Pid != 100 {
		t.Fatalf("unexpected observation %+v", observation)
	}
}

func TestInspectWorkersGraceWindowAndCap(t *testing.T) {
	_, repo, manifest, launcher := workerFixture(t)
	now := time.Now()
	recent := now.Add(-30 * time.Second).UTC().Format("2006-01-02T15:04:05.000Z")
	target := WorkerTarget{
		Destination: "proj", RunID: "111111111111", StartEventID: intPtr64(5),
		StartTs: &recent, Session: strPtrW("agent"), ManifestPath: strPtrW(manifest), Repo: strPtrW(repo),
	}
	observations := InspectWorkers(context.Background(), []WorkerTarget{target}, WorkerDeps{
		Tmux: func(context.Context) (string, error) { return "", nil },
		Proc: fakeProc{}, Now: time.Now, LauncherPath: launcher, Cache: map[string]lastGoodEntry{},
	})
	if observations[WorkerKey(target)].Status != "awaiting-confirmation" {
		t.Fatalf("expected awaiting-confirmation, got %+v", observations[WorkerKey(target)])
	}
	many := make([]WorkerTarget, 13)
	for i := range many {
		many[i] = target
		many[i].RunID = fmt.Sprintf("%012d", i)
	}
	manyObservations := InspectWorkers(context.Background(), many, WorkerDeps{
		Tmux: func(context.Context) (string, error) { return "", nil },
		Proc: fakeProc{}, Now: time.Now, LauncherPath: launcher, Cache: map[string]lastGoodEntry{},
	})
	if manyObservations[WorkerKey(many[12])].Status != "not-checked" {
		t.Fatalf("13th target must be not-checked")
	}
}

func TestInspectWorkersLastGoodAfterDisappearance(t *testing.T) {
	_, repo, manifest, launcher := workerFixture(t)
	old := time.Now().Add(-10 * time.Minute).UTC().Format("2006-01-02T15:04:05.000Z")
	target := WorkerTarget{
		Destination: "proj", RunID: "111111111111", StartEventID: intPtr64(5),
		StartTs: &old, Session: strPtrW("agent"), ManifestPath: strPtrW(manifest), Repo: strPtrW(repo),
	}
	cache := map[string]lastGoodEntry{WorkerKey(target): {At: time.Now().UnixMilli(), ObservedAt: "2026-12-03T11:00:00.000Z"}}
	observations := InspectWorkers(context.Background(), []WorkerTarget{target}, WorkerDeps{
		Tmux: func(context.Context) (string, error) { return "", nil },
		Proc: fakeProc{}, Now: time.Now, LauncherPath: launcher, Cache: cache,
	})
	if observations[WorkerKey(target)].LastGoodAt == nil {
		t.Fatalf("expected last-good observation")
	}
}

type slowTrackingProc struct {
	delay    time.Duration
	inFlight *int32
	peak     *int32
	release  <-chan struct{}
}

func (p slowTrackingProc) track() {
	if p.inFlight != nil && p.peak != nil {
		cur := atomic.AddInt32(p.inFlight, 1)
		for {
			prev := atomic.LoadInt32(p.peak)
			if cur <= prev || atomic.CompareAndSwapInt32(p.peak, prev, cur) {
				break
			}
		}
		defer atomic.AddInt32(p.inFlight, -1)
	}
	if p.release != nil {
		<-p.release
		return
	}
	time.Sleep(p.delay)
}

func (p slowTrackingProc) Stat(pid int) (string, bool) {
	p.track()
	return fakeStat(pid, "777"), true
}
func (p slowTrackingProc) Children(int) ([]int, bool) { p.track(); return nil, true }
func (p slowTrackingProc) Cmdline(int) ([]string, bool) {
	p.track()
	return []string{"/bin/other"}, true
}
func (p slowTrackingProc) Cwd(int) (string, bool) { p.track(); return "", false }
func (p slowTrackingProc) Exe(int) (string, bool) { p.track(); return "", false }

func TestInspectWorkersEnforcesBudgetConcurrencyAndTimeouts(t *testing.T) {
	_, repo, manifest, launcher := workerFixture(t)
	start := time.Now().Add(-2 * time.Minute)

	// 1. Concurrency limit 4 across 12 concurrent worker targets.
	var inFlight, peak int32
	targets := make([]WorkerTarget, 12)
	var tmuxLines strings.Builder
	for i := range targets {
		sess := fmt.Sprintf("agent-%d", i)
		targets[i] = WorkerTarget{
			Destination: "proj", RunID: fmt.Sprintf("%012d", i),
			StartEventID: intPtr64(int64(i + 1)), StartTs: startTS(start),
			Session: &sess, ManifestPath: strPtrW(manifest), Repo: strPtrW(repo),
		}
		fmt.Fprintf(&tmuxLines, "%%%d %d %s\n", i+1, 100+i, sess)
	}
	budget := NewInspectionBudget(4, 2*time.Second, time.Now)
	_ = InspectWorkers(context.Background(), targets, WorkerDeps{
		Tmux:           func(context.Context) (string, error) { return tmuxLines.String(), nil },
		Proc:           slowTrackingProc{delay: 15 * time.Millisecond, inFlight: &inFlight, peak: &peak},
		Now:            time.Now,
		Budget:         budget,
		PerReadTimeout: 200 * time.Millisecond,
		WorkerTimeout:  2 * time.Second,
		LauncherPath:   launcher,
		Cache:          map[string]lastGoodEntry{},
	})
	if gotPeak := atomic.LoadInt32(&peak); gotPeak > 4 || gotPeak < 2 {
		t.Fatalf("expected budget-throttled peak concurrency in [2,4], got %d", gotPeak)
	}

	// 2. Per-op timeout returns promptly and keeps the budget slot until settled.
	release := make(chan struct{})
	slotBudget := NewInspectionBudget(1, time.Second, time.Now)
	t0 := time.Now()
	obs := InspectWorkers(context.Background(), targets[:1], WorkerDeps{
		Tmux:           func(context.Context) (string, error) { return "%1 100 agent-0\n", nil },
		Proc:           slowTrackingProc{release: release},
		Now:            time.Now,
		Budget:         slotBudget,
		PerReadTimeout: 25 * time.Millisecond,
		WorkerTimeout:  500 * time.Millisecond,
		LauncherPath:   launcher,
		Cache:          map[string]lastGoodEntry{},
	})
	if time.Since(t0) > 200*time.Millisecond {
		close(release)
		t.Fatalf("per-read timeout not enforced: elapsed=%v", time.Since(t0))
	}
	if obs[WorkerKey(targets[0])].Warning != "observation-timeout" {
		close(release)
		t.Fatalf("expected observation-timeout, got %+v", obs[WorkerKey(targets[0])])
	}
	// Slot must still be held while the timed-out proc call is blocked.
	if _, err := slotBudget.Run(time.Now().Add(15*time.Millisecond), 15*time.Millisecond, func() (any, error) {
		return "ok", nil
	}); !IsBudgetError(err) {
		close(release)
		t.Fatalf("expected timed-out worker op to retain its slot, got %v", err)
	}
	close(release)
	slotBudget.Settled(context.Background())

	// 3. Shared deadline exhaustion fails tmux snapshot cleanly via budget.
	expiredBudget := NewInspectionBudget(4, 0, time.Now)
	obsExpired := InspectWorkers(context.Background(), targets[:1], WorkerDeps{
		Tmux:         func(context.Context) (string, error) { return "%1 100 agent-0\n", nil },
		Proc:         fakeProc{},
		Now:          time.Now,
		Budget:       expiredBudget,
		LauncherPath: launcher,
		Cache:        map[string]lastGoodEntry{},
	})
	if obsExpired[WorkerKey(targets[0])].Warning != "tmux-unavailable" {
		t.Fatalf("expected tmux-unavailable on expired shared budget, got %+v", obsExpired[WorkerKey(targets[0])])
	}
}

func intPtr64(value int64) *int64  { return &value }
func strPtrW(value string) *string { return &value }
func startTS(value time.Time) *string {
	formatted := value.UTC().Format("2006-01-02T15:04:05.000Z")
	return &formatted
}

func TestMatchWrapperLayouts(t *testing.T) {
	_, repo, manifest, launcher := workerFixture(t)
	alias := filepath.Join(filepath.Dir(launcher), "jaxflow")
	canonical := func(path string) (string, error) { return defaultRealpath(path) }
	manifestCanonical, err := canonical(manifest)
	if err != nil {
		t.Fatal(err)
	}
	repoCanonical, err := canonical(repo)
	if err != nil {
		t.Fatal(err)
	}
	launcherCanonical, err := canonical(launcher)
	if err != nil {
		t.Fatal(err)
	}
	identity := wrapperIdentity{
		manifestCanonical: manifestCanonical,
		repoCanonical:     repoCanonical,
		launcherCanonical: launcherCanonical,
	}
	newProc := func(argv []string, exe, cwd string) fakeProc {
		return fakeProc{
			stats:    map[int]string{100: fakeStat(100, "777")},
			children: map[int][]int{},
			cmdline:  map[int][]string{100: argv},
			cwd:      map[int]string{100: cwd},
			exe:      map[int]string{100: exe},
		}
	}
	match := func(t *testing.T, proc fakeProc) *procIdentity {
		t.Helper()
		got, err := matchWrapper(100, identity, proc, canonical, nil, time.Second)
		if err != nil {
			t.Fatalf("matchWrapper: %v", err)
		}
		return got
	}
	valid := []struct {
		name string
		argv []string
		exe  string
	}{
		{"jaxos subcommand", []string{launcher, "flow", "--run-worker", manifest}, launcher},
		{"jaxflow alias", []string{alias, "--run-worker", manifest}, launcher},
		{"jaxflow alias proc exe resolves", []string{alias, "--run-worker", manifest}, alias},
		{"jaxos via lookpath", []string{launcher, "flow", "--run-worker", manifest}, launcher},
	}
	for _, tc := range valid {
		t.Run("match/"+tc.name, func(t *testing.T) {
			if got := match(t, newProc(tc.argv, tc.exe, repo)); got == nil {
				t.Fatalf("expected match for %v", tc.argv)
			}
		})
	}

	initAlias := filepath.Join(filepath.Dir(launcher), "jax-init")
	if err := os.Symlink(launcher, initAlias); err != nil {
		t.Fatal(err)
	}
	hookAlias := filepath.Join(filepath.Dir(launcher), "jaxflow-hook")
	if err := os.Symlink(launcher, hookAlias); err != nil {
		t.Fatal(err)
	}
	otherExe := filepath.Join(filepath.Dir(launcher), "other")
	writeFile(t, otherExe, "#!/bin/sh\n")
	if err := os.Chmod(otherExe, 0o755); err != nil {
		t.Fatal(err)
	}
	rejected := []struct {
		name string
		argv []string
		exe  string
		cwd  string
	}{
		{"jaxos without flow", []string{launcher, "--run-worker", manifest}, launcher, repo},
		{"jaxflow with flow", []string{alias, "flow", "--run-worker", manifest}, launcher, repo},
		{"reserved init 3-arg", []string{initAlias, "--run-worker", manifest}, launcher, repo},
		{"reserved init 4-arg", []string{initAlias, "flow", "--run-worker", manifest}, launcher, repo},
		{"reserved hook 3-arg", []string{hookAlias, "--run-worker", manifest}, launcher, repo},
		{"reserved hook 4-arg", []string{hookAlias, "flow", "--run-worker", manifest}, launcher, repo},
		{"wrong manifest", []string{launcher, "flow", "--run-worker", filepath.Join(filepath.Dir(manifest), "other.json")}, launcher, repo},
		{"wrong cwd", []string{launcher, "flow", "--run-worker", manifest}, launcher, filepath.Dir(repo)},
		{"mismatched proc exe", []string{launcher, "flow", "--run-worker", manifest}, otherExe, repo},
		{"legacy python", []string{"python3", filepath.Join(repo, "scripts", "jaxflow.py"), "--run-worker", manifest}, launcher, repo},
	}
	writeFile(t, filepath.Join(filepath.Dir(manifest), "other.json"), "{}")
	for _, tc := range rejected {
		t.Run("reject/"+tc.name, func(t *testing.T) {
			if got := match(t, newProc(tc.argv, tc.exe, tc.cwd)); got != nil {
				t.Fatalf("expected rejection for %v", tc.argv)
			}
		})
	}
}
