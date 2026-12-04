package executions

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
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
	return fmt.Sprintf("%d (python3) S %s %s", pid, strings.Repeat("0 ", 18), ticks)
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
	launcher = filepath.Join(root, "scripts", "jaxflow.py")
	writeFile(t, manifest, "{}")
	writeFile(t, launcher, "#!/usr/bin/env python3\n")
	writeFile(t, filepath.Join(repo, ".keep"), "")
	return root, repo, manifest, launcher
}

func TestInspectWorkersLauncherMatch(t *testing.T) {
	_, repo, manifest, launcher := workerFixture(t)
	interpreter := "/usr/bin/python3"
	start := time.Now().Add(-2 * time.Minute)
	proc := fakeProc{
		stats:    map[int]string{100: fakeStat(100, "777")},
		children: map[int][]int{},
		cmdline:  map[int][]string{100: {interpreter, launcher, "--run-worker", manifest}},
		cwd:      map[int]string{100: repo},
		exe:      map[int]string{100: interpreter},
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

func intPtr64(value int64) *int64  { return &value }
func strPtrW(value string) *string { return &value }
func startTS(value time.Time) *string {
	formatted := value.UTC().Format("2006-01-02T15:04:05.000Z")
	return &formatted
}
