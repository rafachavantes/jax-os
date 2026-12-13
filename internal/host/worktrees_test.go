package host

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func strPtr(s string) *string { return &s }

func ledgerRow(id int64, runID, target, startedAt string, finishedAt *string) WorktreeLedgerRow {
	payload, _ := json.Marshal(map[string]any{"target": target})
	payloadStr := string(payload)
	row := WorktreeLedgerRow{ID: id, RunID: runID, StartedPayload: &payloadStr, StartedAt: startedAt, FinishedAt: finishedAt}
	if finishedAt != nil {
		row.FinishedPayload = strPtr(`{"ok":true}`)
	}
	return row
}

func TestParseWorktreePorcelain(t *testing.T) {
	raw := "worktree /repos/control\nHEAD abc\nbranch refs/heads/main\n\n" +
		"worktree /repos/wt\nHEAD def\nbranch refs/heads/feat/x\n\n" +
		"worktree /repos/detached\nHEAD 123\ndetached\n"
	entries := ParseWorktreePorcelain(raw)
	if len(entries) != 3 {
		t.Fatalf("entries = %+v", entries)
	}
	if entries[0].Path != "/repos/control" || entries[0].Branch != "main" || entries[0].Detached {
		t.Fatalf("control = %+v", entries[0])
	}
	if entries[1].Branch != "feat/x" || entries[2].Branch != "" || !entries[2].Detached {
		t.Fatalf("entries = %+v", entries)
	}
}

func TestRetainedBuildsThreshold(t *testing.T) {
	now := time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC)
	entries := []WorktreeEntry{
		{Path: "/repos/control", Branch: "main"},
		{Path: "/repos/a", Branch: "feat/a"},
		{Path: "/repos/b", Branch: "feat/b"},
		{Path: "/repos/c", Branch: "feat/c"},
		{Path: "/repos/d", Branch: "feat/d"},
	}
	finished6 := now.Add(-time.Duration(6.9 * 24 * float64(time.Hour))).Format(time.RFC3339Nano)
	finished7 := now.Add(-7 * 24 * time.Hour).Format(time.RFC3339Nano)
	rows := []WorktreeLedgerRow{
		ledgerRow(1, "run-a", "feat/a", "2026-12-01T00:00:00Z", &finished6),
		ledgerRow(2, "run-b", "feat/b", "2026-12-01T00:00:00Z", &finished7),
		ledgerRow(3, "run-c", "feat/c", "2026-12-01T00:00:00Z", nil),
		ledgerRow(4, "run-main", "main", "2026-12-01T00:00:00Z", &finished7),
	}
	retained := retainedBuilds(entries, rows, "/repos/control", now)
	if len(retained) != 1 || retained[0].row.RunID != "run-b" {
		t.Fatalf("retained = %+v", retained)
	}
	count, oldest := countAndOldest(retained)
	if count != 1 || oldest != 7 {
		t.Fatalf("count/oldest = %d/%d", count, oldest)
	}
}

func TestRetainedBuildsSkipsBadPayloadAndUsesLatest(t *testing.T) {
	now := time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC)
	entries := []WorktreeEntry{{Path: "/repos/control", Branch: "main"}, {Path: "/repos/wt", Branch: "feat/a"}}
	finished := now.Add(-8 * 24 * time.Hour).Format(time.RFC3339Nano)
	badPayload := "{not json"
	finishedOld := now.Add(-9 * 24 * time.Hour).Format(time.RFC3339Nano)
	rows := []WorktreeLedgerRow{
		{ID: 1, RunID: "bad", StartedPayload: nil, StartedAt: "2026-12-01T00:00:00Z", FinishedAt: &finished},
		{ID: 2, RunID: "bad2", StartedPayload: &badPayload, StartedAt: "2026-12-01T00:00:00Z", FinishedAt: &finished},
		ledgerRow(3, "old", "feat/a", "2026-12-01T00:00:00Z", &finishedOld),
		ledgerRow(4, "latest", "feat/a", "2026-12-02T00:00:00Z", &finished),
	}
	retained := retainedBuilds(entries, rows, "/repos/control", now)
	if len(retained) != 1 || retained[0].row.RunID != "latest" {
		t.Fatalf("retained = %+v", retained)
	}
}

func TestCollectWorktreesErrorIsolationAndSessions(t *testing.T) {
	now := time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC)
	finished := now.Add(-8 * 24 * time.Hour).Format(time.RFC3339Nano)
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		if cmd.Args[1] == "/repos/bad" {
			return CommandResult{}, errors.New("git failed")
		}
		return CommandResult{Stdout: "worktree /repos/good\nbranch refs/heads/main\nworktree /repos/good-a\nbranch refs/heads/feat/a\nworktree /repos/good-b\nbranch refs/heads/feat/b\n"}, nil
	}}
	projects := []Project{{Dir: "good"}, {Dir: "bad"}}
	ledgerFn := func(project string) ([]WorktreeLedgerRow, error) {
		if project == "bad" {
			t.Fatal("ledger must not run for a failed probe")
		}
		return []WorktreeLedgerRow{
			ledgerRow(1, "run-1", "feat/a", "2026-12-01T00:00:00Z", &finished),
			ledgerRow(2, "run-2", "feat/b", "2026-12-01T00:00:00Z", &finished),
		}, nil
	}
	sessionsFn := func(project string) (map[string]*string, error) {
		return map[string]*string{"run-1": strPtr("ses-1"), "run-2": nil}, nil
	}
	out, err := CollectWorktrees(context.Background(), runner, "/repos", projects, ledgerFn, sessionsFn, now)
	if err != nil {
		t.Fatal(err)
	}
	if out["bad"].OK || out["bad"].Error != "git failed" {
		t.Fatalf("bad = %+v", out["bad"])
	}
	good := out["good"]
	if !good.OK || good.Count == nil || *good.Count != 2 || good.OldestAgeDays == nil || *good.OldestAgeDays != 8 {
		t.Fatalf("good = %+v", good)
	}
	if good.Sessions == nil || len(*good.Sessions) != 2 ||
		(*good.Sessions)[0].Session == nil || *(*good.Sessions)[0].Session != "ses-1" || (*good.Sessions)[0].Count != 1 ||
		(*good.Sessions)[1].Session != nil || (*good.Sessions)[1].Count != 1 {
		t.Fatalf("sessions = %+v", good.Sessions)
	}
}

func TestWorktreeResultWireShape(t *testing.T) {
	zero := 0
	empty := make([]RetainedWorktreeSession, 0)
	payload, err := json.Marshal(WorktreeResult{OK: true, Count: &zero, OldestAgeDays: &zero, Sessions: &empty})
	if err != nil {
		t.Fatal(err)
	}
	if string(payload) != `{"ok":true,"count":0,"oldestAgeDays":0,"sessions":[]}` {
		t.Fatalf("ok shape = %s", payload)
	}
	payload, err = json.Marshal(WorktreeResult{OK: false, Error: "boom"})
	if err != nil {
		t.Fatal(err)
	}
	if string(payload) != `{"ok":false,"error":"boom"}` {
		t.Fatalf("error shape = %s", payload)
	}
}

func TestCollectWorktreesSkipsConfirmedNonGitDirectProject(t *testing.T) {
	reposRoot := t.TempDir()
	const directPolicy = "## Deploy policy\n\n**Preset: `direct`**\n"
	writeFile(t, filepath.Join(reposRoot, "direct-nogit", "AGENTS.md"), directPolicy)
	writeFile(t, filepath.Join(reposRoot, "direct-corrupt", "AGENTS.md"), directPolicy)
	writeFile(t, filepath.Join(reposRoot, "direct-corrupt", ".git"), "not a gitdir\n")
	writeFile(t, filepath.Join(reposRoot, "parent-git", "nested-direct", "AGENTS.md"), directPolicy)
	if err := os.MkdirAll(filepath.Join(reposRoot, "parent-git", ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	var callMu sync.Mutex
	calls := map[string]int{}
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		path := cmd.Args[1]
		callMu.Lock()
		calls[path]++
		callMu.Unlock()
		if strings.Contains(path, "direct-corrupt") {
			return CommandResult{}, errors.New("fatal: not a git repository")
		}
		return CommandResult{Stdout: "worktree " + filepath.Join(reposRoot, "parent-git") + "\nbranch refs/heads/main\n"}, nil
	}}
	ledgerCalls := map[string]int{}
	sessionsCalls := map[string]int{}
	ledgerFn := func(project string) ([]WorktreeLedgerRow, error) {
		ledgerCalls[project]++
		return nil, nil
	}
	sessionsFn := func(project string) (map[string]*string, error) {
		sessionsCalls[project]++
		return map[string]*string{}, nil
	}
	projects := []Project{
		{Dir: "direct-nogit"},
		{Dir: "direct-corrupt"},
		{Dir: "nested-direct", Path: "parent-git/nested-direct"},
	}
	now := time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC)
	out, err := CollectWorktrees(context.Background(), runner, reposRoot, projects, ledgerFn, sessionsFn, now)
	if err != nil {
		t.Fatal(err)
	}
	direct := out["direct-nogit"]
	if !direct.OK || direct.Count == nil || *direct.Count != 0 || direct.OldestAgeDays == nil || *direct.OldestAgeDays != 0 ||
		direct.Sessions == nil || len(*direct.Sessions) != 0 {
		t.Fatalf("direct-nogit = %+v", direct)
	}
	if calls[filepath.Join(reposRoot, "direct-nogit")] != 0 {
		t.Fatal("git must not run for a confirmed non-git direct project")
	}
	if ledgerCalls["direct-nogit"] != 0 || sessionsCalls["direct-nogit"] != 0 {
		t.Fatal("ledger/sessions must not run for a confirmed non-git direct project")
	}
	if out["direct-corrupt"].OK {
		t.Fatal("corrupt .git project must still run the git probe and fail")
	}
	nested := out["nested-direct"]
	if !nested.OK || calls[filepath.Join(reposRoot, "parent-git", "nested-direct")] == 0 {
		t.Fatalf("nested-direct = %+v (calls=%v)", nested, calls)
	}
}

func TestCollectWorktreesSkipsDirectProjectUnderSymlinkedRoot(t *testing.T) {
	realRoot := t.TempDir()
	const directPolicy = "## Deploy policy\n\n**Preset: `direct`**\n"
	writeFile(t, filepath.Join(realRoot, "direct-nogit", "AGENTS.md"), directPolicy)
	linkedRoot := filepath.Join(t.TempDir(), "repos")
	if err := os.Symlink(realRoot, linkedRoot); err != nil {
		t.Fatal(err)
	}
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		t.Fatalf("git must not run, got %v", cmd.Args)
		return CommandResult{}, nil
	}}
	out, err := CollectWorktrees(context.Background(), runner, linkedRoot,
		[]Project{{Dir: "direct-nogit"}},
		func(string) ([]WorktreeLedgerRow, error) { return nil, nil },
		func(string) (map[string]*string, error) { return map[string]*string{}, nil },
		time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if !out["direct-nogit"].OK || out["direct-nogit"].Count == nil || *out["direct-nogit"].Count != 0 {
		t.Fatalf("result = %+v", out["direct-nogit"])
	}
}
