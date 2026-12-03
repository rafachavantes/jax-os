package host

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

type runnerCall struct {
	Name string
	Args []string
	Dir  string
	Spec Command
}

type fakeRunner struct {
	mu      sync.Mutex
	calls   []runnerCall
	respond func(cmd Command) (CommandResult, error)
}

func (f *fakeRunner) Run(_ context.Context, cmd Command) (CommandResult, error) {
	f.mu.Lock()
	f.calls = append(f.calls, runnerCall{Name: cmd.Name, Args: append([]string(nil), cmd.Args...), Dir: cmd.Dir, Spec: cmd})
	f.mu.Unlock()
	if f.respond == nil {
		return CommandResult{}, nil
	}
	return f.respond(cmd)
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeStatus(t *testing.T, dir, content string) {
	t.Helper()
	writeFile(t, filepath.Join(dir, ".jax-os", "status.md"), content)
}

func statusText(extra string) string {
	return "---\nproject: Demo\nstage: build\nbuilder: claude\ntmux: demo-build\nflag: main\nupdated: 2026-12-03T10:00:00-03:00\n" +
		extra + "---\n\n## Now\nFirst line.\nSecond line.\n\n## Residuals\n- one\n* two\n"
}

func TestExecRunnerCapAndTimeout(t *testing.T) {
	runner := ExecRunner{}
	result, err := runner.Run(context.Background(), Command{Name: "sh", Args: []string{"-c", "printf hello"}, Timeout: time.Second, MaxBytes: 64})
	if err != nil || result.Stdout != "hello" {
		t.Fatalf("result = %+v, err = %v", result, err)
	}
	_, err = runner.Run(context.Background(), Command{Name: "sh", Args: []string{"-c", "head -c 200 /dev/zero"}, Timeout: time.Second, MaxBytes: 16})
	if !errors.Is(err, ErrOutputCapExceeded) {
		t.Fatalf("cap err = %v", err)
	}
	_, err = runner.Run(context.Background(), Command{Name: "sh", Args: []string{"-c", "sleep 2"}, Timeout: 50 * time.Millisecond})
	if !errors.Is(err, ErrTimeout) {
		t.Fatalf("timeout err = %v", err)
	}
	result, err = runner.Run(context.Background(), Command{Name: "sh", Args: []string{"-c", "printf $LC_ALL"}, LocaleC: true, MaxBytes: 64})
	if err != nil || result.Stdout != "C" {
		t.Fatalf("locale = %+v, %v", result, err)
	}
}

func TestParseStatusMd(t *testing.T) {
	raw := "---\nproject: Demo\nstage: build\ngate: blocked\nbuilder: codex\nbranch: feat/x\n" +
		"tmux: demo-build\nflag: main client\nupdated: 2026-12-03T10:00:00Z\narchived: true\n---\n\n## Now\nHello\nworld.\n\n## Residuals\n- a risk\n* another\n"
	fields, ok := ParseStatusMd(raw)
	if !ok {
		t.Fatal("parse failed")
	}
	if fields.Name != "Demo" || fields.Stage != StageBuild || fields.Gate == nil || *fields.Gate != GateBlocked ||
		fields.LegacyGateField || fields.Builder != "codex" || fields.Branch != "feat/x" ||
		fields.Tmux != "demo-build" || fields.Flag != "main client" || !fields.Archived {
		t.Fatalf("fields = %+v", fields)
	}
	if fields.Now != "Hello world." {
		t.Fatalf("now = %q", fields.Now)
	}
	if len(fields.Residuals) != 2 || fields.Residuals[0] != "a risk" || fields.Residuals[1] != "another" {
		t.Fatalf("residuals = %v", fields.Residuals)
	}

	legacy, ok := ParseStatusMd("---\nstage: spec\nstate: awaiting-approval\n---\n")
	if !ok || legacy.Gate == nil || *legacy.Gate != GateAwaitingApproval || !legacy.LegacyGateField {
		t.Fatalf("legacy = %+v", legacy)
	}
	typo, ok := ParseStatusMd("---\nstage: spec\ngate: nope\n---\n")
	if !ok || typo.Gate != nil || typo.LegacyGateField {
		t.Fatalf("typo = %+v", typo)
	}
	if _, ok := ParseStatusMd("---\nproject: X\n---\n"); ok {
		t.Fatal("missing stage must be rejected")
	}
}

func TestScanProjectsDepthAndFields(t *testing.T) {
	root := t.TempDir()
	writeStatus(t, filepath.Join(root, "alpha"), statusText(""))
	writeStatus(t, filepath.Join(root, "parent", "child"), "---\nproject: Child\nstage: review\ntmux: child-tmux\nflag: nested\nupdated: 2026-12-03T12:00:00Z\n---\n")
	writeStatus(t, filepath.Join(root, "parent", "node_modules", "dep"), statusText(""))
	writeStatus(t, filepath.Join(root, "parent", ".local", "hidden"), statusText(""))
	writeStatus(t, filepath.Join(root, "parent", ".jax-os", "hidden"), statusText(""))

	scan, err := ScanProjects(root)
	if err != nil {
		t.Fatal(err)
	}
	if len(scan.Projects) != 2 || scan.Skipped != 0 {
		t.Fatalf("scan = %+v", scan)
	}
	alpha := findProject(t, scan.Projects, "alpha")
	if alpha.Path != "" {
		t.Fatalf("depth-1 path = %q", alpha.Path)
	}
	if alpha.Tmux != "demo-build" || alpha.Flag != "main" || alpha.Now != "First line. Second line." || len(alpha.Residuals) != 2 {
		t.Fatalf("alpha = %+v", alpha)
	}
	child := findProject(t, scan.Projects, "child")
	if child.Path != "parent/child" || child.Tmux != "child-tmux" || child.Flag != "nested" {
		t.Fatalf("child = %+v", child)
	}
	if scan.ReposRoot != root {
		t.Fatalf("reposRoot = %q", scan.ReposRoot)
	}
}

func findProject(t *testing.T, projects []Project, dir string) Project {
	t.Helper()
	for _, p := range projects {
		if p.Dir == dir {
			return p
		}
	}
	t.Fatalf("project %q not found in %+v", dir, projects)
	return Project{}
}

func TestScanProjectsSkipsLinkedWorktrees(t *testing.T) {
	root := t.TempDir()
	common := filepath.Join(root, "repo", ".git")
	adminRelative := filepath.Join(common, "worktrees", "linked")
	adminAbsolute := filepath.Join(common, "worktrees", "abs")
	for _, dir := range []string{adminRelative, adminAbsolute} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeFile(t, filepath.Join(dir, "commondir"), "../..\n")
	}
	writeFile(t, filepath.Join(root, "linked", ".git"), "gitdir: ../repo/.git/worktrees/linked\n")
	writeFile(t, filepath.Join(root, "linked", ".jax-os", "status.md"), statusText(""))
	writeFile(t, filepath.Join(root, "abs", ".git"), "gitdir: "+adminAbsolute+"\n")
	writeFile(t, filepath.Join(root, "abs", ".jax-os", "status.md"), statusText(""))

	scan, err := ScanProjects(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range scan.Projects {
		if p.Dir == "linked" || p.Dir == "abs" {
			t.Fatalf("linked worktree surfaced: %+v", scan.Projects)
		}
	}
}

func TestScanProjectsSymlinkEscapeIsSkipped(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "status.md"), statusText(""))
	project := filepath.Join(root, "escape")
	if err := os.MkdirAll(filepath.Join(project, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "status.md"), filepath.Join(project, ".jax-os", "status.md")); err != nil {
		t.Fatal(err)
	}
	scan, err := ScanProjects(root)
	if err != nil {
		t.Fatal(err)
	}
	if len(scan.Projects) != 0 || scan.Skipped != 1 {
		t.Fatalf("scan = %+v", scan)
	}
}

func TestScanProjectsBasenameCollisionFailsClosed(t *testing.T) {
	root := t.TempDir()
	writeStatus(t, filepath.Join(root, "gamma"), statusText(""))
	writeStatus(t, filepath.Join(root, "parent", "gamma"), statusText(""))
	scan, err := ScanProjects(root)
	if err != nil {
		t.Fatal(err)
	}
	if len(scan.Projects) != 0 || scan.Skipped != 2 {
		t.Fatalf("scan = %+v", scan)
	}
}

func TestSortProjectsMixedOffsets(t *testing.T) {
	projects := []Project{
		{Dir: "bad", Updated: "not-a-date"},
		{Dir: "old", Updated: "2026-12-03T10:00:00-03:00"},
		{Dir: "new", Updated: "2026-12-03T12:00:00Z"},
		{Dir: "zzz", Updated: ""},
	}
	sortProjects(projects)
	order := make([]string, len(projects))
	for i, p := range projects {
		order[i] = p.Dir
	}
	if strings.Join(order, ",") != "old,new,bad,zzz" {
		t.Fatalf("order = %v", order)
	}
}

func TestScanProjectsFIFODoesNotBlock(t *testing.T) {
	root := t.TempDir()

	fifoGitDir := filepath.Join(root, "fifo-git")
	if err := os.MkdirAll(fifoGitDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(filepath.Join(fifoGitDir, ".git"), 0o600); err != nil {
		t.Fatal(err)
	}
	writeStatus(t, fifoGitDir, statusText(""))

	fifoStatusDir := filepath.Join(root, "fifo-status", ".jax-os")
	if err := os.MkdirAll(fifoStatusDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(filepath.Join(fifoStatusDir, "status.md"), 0o600); err != nil {
		t.Fatal(err)
	}

	type result struct {
		scan ProjectScan
		err  error
	}
	done := make(chan result, 1)
	go func() {
		scan, err := ScanProjects(root)
		done <- result{scan: scan, err: err}
	}()

	select {
	case res := <-done:
		if res.err != nil {
			t.Fatal(res.err)
		}
		if len(res.scan.Projects) != 1 || res.scan.Projects[0].Dir != "fifo-git" || res.scan.Skipped != 1 {
			t.Fatalf("scan = %+v", res.scan)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("ScanProjects stalled on FIFO")
	}
}
