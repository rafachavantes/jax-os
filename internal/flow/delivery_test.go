package flow

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"testing"

	_ "modernc.org/sqlite"

	"github.com/rafachavantes/jax-os/internal/core"
)

func gitCmd(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GIT_CONFIG_NOSYSTEM=1", "GIT_AUTHOR_NAME=Test", "GIT_AUTHOR_EMAIL=t@example.invalid", "GIT_COMMITTER_NAME=Test", "GIT_COMMITTER_EMAIL=t@example.invalid")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func makeRepo(t *testing.T) (string, *Env, *[]map[string]any) {
	t.Helper()
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "proj")
	if err := os.MkdirAll(repo, 0o755); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "init", "-b", "main")
	gitCmd(t, repo, "config", "user.name", "Test")
	gitCmd(t, repo, "config", "user.email", "t@example.invalid")
	if err := os.WriteFile(filepath.Join(repo, ".gitignore"), []byte(".local/\n.jax-os/\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "tracked.txt"), []byte("one\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "add", ".")
	gitCmd(t, repo, "commit", "-m", "init")
	if err := os.MkdirAll(filepath.Join(repo, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, ".jax-os", "status.md"), []byte("---\nproject: proj\nstage: spec\nbuilder: claude\nbranch: main\nupdated: 2026-01-01T00:00:00-03:00\n---\n\n## Now\nstart\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var posted []map[string]any
	e.Cwd = func() (string, error) { return repo, nil }
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	e.Get = func(string) (int, map[string]any, error) {
		return 0, nil, errors.New("no hub")
	}
	e.DBPath = filepath.Join(repo, ".jax-os", "jaxos.db")
	return repo, e, &posted
}

func addFeatureCommit(t *testing.T, repo, branch, filename, content, message string) string {
	t.Helper()
	if err := os.WriteFile(filepath.Join(repo, filename), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "checkout", "-b", branch)
	gitCmd(t, repo, "add", filename)
	gitCmd(t, repo, "commit", "-m", message)
	sha := gitCmd(t, repo, "rev-parse", "HEAD")
	gitCmd(t, repo, "checkout", "main")
	return sha
}

func recordPostedEvent(t *testing.T, dbPath string, event map[string]any) {
	t.Helper()
	runID, _ := event["run_id"].(string)
	project, _ := event["project"].(string)
	role, _ := event["role"].(string)
	eventType, _ := event["type"].(string)
	payload, _ := event["payload"].(map[string]any)
	insertEvent(t, dbPath, runID, project, role, eventType, payload)
}

func mergeArgs(repo, branch, sha, checks string) MergeArgs {
	return MergeArgs{Branch: branch, SHA: sha, Phase: "Feature work", Checks: checks, Target: "main", From: "claude"}
}

func TestLocalMergeNoFFAndStatus(t *testing.T) {
	repo, e, posted := makeRepo(t)
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
	if err != nil || code != 0 {
		t.Fatalf("merge = %d %v", code, err)
	}
	subject := gitCmd(t, repo, "log", "-1", "--format=%s", "main")
	if subject != "feat: Feature work (merge feat)" {
		t.Fatalf("subject = %q", subject)
	}
	parents := strings.Fields(gitCmd(t, repo, "log", "-1", "--format=%P", "main"))
	if len(parents) != 2 {
		t.Fatalf("parents = %v", parents)
	}
	if len(*posted) != 1 {
		t.Fatalf("posted %d events", len(*posted))
	}
	payload := (*posted)[0]["payload"].(map[string]any)
	if payload["merge_sha"] == "" || payload["approved_by"] != "owner" || (*posted)[0]["type"] != "merge-approved" {
		t.Fatalf("payload = %#v", payload)
	}
	status, _ := os.ReadFile(filepath.Join(repo, ".jax-os", "status.md"))
	if !strings.Contains(string(status), "stage: ship") {
		t.Fatalf("status:\n%s", status)
	}
}

func TestLocalMergeSquashAndResume(t *testing.T) {
	repo, e, posted := makeRepo(t)
	if err := os.WriteFile(filepath.Join(repo, "AGENTS.md"), []byte("**Preset: `single-branch`** — trunk\n\n- Delivery target: `main`\n- Merge method: `squash`\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
	if err != nil || code != 0 {
		t.Fatalf("merge = %d %v", code, err)
	}
	message := gitCmd(t, repo, "log", "-1", "--format=%B", "main")
	if !strings.Contains(message, "Jaxflow-Squash-Source: "+sha) {
		t.Fatalf("message = %q", message)
	}
	parents := strings.Fields(gitCmd(t, repo, "log", "-1", "--format=%P", "main"))
	if len(parents) != 1 {
		t.Fatalf("squash parents = %v", parents)
	}
	before := gitCmd(t, repo, "rev-parse", "main")
	code, err = RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
	if err != nil || code != 0 {
		t.Fatalf("resume = %d %v", code, err)
	}
	if after := gitCmd(t, repo, "rev-parse", "main"); after != before {
		t.Fatal("resume created a second delivery")
	}
	if len(*posted) != 2 {
		t.Fatalf("posted %d events", len(*posted))
	}
}

func TestLocalMergeDirtiedTreeAborts(t *testing.T) {
	repo, e, _ := makeRepo(t)
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	before := gitCmd(t, repo, "rev-parse", "main")
	_, err := RunMerge(e, mergeArgs(repo, "feat", sha, "echo changed >> tracked.txt"))
	if err == nil {
		t.Fatal("dirty checks accepted")
	}
	if r, _ := asRefusal(err); r.Code != "checks-dirtied-tree" {
		t.Fatalf("code = %s", r.Code)
	}
	if after := gitCmd(t, repo, "rev-parse", "main"); after != before {
		t.Fatal("merge commit survived a dirty-check abort")
	}
}

func TestMergeRefusesPhaseExceedingHubCapBeforeMutations(t *testing.T) {
	t.Run("local", func(t *testing.T) {
		repo, e, posted := makeRepo(t)
		sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
		before := gitCmd(t, repo, "rev-parse", "main")
		pushes := 0
		realRun := e.Run
		e.Run = func(argv []string, cwd string) RunResult {
			if len(argv) > 1 && argv[0] == "git" && argv[1] == "push" {
				pushes++
			}
			return realRun(argv, cwd)
		}
		for _, phase := range []string{strings.Repeat("a", 65), strings.Repeat("🦊", 32) + "a"} {
			args := mergeArgs(repo, "feat", sha, "true")
			args.Phase = phase
			_, err := RunMerge(e, args)
			r, ok := asRefusal(err)
			if !ok || r.Code != "phase-invalid" {
				t.Fatalf("phase len=%d err = %#v, want phase-invalid", core.UTF16Len(phase), err)
			}
		}
		if after := gitCmd(t, repo, "rev-parse", "main"); after != before {
			t.Fatal("local merge committed despite over-cap phase")
		}
		if pushes != 0 || len(*posted) != 0 {
			t.Fatalf("mutations occurred: pushes=%d posted=%d", pushes, len(*posted))
		}
	})

	t.Run("pr", func(t *testing.T) {
		repo, e, sha := setupPRRepo(t, "single-branch-pr")
		e.DBPath = makeLedger(t)
		mock := &ghMock{
			view: map[string]any{
				"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
				"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
			},
		}
		realRun := e.Run
		ghCalls := 0
		pushes := 0
		e.Run = func(argv []string, cwd string) RunResult {
			if len(argv) > 0 && argv[0] == "gh" {
				ghCalls++
			}
			if len(argv) > 1 && argv[0] == "git" && argv[1] == "push" {
				pushes++
			}
			if result, ok := mock.run(e, argv, cwd); ok {
				return result
			}
			return realRun(argv, cwd)
		}
		posted := 0
		e.Post = func(url string, payload any) (int, map[string]any, error) {
			posted++
			return 200, map[string]any{"ok": true}, nil
		}
		args := mergeArgs(repo, "feat", sha, "true")
		args.Phase = strings.Repeat("a", 65)
		_, err := RunMerge(e, args)
		r, ok := asRefusal(err)
		if !ok || r.Code != "phase-invalid" {
			t.Fatalf("err = %#v, want phase-invalid", err)
		}
		if mock.merged || ghCalls != 0 || pushes != 0 || posted != 0 {
			t.Fatalf("mutations occurred: merged=%v ghCalls=%d pushes=%d posted=%d", mock.merged, ghCalls, pushes, posted)
		}
	})
}

func TestLocalMergeChecksReuse(t *testing.T) {
	repo, e, posted := makeRepo(t)
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	project := "proj"
	e.DBPath = makeLedger(t)
	reviewID := "dddddddddddd"
	builderID := "bbbbbbbbbbbb"
	worktree := filepath.Join(e.AllowlistRoot, project+"-feat")
	gitCmd(t, repo, "worktree", "add", worktree, "feat")

	reports := filepath.Join(worktree, ".local", "reports")
	if err := os.MkdirAll(reports, 0o755); err != nil {
		t.Fatal(err)
	}
	testsBody := "COMMAND: exit 7\nEXIT: 0\n"
	if err := os.WriteFile(filepath.Join(reports, builderID+".tests.txt"), []byte(testsBody), 0o600); err != nil {
		t.Fatal(err)
	}
	writeManifest(t, repo, reviewID, map[string]any{
		"kind": "diff", "builder_run_id": builderID, "verify": map[string]any{"head_sha": sha},
	})
	insertEvent(t, e.DBPath, reviewID, project, "reviewer", "run-started", map[string]any{
		"kind": "diff", "target": "feat", "repo": repo, "session": "s",
	})
	insertEvent(t, e.DBPath, builderID, project, "builder", "run-started", map[string]any{
		"target": "feat", "repo": repo, "verify": "exit 7", "session": "s",
	})
	insertEvent(t, e.DBPath, builderID, project, "builder", "run-finished", map[string]any{
		"contract_status": "ok", "result": "success",
	})
	code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "exit 7"))
	if err != nil || code != 0 {
		t.Fatalf("merge = %d %v", code, err)
	}
	if len(*posted) != 1 {
		t.Fatalf("posted %d merge-approved events", len(*posted))
	}
}

func TestCopyRunReportsFailClosed(t *testing.T) {
	e, _, _ := testEnv(t)
	worktree := filepath.Join(e.AllowlistRoot, "wt")
	repo := filepath.Join(e.AllowlistRoot, "repo")
	for _, dir := range []string{worktree, repo, filepath.Join(worktree, ".local", "reports"), filepath.Join(repo, ".local", "reports")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	name := "aaaaaaaaaaaa.md"
	if err := os.WriteFile(filepath.Join(repo, ".local", "reports", name), []byte("different"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(worktree, ".local", "reports", name), []byte("source"), 0o600); err != nil {
		t.Fatal(err)
	}
	if failed, _ := copyRunReports(e, worktree, repo); !failed {
		t.Fatal("mismatched existing report did not fail")
	}

	// Symlinked report.
	other := filepath.Join(worktree, "target.md")
	if err := os.WriteFile(other, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(other, filepath.Join(worktree, ".local", "reports", "bbbbbbbbbbbb.md")); err != nil {
		t.Fatal(err)
	}
	if failed, _ := copyRunReports(e, worktree, repo); !failed {
		t.Fatal("symlinked report did not fail")
	}

	// Hardlinked report (two names).
	hard := filepath.Join(worktree, ".local", "reports", "cccccccccccc.md")
	if err := os.WriteFile(hard, []byte("h"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(hard, filepath.Join(worktree, "hardlink")); err != nil {
		t.Fatal(err)
	}
	if failed, _ := copyRunReports(e, worktree, repo); !failed {
		t.Fatal("hardlinked report did not fail")
	}
}

func TestPRBodyFileGuardBeforeAnyGitHubMutation(t *testing.T) {
	repo, e, posted := makeRepo(t)
	if err := os.WriteFile(filepath.Join(repo, "AGENTS.md"), []byte("**Preset: `single-branch-pr`** — PR flow\n\n- Delivery target: `main`\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	e.ReadSettings = func() (core.GeneralSettings, error) {
		s := core.GeneralSettings{}
		s.Integrations.Github = true
		return s, nil
	}
	outside := filepath.Join(t.TempDir(), "body.md")
	if err := os.WriteFile(outside, []byte("body"), 0o644); err != nil {
		t.Fatal(err)
	}
	linked := filepath.Join(e.AllowlistRoot, "body-link.md")
	if err := os.Symlink(outside, linked); err != nil {
		t.Fatal(err)
	}
	calls := 0
	realRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 0 && (argv[0] == "gh" || (argv[0] == "git" && len(argv) > 1 && argv[1] == "push")) {
			calls++
		}
		return realRun(argv, cwd)
	}
	_, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", BodyFile: linked, From: "claude"})
	if err == nil {
		t.Fatal("outside body file accepted")
	}
	if r, _ := asRefusal(err); r.Code != "path-outside-allowlist" {
		t.Fatalf("code = %s", r.Code)
	}
	if calls != 0 {
		t.Fatalf("gh/push called %d times", calls)
	}
	secret := filepath.Join(e.AllowlistRoot, ".env")
	if err := os.WriteFile(secret, []byte("X=1"), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", BodyFile: secret, From: "claude"})
	if err == nil || func() bool { r, _ := asRefusal(err); return r.Code != "secret-detected" }() {
		t.Fatalf("secret body file = %v", err)
	}
	if len(*posted) != 0 {
		t.Fatal("event posted")
	}
}

type ghMock struct {
	view           map[string]any
	viewAfterMerge map[string]any
	merged         bool
	created        bool
	listNumbers    []int
	createURL      string
}

func (m *ghMock) run(e *Env, argv []string, cwd string) (RunResult, bool) {
	if len(argv) == 0 || argv[0] != "gh" {
		return RunResult{}, false
	}
	switch {
	case len(argv) >= 3 && argv[1] == "pr" && argv[2] == "view":
		view := m.view
		if m.merged && m.viewAfterMerge != nil {
			view = m.viewAfterMerge
		}
		raw, _ := json.Marshal(view)
		return RunResult{Stdout: string(raw)}, true
	case len(argv) >= 3 && argv[1] == "pr" && argv[2] == "list":
		numbers := m.listNumbers
		if m.created {
			numbers = []int{5}
		}
		var out []map[string]any
		for _, n := range numbers {
			out = append(out, map[string]any{"number": n})
		}
		raw, _ := json.Marshal(out)
		return RunResult{Stdout: string(raw)}, true
	case len(argv) >= 3 && argv[1] == "pr" && argv[2] == "create":
		m.created = true
		return RunResult{Stdout: m.createURL + "\n"}, true
	case len(argv) >= 3 && argv[1] == "pr" && argv[2] == "merge":
		m.merged = true
		return RunResult{}, true
	}
	return RunResult{}, false
}

func setupPRRepo(t *testing.T, preset string) (string, *Env, string) {
	t.Helper()
	repo, e, _ := makeRepo(t)
	policy := "**Preset: `" + preset + "`** — PR flow\n\n- Delivery target: `main`\n"
	if preset == "dual-branch-pr" {
		policy += "- Production target: `prod`\n"
	}
	if err := os.WriteFile(filepath.Join(repo, "AGENTS.md"), []byte(policy), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "remote", "add", "origin", "git@github.com:owner/repo.git")
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	e.ReadSettings = func() (core.GeneralSettings, error) {
		s := core.GeneralSettings{}
		s.Integrations.Github = true
		return s, nil
	}
	return repo, e, sha
}

func TestPROpenLedgerReconciliationAndNoOp(t *testing.T) {
	repo, e, sha := setupPRRepo(t, "single-branch-pr")
	e.DBPath = makeLedger(t)
	mock := &ghMock{
		view: map[string]any{
			"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
			"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
		},
		listNumbers: []int{5},
	}
	realRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && (argv[1] == "push" || argv[1] == "fetch") {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		event := payload.(map[string]any)
		posted = append(posted, event)
		recordPostedEvent(t, e.DBPath, event)
		return 200, map[string]any{"ok": true}, nil
	}
	if _, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"}); err != nil {
		t.Fatalf("first pr open = %v", err)
	}
	if len(posted) != 1 {
		t.Fatalf("posted %d", len(posted))
	}
	// The ledger now matches: a retry is a true no-op.
	if _, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"}); err != nil {
		t.Fatalf("no-op retry = %v", err)
	}
	if len(posted) != 1 {
		t.Fatalf("no-op re-posted: %d", len(posted))
	}
	status, _ := os.ReadFile(filepath.Join(repo, ".jax-os", "status.md"))
	if !strings.Contains(string(status), "awaiting-approval") {
		t.Fatalf("status:\n%s", status)
	}
}

func TestPROpenLedgerReconcilesStaleSHAWithoutPush(t *testing.T) {
	_, e, sha := setupPRRepo(t, "single-branch-pr")
	project := "proj"
	e.DBPath = makeLedger(t)
	oldSHA := strings.Repeat("a", 40)
	insertEvent(t, e.DBPath, "ffffffffffff", project, "lead", "pr-opened", map[string]any{
		"repo": "owner/repo", "branch": "feat", "sha": oldSHA, "base": "main",
		"pr_number": float64(5), "pr_url": "https://github.com/owner/repo/pull/5", "kind": "feature",
	})
	mock := &ghMock{view: map[string]any{
		"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
		"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
	}}
	realRun := e.Run
	pushed := false
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "push" {
			pushed = true
			return RunResult{}
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	if _, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"}); err != nil {
		t.Fatalf("reconciliation = %v", err)
	}
	if pushed {
		t.Fatal("reconciliation pushed")
	}
	if len(posted) != 1 {
		t.Fatalf("posted %d", len(posted))
	}
	if strValue(posted[0]["payload"].(map[string]any), "sha") != sha {
		t.Fatalf("posted payload = %#v", posted[0])
	}
}

func TestMergePRWithMissionAndRefusals(t *testing.T) {
	repo, e, sha := setupPRRepo(t, "single-branch-pr")
	project := "proj"
	e.DBPath = makeLedger(t)
	insertEvent(t, e.DBPath, "ffffffffffff", project, "lead", "pr-opened", map[string]any{
		"repo": "owner/repo", "branch": "feat", "sha": sha, "base": "main",
		"pr_number": float64(5), "pr_url": "https://github.com/owner/repo/pull/5", "kind": "feature",
	})
	worktree := filepath.Join(e.AllowlistRoot, project+"-feat")
	gitCmd(t, repo, "worktree", "add", worktree, "feat")
	mock := &ghMock{
		view: map[string]any{
			"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
			"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
		},
		viewAfterMerge: map[string]any{
			"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "MERGED",
			"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "UNKNOWN",
			"mergeCommit": map[string]any{"oid": strings.Repeat("9", 40)},
		},
	}
	realRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	e.Get = func(url string) (int, map[string]any, error) {
		if strings.HasSuffix(url, "/api/mission/current") {
			return 200, map[string]any{"ok": true, "data": map[string]any{"id": float64(9), "autonomous": true}}, nil
		}
		return 0, nil, errors.New("no hub")
	}
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
	if err != nil || code != 0 {
		t.Fatalf("merge = %d %v", code, err)
	}
	if len(posted) != 1 {
		t.Fatalf("posted %d", len(posted))
	}
	payload := posted[0]["payload"].(map[string]any)
	if payload["mission_id"] != int64(9) || payload["pr_number"] != 5 {
		t.Fatalf("payload = %#v", payload)
	}
	if audit, ok := payload["checks"].(map[string]any); !ok || audit["mode"] != "run" {
		t.Fatalf("checks = %#v", payload["checks"])
	}
}

func TestMergePRHeadMovedAndNotCompleted(t *testing.T) {
	repo, e, sha := setupPRRepo(t, "single-branch-pr")
	project := "proj"
	e.DBPath = makeLedger(t)
	insertEvent(t, e.DBPath, "ffffffffffff", project, "lead", "pr-opened", map[string]any{
		"repo": "owner/repo", "branch": "feat", "sha": sha, "base": "main",
		"pr_number": float64(5), "pr_url": "https://github.com/owner/repo/pull/5", "kind": "feature",
	})
	worktree := filepath.Join(e.AllowlistRoot, project+"-feat")
	gitCmd(t, repo, "worktree", "add", worktree, "feat")
	mock := &ghMock{view: map[string]any{
		"number": float64(5), "url": "u", "state": "OPEN", "headRefOid": strings.Repeat("8", 40),
		"headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
	}}
	realRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	if _, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true")); err == nil {
		t.Fatal("head moved accepted")
	} else if r, _ := asRefusal(err); r.Code != "pr-head-moved" {
		t.Fatalf("code = %s", r.Code)
	}

	mock.view["headRefOid"] = sha
	mock.merged = true
	mock.viewAfterMerge = map[string]any{
		"number": float64(5), "url": "u", "state": "OPEN", "headRefOid": sha,
		"headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
	}
	if _, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true")); err == nil {
		t.Fatal("unmerged success accepted")
	} else if r, _ := asRefusal(err); r.Code != "merge-not-completed" {
		t.Fatalf("code = %s", r.Code)
	}
}

func TestMergePRChecksCommittingChangeRefusedBeforeMerge(t *testing.T) {
	repo, e, sha := setupPRRepo(t, "single-branch-pr")
	project := "proj"
	e.DBPath = makeLedger(t)
	insertEvent(t, e.DBPath, "ffffffffffff", project, "lead", "pr-opened", map[string]any{
		"repo": "owner/repo", "branch": "feat", "sha": sha, "base": "main",
		"pr_number": float64(5), "pr_url": "https://github.com/owner/repo/pull/5", "kind": "feature",
	})
	worktree := filepath.Join(e.AllowlistRoot, project+"-feat")
	gitCmd(t, repo, "worktree", "add", worktree, "feat")
	mock := &ghMock{
		view: map[string]any{
			"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
			"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
		},
	}
	realRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	posted := 0
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted++
		return 200, map[string]any{"ok": true}, nil
	}

	checks := "echo sneaky >> tracked.txt && git add tracked.txt && git -c user.name=Test -c user.email=t@example.invalid commit -m sneaky"
	_, err := RunMerge(e, mergeArgs(repo, "feat", sha, checks))
	r, ok := asRefusal(err)
	if !ok || r.Code != "checks-dirtied-tree" {
		t.Fatalf("err = %#v, want checks-dirtied-tree", err)
	}
	if mock.merged {
		t.Fatal("gh pr merge was called after checks moved HEAD")
	}
	if posted != 0 {
		t.Fatalf("posted %d events after checks moved HEAD", posted)
	}
	// Verify the working tree is indeed clean at a new HEAD (the exact bypass scenario).
	if status := gitCmd(t, worktree, "status", "--porcelain", "--untracked-files=no"); status != "" {
		t.Fatalf("expected clean tree after commit, got %q", status)
	}
	if head := gitCmd(t, worktree, "rev-parse", "HEAD"); head == sha {
		t.Fatal("checks command did not advance HEAD as test intended")
	}
}

func TestLocalMergeChecksCommittingChangeRefused(t *testing.T) {
	repo, e, posted := makeRepo(t)
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	checks := "git -c user.name=Test -c user.email=t@example.invalid commit -m sneaky"
	_, err := RunMerge(e, mergeArgs(repo, "feat", sha, checks))
	r, ok := asRefusal(err)
	if !ok || r.Code != "checks-dirtied-tree" {
		t.Fatalf("err = %#v, want checks-dirtied-tree", err)
	}
	if len(*posted) != 0 {
		t.Fatalf("posted %d events after checks moved HEAD", len(*posted))
	}
}

func TestReleaseChecksSymlinkRefusedBeforeWorktreeAdd(t *testing.T) {
	repo, e, sha := setupPRRepo(t, "dual-branch-pr")
	project := "proj"
	e.DBPath = makeLedger(t)
	gitCmd(t, repo, "update-ref", "refs/remotes/origin/main", "HEAD")
	insertEvent(t, e.DBPath, "ffffffffffff", project, "lead", "pr-opened", map[string]any{
		"repo": "owner/repo", "branch": "release/2026-01-01-staging-promotion", "sha": sha, "base": "prod",
		"pr_number": float64(5), "pr_url": "https://github.com/owner/repo/pull/5", "kind": "release",
	})
	mock := &ghMock{view: map[string]any{
		"number": float64(5), "url": "u", "state": "OPEN", "headRefOid": sha,
		"headRefName": "release/2026-01-01-staging-promotion", "baseRefName": "prod", "mergeable": "MERGEABLE",
	}}
	realRun := e.Run
	worktreeAdds := 0
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 2 && argv[0] == "git" && argv[1] == "worktree" && argv[2] == "add" {
			worktreeAdds++
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	outside := t.TempDir()
	targetPath := filepath.Join(e.AllowlistRoot, project+"-release-checks-"+firstN(sha, 12))
	if err := os.Symlink(outside, targetPath); err != nil {
		t.Fatal(err)
	}
	args := MergeArgs{Branch: "release/2026-01-01-staging-promotion", SHA: sha, Phase: "Release", Checks: "true", Target: "prod", From: "claude"}
	if _, err := RunMerge(e, args); err == nil {
		t.Fatal("symlinked release checks path accepted")
	} else if r, _ := asRefusal(err); r.Code != "path-outside-allowlist" {
		t.Fatalf("code = %s", r.Code)
	}
	if worktreeAdds != 0 {
		t.Fatalf("git worktree add ran %d times", worktreeAdds)
	}
}

func TestPROpenFailedPostReconciledOnRetry(t *testing.T) {
	repo, e, sha := setupPRRepo(t, "single-branch-pr")
	project := "proj"
	e.DBPath = makeLedger(t)
	_ = project
	mock := &ghMock{createURL: "https://github.com/owner/repo/pull/5"}
	mock.view = map[string]any{
		"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
		"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
	}
	realRun := e.Run
	pushes := 0
	creates := 0
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			if len(argv) > 2 && argv[1] == "pr" && argv[2] == "create" {
				creates++
			}
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "push" {
			pushes++
			return RunResult{}
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	first := true
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		if first {
			first = false
			return 0, nil, errors.New("connection refused")
		}
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	if _, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"}); err == nil {
		t.Fatal("failed post accepted")
	}
	if pushes != 1 || creates != 1 {
		t.Fatalf("pushes=%d creates=%d", pushes, creates)
	}
	if _, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"}); err != nil {
		t.Fatalf("retry = %v", err)
	}
	if pushes != 1 || creates != 1 {
		t.Fatalf("retry mutated GitHub: pushes=%d creates=%d", pushes, creates)
	}
	if len(posted) != 1 {
		t.Fatalf("retry posted %d", len(posted))
	}
	status, _ := os.ReadFile(filepath.Join(repo, ".jax-os", "status.md"))
	if !strings.Contains(string(status), "awaiting-approval") {
		t.Fatalf("status not reconciled:\n%s", status)
	}
}

func TestReleaseCreatesPromotionPR(t *testing.T) {
	repo, e, _ := setupPRRepo(t, "dual-branch-pr")
	e.DBPath = makeLedger(t)
	gitCmd(t, repo, "update-ref", "refs/remotes/origin/main", "HEAD")
	snapshot := gitCmd(t, repo, "rev-parse", "HEAD")
	mock := &ghMock{createURL: "https://github.com/owner/repo/pull/7"}
	realRun := e.Run
	pushes := 0
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "push" {
			pushes++
			return RunResult{}
		}
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	result, err := RunRelease(e, ReleaseArgs{From: "claude"})
	if err != nil {
		t.Fatalf("release = %v", err)
	}
	if result["snapshot_sha"] != snapshot || !strings.HasPrefix(result["branch"].(string), "release/2026-12-04-staging-promotion") {
		t.Fatalf("result = %#v", result)
	}
	if pushes != 1 || len(posted) != 1 {
		t.Fatalf("pushes=%d posted=%d", pushes, len(posted))
	}
	payload := posted[0]["payload"].(map[string]any)
	if payload["kind"] != "release" || payload["snapshot_sha"] != snapshot || payload["base"] != "prod" {
		t.Fatalf("payload = %#v", payload)
	}
}

func setupPROpenPostEnv(t *testing.T) (*Env, string) {
	t.Helper()
	repo, e, sha := setupPRRepo(t, "single-branch-pr")
	e.DBPath = makeLedger(t)
	mock := &ghMock{
		createURL: "https://github.com/owner/repo/pull/5",
		view: map[string]any{
			"number": float64(5), "url": "https://github.com/owner/repo/pull/5", "state": "OPEN",
			"headRefOid": sha, "headRefName": "feat", "baseRefName": "main", "mergeable": "MERGEABLE",
		},
	}
	realRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if result, ok := mock.run(e, argv, cwd); ok {
			return result
		}
		if len(argv) > 1 && argv[0] == "git" && (argv[1] == "push" || argv[1] == "fetch") {
			return RunResult{}
		}
		return realRun(argv, cwd)
	}
	_ = repo
	return e, sha
}

func setupLocalMergePostEnv(t *testing.T) (*Env, string, string) {
	t.Helper()
	repo, e, _ := makeRepo(t)
	sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
	return e, repo, sha
}

func TestPROpenPostTransportFailureHintSanitized(t *testing.T) {
	cases := []struct {
		name       string
		eventsURL  string
		wantTarget string
		wantKind   string
		cause      error
		secrets    []string
	}{
		{
			"safe origin",
			"http://127.0.0.1:3100/api/workflow/events",
			"http://127.0.0.1:3100/api/workflow/events",
			"connection-refused",
			fmt.Errorf("dial failed token=%s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED),
			nil,
		},
		{
			"secret bearing url",
			"http://user:" + postFailureSecretPass + "@127.0.0.1:3100/" + postFailureSecretPath + "?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag,
			"http://127.0.0.1:3100/<redacted>",
			"timeout",
			fmt.Errorf("secret raw %s\ninjected-line: %w", postFailureSecretToken, context.DeadlineExceeded),
			[]string{postFailureSecretPass, postFailureSecretPath, postFailureSecretQuery, postFailureSecretFrag},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, sha := setupPROpenPostEnv(t)
			out, errb := captureStreams(e)
			e.EventsURL = tc.eventsURL
			postCalls := 0
			e.Post = func(string, any) (int, map[string]any, error) {
				postCalls++
				return 0, nil, tc.cause
			}
			_, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"})
			if err == nil {
				t.Fatal("PR open accepted a transport failure")
			}
			if postCalls != 1 {
				t.Fatalf("post calls = %d, want 1", postCalls)
			}
			assertTransportRefusal(t, e, out, errb, err, tc.wantTarget, tc.wantKind, tc.secrets...)
			wantRetry := "PR #5 (https://github.com/owner/repo/pull/5) is open on GitHub; re-run the same jaxflow pr open to resume\n"
			if out.String() != wantRetry {
				t.Fatalf("stdout = %q, want %q", out.String(), wantRetry)
			}
		})
	}
}

func TestPROpenPostResponseHandling(t *testing.T) {
	retryLine := "PR #5 (https://github.com/owner/repo/pull/5) is open on GitHub; re-run the same jaxflow pr open to resume\n"
	t.Run("409 counts as delivered", func(t *testing.T) {
		e, sha := setupPROpenPostEnv(t)
		out, errb := captureStreams(e)
		postCalls := 0
		e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 409, nil, nil
		}
		result, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"})
		if err != nil || result["url"] != "https://github.com/owner/repo/pull/5" {
			t.Fatalf("result = %v, err = %v", result, err)
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d", postCalls)
		}
		if strings.Contains(out.String(), "re-run the same jaxflow pr open") {
			t.Fatalf("stdout = %q", out.String())
		}
		if errb.String() != "" {
			t.Fatalf("stderr = %q", errb.String())
		}
	})
	t.Run("5xx retryable keeps rejection hint", func(t *testing.T) {
		e, sha := setupPROpenPostEnv(t)
		out, errb := captureStreams(e)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 503, map[string]any{"ok": false, "error": "upstream down"}, nil
		}
		_, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "hub-rejected: 503 upstream down" || refusal.Hint != "hint: 503 upstream down" {
			t.Fatalf("refusal = %#v", refusal)
		}
		if code := failRefusal(e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if out.String() != retryLine {
			t.Fatalf("stdout = %q", out.String())
		}
		if errb.String() != "hub-rejected: 503 upstream down\nhint: 503 upstream down\n" {
			t.Fatalf("stderr = %q", errb.String())
		}
	})
	t.Run("unsuccessful body not retried", func(t *testing.T) {
		e, sha := setupPROpenPostEnv(t)
		out, errb := captureStreams(e)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": false, "error": "bad payload"}, nil
		}
		_, err := RunPROpen(e, PROpenArgs{Branch: "feat", SHA: sha, Target: "main", Title: "T", From: "claude"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "hub-rejected: 200 bad payload" || refusal.Hint != "" {
			t.Fatalf("refusal = %#v", refusal)
		}
		if code := failRefusal(e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if out.String() != "" {
			t.Fatalf("stdout = %q", out.String())
		}
		if errb.String() != "hub-rejected: 200 bad payload\n" {
			t.Fatalf("stderr = %q", errb.String())
		}
	})
}

func TestMergeAuditPostTransportFailureHintSanitized(t *testing.T) {
	cases := []struct {
		name       string
		eventsURL  string
		wantTarget string
		wantKind   string
		cause      error
		secrets    []string
	}{
		{
			"safe origin",
			"http://127.0.0.1:3100/api/workflow/events",
			"http://127.0.0.1:3100/api/workflow/events",
			"connection-refused",
			fmt.Errorf("dial failed token=%s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED),
			nil,
		},
		{
			"secret bearing url",
			"http://user:" + postFailureSecretPass + "@127.0.0.1:3100/" + postFailureSecretPath + "?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag,
			"http://127.0.0.1:3100/<redacted>",
			"timeout",
			fmt.Errorf("secret raw %s\ninjected-line: %w", postFailureSecretToken, context.DeadlineExceeded),
			[]string{postFailureSecretPass, postFailureSecretPath, postFailureSecretQuery, postFailureSecretFrag},
		},
	}
	retryLine := regexp.MustCompile(`^merge commit [0-9a-f]{40} kept; re-run the same jaxflow merge to resume\n$`)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, repo, sha := setupLocalMergePostEnv(t)
			out, errb := captureStreams(e)
			e.EventsURL = tc.eventsURL
			postCalls := 0
			e.Post = func(string, any) (int, map[string]any, error) {
				postCalls++
				return 0, nil, tc.cause
			}
			_, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
			if err == nil {
				t.Fatal("merge accepted a transport failure")
			}
			if postCalls != 1 {
				t.Fatalf("post calls = %d, want 1", postCalls)
			}
			assertTransportRefusal(t, e, out, errb, err, tc.wantTarget, tc.wantKind, tc.secrets...)
			if !retryLine.MatchString(out.String()) {
				t.Fatalf("stdout = %q", out.String())
			}
		})
	}
}

func TestMergeAuditPostResponseHandling(t *testing.T) {
	retryLine := regexp.MustCompile(`^(PR #5 merged as [0-9a-f]{40}; re-run the same jaxflow merge to resume|merge commit [0-9a-f]{40} kept; re-run the same jaxflow merge to resume)\n$`)
	t.Run("409 counts as delivered", func(t *testing.T) {
		e, repo, sha := setupLocalMergePostEnv(t)
		out, errb := captureStreams(e)
		postCalls := 0
		e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 409, nil, nil
		}
		code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
		if err != nil || code != OK {
			t.Fatalf("merge = %d, %v", code, err)
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d", postCalls)
		}
		if !strings.Contains(out.String(), "merged ") || retryLine.MatchString(out.String()) {
			t.Fatalf("stdout = %q", out.String())
		}
		if errb.String() != "" {
			t.Fatalf("stderr = %q", errb.String())
		}
	})
	t.Run("5xx retryable keeps rejection hint", func(t *testing.T) {
		e, repo, sha := setupLocalMergePostEnv(t)
		out, errb := captureStreams(e)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 503, map[string]any{"ok": false, "error": "upstream down"}, nil
		}
		_, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "hub-rejected: 503 upstream down" || refusal.Hint != "hint: 503 upstream down" {
			t.Fatalf("refusal = %#v", refusal)
		}
		if code := failRefusal(e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if !retryLine.MatchString(out.String()) || !strings.HasPrefix(out.String(), "merge commit ") {
			t.Fatalf("stdout = %q", out.String())
		}
		if errb.String() != "hub-rejected: 503 upstream down\nhint: 503 upstream down\n" {
			t.Fatalf("stderr = %q", errb.String())
		}
	})
	t.Run("unsuccessful body not retried", func(t *testing.T) {
		e, repo, sha := setupLocalMergePostEnv(t)
		out, errb := captureStreams(e)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": false, "error": "bad payload"}, nil
		}
		_, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true"))
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "hub-rejected: 200 bad payload" || refusal.Hint != "" {
			t.Fatalf("refusal = %#v", refusal)
		}
		if code := failRefusal(e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if out.String() != "" {
			t.Fatalf("stdout = %q", out.String())
		}
		if errb.String() != "hub-rejected: 200 bad payload\n" {
			t.Fatalf("stderr = %q", errb.String())
		}
	})
}
