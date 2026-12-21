package flow

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestPruneExpiredCheckpointsReleasesLock(t *testing.T) {
	h := newCheckpointHarness(t)
	old := h.e.Now()
	h.e.Now = func() time.Time { return old.Add(-15 * 24 * time.Hour) }
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.e.Now = func() time.Time { return old }

	// The run is still unfinished: the guard skips pruning but must release the claim.
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", false, "")
	if err := PruneExpiredCheckpoints(h.e, h.repo, 14*24*time.Hour); err != nil {
		t.Fatalf("prune: %v", err)
	}
	if len(h.refs("aaaaaaaaaaaa")) != 1 {
		t.Fatal("active run checkpoint was pruned")
	}
	claim, err := worktreeClaim(h.repo, h.worktree)
	if err != nil {
		t.Fatalf("claim after active-run skip = %v", err)
	}
	_ = claim.Close()

	insertEvent(t, h.dbPath, "aaaaaaaaaaaa", h.project, "builder", "run-finished", map[string]any{"result": "failure"})
	if err := PruneExpiredCheckpoints(h.e, h.repo, 14*24*time.Hour); err != nil {
		t.Fatalf("prune: %v", err)
	}
	if len(h.refs("aaaaaaaaaaaa")) != 0 {
		t.Fatalf("expired refs survived: %v", h.refs("aaaaaaaaaaaa"))
	}
	claim, err = worktreeClaim(h.repo, h.worktree)
	if err != nil {
		t.Fatalf("claim after pruning = %v", err)
	}
	_ = claim.Close()
}

func seedCheckpointRef(t *testing.T, repo, rootID string, seq int, branch, runID string) string {
	t.Helper()
	head := gitCmd(t, repo, "rev-parse", "HEAD")
	tree := gitCmd(t, repo, "rev-parse", "HEAD^{tree}")
	message := fmt.Sprintf("jaxos checkpoint %d (pre)\n\nJaxos-Checkpoint-Version: 1\n"+
		"Jaxos-Root-Run-Id: %s\nJaxos-Run-Id: %s\nJaxos-Stage: pre\nJaxos-Branch: %s\n"+
		"Jaxos-Base-Sha: %s\nJaxos-Head-Sha: %s\n", seq, rootID, runID, branch, head, head)
	cmd := exec.Command("git", "-c", "commit.gpgsign=false", "commit-tree", tree, "-p", head, "-m", message)
	cmd.Dir = repo
	cmd.Env = append(os.Environ(),
		"GIT_AUTHOR_NAME=jaxos", "GIT_AUTHOR_EMAIL=jaxos@local",
		"GIT_COMMITTER_NAME=jaxos", "GIT_COMMITTER_EMAIL=jaxos@local")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("commit-tree: %v", err)
	}
	sha := strings.TrimSpace(string(out))
	gitCmd(t, repo, "update-ref", fmt.Sprintf("refs/jaxos/checkpoints/%s/%d", rootID, seq), sha)
	return sha
}

func checkpointRefNames(t *testing.T, repo string) []string {
	t.Helper()
	out, _ := runGitQuiet(repo, "for-each-ref", "--format=%(refname)", checkpointRefPrefix)
	if out == "" {
		return nil
	}
	return strings.Split(out, "\n")
}

func TestBuildAndResumeCheckpointHooks(t *testing.T) {
	t.Run("fresh dispatch captures pre and rollback prunes", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.runIDs = []string{"aaaaaaaaaaaa"}
		planPath := h.writeFile("plan.md", "# Plan\n\nDo it.\n", 0o600)
		runID, err := DispatchBuild(h.e, BuildArgs{
			Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
		})
		if err != nil {
			t.Fatalf("dispatch: %v", err)
		}
		ref := "refs/jaxos/checkpoints/" + runID + "/1"
		if out, ok := runGitQuiet(h.repo, "rev-parse", "--verify", ref); !ok || len(out) != 40 {
			t.Fatalf("pre checkpoint %s missing", ref)
		}
		message := gitCmd(t, h.repo, "log", "-1", "--format=%B", ref)
		if !strings.Contains(message, "Jaxos-Stage: pre") || !strings.Contains(message, "Jaxos-Run-Id: "+runID) {
			t.Fatalf("message = %q", message)
		}

		h2 := newDispatchHarness(t)
		h2.runIDs = []string{"bbbbbbbbbbbb"}
		planPath2 := h2.writeFile("plan.md", "# Plan\n\nDo it.\n", 0o600)
		realRun := h2.e.Run
		h2.e.Run = func(argv []string, cwd string) RunResult {
			if len(argv) > 1 && argv[0] == "tmux" && argv[1] == "new-session" {
				return RunResult{Code: 1}
			}
			return realRun(argv, cwd)
		}
		if _, err := DispatchBuild(h2.e, BuildArgs{
			Plan: planPath2, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
		}); err == nil {
			t.Fatal("failing dispatch accepted")
		}
		if refs := checkpointRefNames(t, h2.repo); len(refs) != 0 {
			t.Fatalf("dispatch rollback left refs: %v", refs)
		}
	})

	t.Run("resume captures under root and prunes only its own ref on failure", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.runIDs = []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
		planPath := h.writeFile("plan.md", "# Plan\n\nDo it.\n", 0o600)
		if _, err := DispatchBuild(h.e, BuildArgs{
			Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
		}); err != nil {
			t.Fatalf("fresh dispatch: %v", err)
		}
		manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", "aaaaaaaaaaaa", "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		worktree := strValue(manifest, "worktree")
		state, err := CaptureWorkState(h.e, worktree, planPath)
		if err != nil {
			t.Fatalf("capture work state: %v", err)
		}
		checkpoint := ResumeCheckpoint{
			Version: 1, RunID: "aaaaaaaaaaaa", RootBuildRunID: "aaaaaaaaaaaa",
			Repo: h.repo, Worktree: worktree, Branch: "feat/p1",
			Base: strValue(manifest, "base_sha"), Outcome: "failure",
			PlanRevision: state.PlanSHA256, WorkState: state,
		}
		raw, _ := json.Marshal(checkpoint)
		checkpointDir := filepath.Join(h.repo, ".local", "runs", "aaaaaaaaaaaa")
		if err := os.MkdirAll(checkpointDir, 0o700); err != nil {
			t.Fatal(err)
		}
		checkpointFile := filepath.Join(checkpointDir, "resume-checkpoint.json")
		if err := os.WriteFile(checkpointFile, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		h.insertEvent("aaaaaaaaaaaa", "control", "builder", "run-finished", map[string]any{
			"contract_status": "ok", "result": "failure",
		})
		h.insertEvent("aaaaaaaaaaaa", "control", "builder", "run-started", map[string]any{
			"kind": "build", "runtime": "opencode-builder", "requested_profile": "default",
			"repo": h.repo, "target": "feat/p1", "root_build_run_id": "aaaaaaaaaaaa",
			"session": "jax-control-builder-aaaaaaaaaaaa",
		})

		resumed, err := DispatchBuild(h.e, BuildArgs{Resume: "aaaaaaaaaaaa"})
		if err != nil {
			t.Fatalf("resume: %v", err)
		}
		if resumed != "bbbbbbbbbbbb" {
			t.Fatalf("resumed run = %q", resumed)
		}
		ref2 := "refs/jaxos/checkpoints/aaaaaaaaaaaa/2"
		message := gitCmd(t, h.repo, "log", "-1", "--format=%B", ref2)
		if !strings.Contains(message, "Jaxos-Stage: pre") || !strings.Contains(message, "Jaxos-Run-Id: bbbbbbbbbbbb") {
			t.Fatalf("resume checkpoint message = %q", message)
		}
		if refs := checkpointRefNames(t, h.repo); len(refs) != 2 {
			t.Fatalf("refs = %v", refs)
		}

		realRun := h.e.Run
		h.e.Run = func(argv []string, cwd string) RunResult {
			if len(argv) > 1 && argv[0] == "tmux" && argv[1] == "new-session" {
				return RunResult{Code: 1}
			}
			return realRun(argv, cwd)
		}
		if _, err := DispatchBuild(h.e, BuildArgs{Resume: "aaaaaaaaaaaa"}); err == nil {
			t.Fatal("failing resume accepted")
		}
		refs := checkpointRefNames(t, h.repo)
		if len(refs) != 2 {
			t.Fatalf("failed resume pruned the wrong refs: %v", refs)
		}
	})
}

func TestWorkerPostAndRefusalCheckpointHooks(t *testing.T) {
	h := newCheckpointHarness(t)
	manifest := map[string]any{
		"run_id": "aaaaaaaaaaaa", "root_build_run_id": "aaaaaaaaaaaa",
		"repo": h.repo, "worktree": h.worktree, "target": h.branch,
		"base_sha": h.baseSHA, "no_callback": true,
	}
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "post one\n")
	captureCheckpointBestEffort(h.e, manifest, h.repo, h.worktree, false)
	h.write("tracked.txt", "post two\n")
	captureCheckpointBestEffort(h.e, manifest, h.repo, h.worktree, true)

	ctx := &workerSignalContext{
		e: h.e, manifest: manifest, role: "builder", kind: "build", outcome: "failure",
		phase: "p1", runID: "aaaaaaaaaaaa", project: h.project, spoolRepo: h.repo,
		logPath:  filepath.Join(h.repo, ".local", "runs", "aaaaaaaaaaaa", "child.log"),
		worktree: h.worktree, baseSHA: h.baseSHA, persist: true, claimHeld: true,
	}
	handleWorkerSignal(h.e, ctx, "terminated", "")
	ctx.claimHeld = false
	handleWorkerSignal(h.e, ctx, "terminated", "")

	refs := h.refs("aaaaaaaaaaaa")
	if len(refs) != 5 {
		t.Fatalf("refs = %v", refs)
	}
	var stages []string
	for _, ref := range refs {
		stages = append(stages, h.git("log", "-1", "--format=%(trailers:key=Jaxos-Stage,valueonly,separator= )", ref))
	}
	want := []string{"pre", "post", "post", "post", "post"}
	for i := range want {
		if stages[i] != want[i] {
			t.Fatalf("stages = %v", stages)
		}
	}

	if code := refuseBuilderRun(h.e, "boom", manifest, h.repo, h.worktree, h.branch); code != REFUSED {
		t.Fatalf("refuse code = %d", code)
	}
	if refs := h.refs("aaaaaaaaaaaa"); len(refs) != 0 {
		t.Fatalf("refusal left refs: %v", refs)
	}
}

func TestMergeAndCancelCheckpointPruning(t *testing.T) {
	t.Run("local merge", func(t *testing.T) {
		repo, e, _ := makeRepo(t)
		sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
		seedCheckpointRef(t, repo, "aaaaaaaaaaaa", 1, "feat", "bbbbbbbbbbbb")
		seedCheckpointRef(t, repo, "cccccccccccc", 1, "other", "dddddddddddd")
		if code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true")); err != nil || code != 0 {
			t.Fatalf("merge = %d %v", code, err)
		}
		refs := checkpointRefNames(t, repo)
		if len(refs) != 1 || !strings.Contains(refs[0], "cccccccccccc") {
			t.Fatalf("refs = %v", refs)
		}
		// A resumed merge (branch already deleted) must prune again.
		seedCheckpointRef(t, repo, "eeeeeeeeeeee", 1, "feat", "bbbbbbbbbbbb")
		if code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true")); err != nil || code != 0 {
			t.Fatalf("resumed merge = %d %v", code, err)
		}
		refs = checkpointRefNames(t, repo)
		if len(refs) != 1 || !strings.Contains(refs[0], "cccccccccccc") {
			t.Fatalf("resumed merge refs = %v", refs)
		}
	})

	t.Run("pr merge feature and release", func(t *testing.T) {
		repo, e, sha := setupPRRepo(t, "single-branch-pr")
		project := "proj"
		e.DBPath = makeLedger(t)
		insertEvent(t, e.DBPath, "ffffffffffff", project, "lead", "pr-opened", map[string]any{
			"repo": "owner/repo", "branch": "feat", "sha": sha, "base": "main",
			"pr_number": float64(5), "pr_url": "https://github.com/owner/repo/pull/5", "kind": "feature",
		})
		worktree := filepath.Join(e.AllowlistRoot, project+"-feat")
		gitCmd(t, repo, "worktree", "add", worktree, "feat")
		seedCheckpointRef(t, repo, "aaaaaaaaaaaa", 1, "feat", "bbbbbbbbbbbb")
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
		e.Get = func(string) (int, map[string]any, error) { return 0, nil, errors.New("no hub") }
		e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": true}, nil
		}
		if code, err := RunMerge(e, mergeArgs(repo, "feat", sha, "true")); err != nil || code != 0 {
			t.Fatalf("pr merge = %d %v", code, err)
		}
		if refs := checkpointRefNames(t, repo); len(refs) != 0 {
			t.Fatalf("pr feature refs = %v", refs)
		}

		releaseRepo, releaseEnv, releaseSHA := setupPRRepo(t, "dual-branch-pr")
		releaseProject := "proj"
		releaseEnv.DBPath = makeLedger(t)
		releaseBranch := "release/2026-01-01-staging-promotion"
		gitCmd(t, releaseRepo, "update-ref", "refs/remotes/origin/main", "HEAD")
		insertEvent(t, releaseEnv.DBPath, "ffffffffffff", releaseProject, "lead", "pr-opened", map[string]any{
			"repo": "owner/repo", "branch": releaseBranch, "sha": releaseSHA, "base": "prod",
			"pr_number": float64(6), "pr_url": "https://github.com/owner/repo/pull/6", "kind": "release",
		})
		seedCheckpointRef(t, releaseRepo, "aaaaaaaaaaaa", 1, releaseBranch, "bbbbbbbbbbbb")
		seedCheckpointRef(t, releaseRepo, "cccccccccccc", 1, "other", "dddddddddddd")
		releaseMock := &ghMock{
			view: map[string]any{
				"number": float64(6), "url": "u", "state": "OPEN", "headRefOid": releaseSHA,
				"headRefName": releaseBranch, "baseRefName": "prod", "mergeable": "MERGEABLE",
			},
			viewAfterMerge: map[string]any{
				"number": float64(6), "url": "u", "state": "MERGED", "headRefOid": releaseSHA,
				"headRefName": releaseBranch, "baseRefName": "prod", "mergeable": "UNKNOWN",
				"mergeCommit": map[string]any{"oid": strings.Repeat("8", 40)},
			},
		}
		realReleaseRun := releaseEnv.Run
		releaseEnv.Run = func(argv []string, cwd string) RunResult {
			if result, ok := releaseMock.run(releaseEnv, argv, cwd); ok {
				return result
			}
			if len(argv) > 1 && argv[0] == "git" && argv[1] == "fetch" {
				return RunResult{}
			}
			return realReleaseRun(argv, cwd)
		}
		releaseEnv.Get = func(string) (int, map[string]any, error) { return 0, nil, errors.New("no hub") }
		releaseEnv.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": true}, nil
		}
		args := MergeArgs{Branch: releaseBranch, SHA: releaseSHA, Phase: "Release", Checks: "true", Target: "prod", From: "claude"}
		if code, err := RunMerge(releaseEnv, args); err != nil || code != 0 {
			t.Fatalf("release merge = %d %v", code, err)
		}
		refs := checkpointRefNames(t, releaseRepo)
		if len(refs) != 1 || !strings.Contains(refs[0], "cccccccccccc") {
			t.Fatalf("release refs = %v", refs)
		}
	})

	t.Run("cancel worker finalized", func(t *testing.T) {
		repo, e, _ := makeRepo(t)
		e.DBPath = makeLedger(t)
		runID := "aaaaaaaaaaaa"
		insertEvent(t, e.DBPath, runID, "proj", "builder", "run-started", map[string]any{
			"repo": repo, "target": "feat/x", "root_build_run_id": runID, "session": "", "caller": "claude",
		})
		seedCheckpointRef(t, repo, runID, 1, "feat/x", runID)
		seedCheckpointRef(t, repo, runID, 2, "feat/x", runID)
		e.Sleep = func(time.Duration) {
			insertEvent(t, e.DBPath, runID, "proj", "builder", "run-finished", map[string]any{"result": "failure"})
		}
		text, err := RunCancel(e, runID)
		if err != nil || !strings.HasPrefix(text, "finalized by worker") {
			t.Fatalf("cancel = %q %v", text, err)
		}
		if refs := checkpointRefNames(t, repo); len(refs) != 0 {
			t.Fatalf("cancel refs = %v", refs)
		}
	})

	t.Run("cancel 409 race", func(t *testing.T) {
		repo, e, _ := makeRepo(t)
		e.DBPath = makeLedger(t)
		runID := "bbbbbbbbbbbb"
		insertEvent(t, e.DBPath, runID, "proj", "builder", "run-started", map[string]any{
			"repo": repo, "target": "feat/y", "root_build_run_id": runID, "session": "", "caller": "claude",
		})
		seedCheckpointRef(t, repo, runID, 1, "feat/y", runID)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 409, map[string]any{"ok": false}, nil
		}
		if _, err := RunCancel(e, runID); !isRefusalCode(err, "already-finished") {
			t.Fatalf("cancel race err = %v", err)
		}
		if refs := checkpointRefNames(t, repo); len(refs) != 0 {
			t.Fatalf("cancel race refs = %v", refs)
		}
	})
}

func TestCheckpointLegacyBranchActiveRunGuard(t *testing.T) {
	h := newCheckpointHarness(t)
	old := h.e.Now()
	h.e.Now = func() time.Time { return old.Add(-15 * 24 * time.Hour) }
	_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.e.Now = func() time.Time { return old }

	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	// Unfinished sibling attempt recorded with legacy "branch" instead of "target".
	insertEvent(t, h.dbPath, "bbbbbbbbbbbb", h.project, "builder", "run-started", map[string]any{
		"repo": h.repo, "branch": h.branch, "session": "",
		"root_build_run_id": "bbbbbbbbbbbb", "kind": "build",
	})

	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-run-active") {
		t.Fatalf("restore err = %v, want checkpoint-run-active", err)
	}
	if err := PruneExpiredCheckpoints(h.e, h.repo, 14*24*time.Hour); err != nil {
		t.Fatalf("prune: %v", err)
	}
	if len(h.refs("aaaaaaaaaaaa")) != 1 {
		t.Fatalf("expired ref was pruned despite active legacy-branch sibling: %v", h.refs("aaaaaaaaaaaa"))
	}
}
