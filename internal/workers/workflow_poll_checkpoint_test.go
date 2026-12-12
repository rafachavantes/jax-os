package workers

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func pollGit(t *testing.T, dir string, extraEnv []string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(append(os.Environ(),
		"GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null",
		"GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.invalid",
		"GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.invalid"), extraEnv...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func seedPollCheckpoint(t *testing.T, repo, rootID string, seq int, branch string, committed time.Time) {
	t.Helper()
	head := pollGit(t, repo, nil, "rev-parse", "HEAD")
	tree := pollGit(t, repo, nil, "rev-parse", "HEAD^{tree}")
	message := fmt.Sprintf("jaxos checkpoint %d (pre)\n\nJaxos-Checkpoint-Version: 1\n"+
		"Jaxos-Root-Run-Id: %s\nJaxos-Run-Id: %s\nJaxos-Stage: pre\nJaxos-Branch: %s\n"+
		"Jaxos-Base-Sha: %s\nJaxos-Head-Sha: %s\n", seq, rootID, rootID, branch, head, head)
	date := committed.UTC().Format(time.RFC3339)
	commit := pollGit(t, repo, []string{"GIT_AUTHOR_DATE=" + date, "GIT_COMMITTER_DATE=" + date},
		"-c", "commit.gpgsign=false", "commit-tree", tree, "-p", head, "-m", message)
	pollGit(t, repo, nil, "update-ref", fmt.Sprintf("refs/jaxos/checkpoints/%s/%d", rootID, seq), commit)
}

func pollCheckpointRefs(t *testing.T, repo string) map[string]bool {
	t.Helper()
	cmd := exec.Command("git", "for-each-ref", "--format=%(refname)", "refs/jaxos/checkpoints/")
	cmd.Dir = repo
	out, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	refs := map[string]bool{}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if line != "" {
			refs[line] = true
		}
	}
	return refs
}

func TestWorkflowPollPruneCheckpointsTTLAndThrottle(t *testing.T) {
	root := t.TempDir()
	reposRoot := filepath.Join(root, "repos")
	repo := filepath.Join(reposRoot, "control")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	pollGit(t, repo, nil, "init", "-q", "-b", "main")
	if err := os.WriteFile(filepath.Join(repo, "tracked.txt"), []byte("one\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	pollGit(t, repo, nil, "add", ".")
	pollGit(t, repo, nil, "commit", "-qm", "base")
	pollGit(t, repo, nil, "worktree", "add", "-q", "-b", "side", filepath.Join(reposRoot, "control-side"), "main")
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(reposRoot, "escape")); err != nil {
		t.Fatal(err)
	}

	handle, err := db.OpenFile(context.Background(), filepath.Join(root, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = handle.Close() })

	now := time.Date(2026, 12, 3, 11, 0, 0, 0, time.UTC)
	activeRun := "aaaaaaaaaaaa"
	if _, err := db.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		RunID: &activeRun, Project: "control", Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{
			"kind": "build", "runtime": "opencode-builder", "repo": repo,
			"target": "feat/active", "root_build_run_id": activeRun, "session": "",
		},
	}, false, false, now); err != nil {
		t.Fatal(err)
	}

	old := now.Add(-15 * 24 * time.Hour)
	seedPollCheckpoint(t, repo, activeRun, 1, "feat/active", old)
	seedPollCheckpoint(t, repo, "cccccccccccc", 1, "feat/idle", old)
	seedPollCheckpoint(t, repo, "dddddddddddd", 1, "feat/idle", now.Add(-24*time.Hour))

	settings := core.DefaultSettings(t.TempDir())
	settings.ReposRoot = reposRoot
	opts := WorkflowPollOptions{
		DB: handle, JaxosHome: filepath.Join(root, "jaxos"), UserHome: filepath.Join(root, "home"),
		Settings:  func() (core.GeneralSettings, error) { return settings, nil },
		Runner:    &pollRunner{aliveSessions: map[string]bool{}},
		Now:       func() time.Time { return now },
		LookupEnv: func(string) (string, bool) { return "", false },
		Logger:    discardLogger(),
	}
	spec := WorkflowPollWorker(opts)
	if err := spec.Run(context.Background()); err != nil {
		t.Fatalf("first run: %v", err)
	}
	refs := pollCheckpointRefs(t, repo)
	if !refs["refs/jaxos/checkpoints/"+activeRun+"/1"] {
		t.Fatalf("active-run checkpoint pruned: %v", refs)
	}
	if !refs["refs/jaxos/checkpoints/dddddddddddd/1"] {
		t.Fatalf("fresh checkpoint pruned: %v", refs)
	}
	if refs["refs/jaxos/checkpoints/cccccccccccc/1"] {
		t.Fatalf("expired inactive checkpoint survived: %v", refs)
	}
	for ref := range refs {
		if strings.Contains(ref, "control-side") || strings.Contains(ref, "escape") {
			t.Fatalf("unsafe repo pruned through: %v", refs)
		}
	}

	seedPollCheckpoint(t, repo, "eeeeeeeeeeee", 1, "feat/idle", old)
	if err := spec.Run(context.Background()); err != nil {
		t.Fatalf("throttled run: %v", err)
	}
	if refs := pollCheckpointRefs(t, repo); !refs["refs/jaxos/checkpoints/eeeeeeeeeeee/1"] {
		t.Fatalf("throttled run pruned: %v", refs)
	}

	now = now.Add(61 * time.Minute)
	if err := spec.Run(context.Background()); err != nil {
		t.Fatalf("third run: %v", err)
	}
	if refs := pollCheckpointRefs(t, repo); refs["refs/jaxos/checkpoints/eeeeeeeeeeee/1"] {
		t.Fatalf("aged checkpoint survived after throttle window: %v", refs)
	}
}
