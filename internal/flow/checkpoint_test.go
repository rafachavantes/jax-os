package flow

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
)

type checkpointHarness struct {
	t            *testing.T
	root         string
	repo         string
	worktree     string
	branch       string
	project      string
	dbPath       string
	baseSHA      string
	e            *Env
	liveSessions map[string]bool
	tmuxProbe    func(session string) RunResult
	runWithEnv   func(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult
}

func newCheckpointHarness(t *testing.T) *checkpointHarness {
	t.Helper()
	root := t.TempDir()
	repo := filepath.Join(root, "control")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "init", "-q", "-b", "main")
	gitCmd(t, repo, "config", "user.name", "Test")
	gitCmd(t, repo, "config", "user.email", "t@example.invalid")
	gitignore := ".local/\n.jax-os/\nignored/\n*.log\nstagedignored.txt\n"
	if err := os.WriteFile(filepath.Join(repo, ".gitignore"), []byte(gitignore), 0o644); err != nil {
		t.Fatal(err)
	}
	baseFiles := map[string]string{
		"tracked.txt":       "one\n",
		"replace.txt":       "replace\n",
		"fifo.txt":          "fifo\n",
		"flag.txt":          "flag\n",
		"gone.txt":          "gone\n",
		"stagedignored.txt": "ignored but tracked\n",
		"secret-notes.txt":  "secret but tracked\n",
	}
	for name, content := range baseFiles {
		if err := os.WriteFile(filepath.Join(repo, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	gitCmd(t, repo, "add", ".")
	gitCmd(t, repo, "add", "-f", "stagedignored.txt")
	gitCmd(t, repo, "commit", "-q", "-m", "base")
	baseSHA := gitCmd(t, repo, "rev-parse", "HEAD")
	project := SlugifyProject(filepath.Base(repo))
	branch := "feat/x"
	worktree := branchWorktreePath(root, project, branch, false)
	gitCmd(t, repo, "worktree", "add", "-q", "-b", branch, worktree, "main")

	h := &checkpointHarness{
		t: t, root: root, repo: repo, worktree: worktree, branch: branch,
		project: project, dbPath: makeLedger(t), baseSHA: baseSHA,
		liveSessions: map[string]bool{},
	}
	h.e = &Env{
		LookupEnv: func(string) string { return "" },
		Run: func(argv []string, cwd string) RunResult {
			if len(argv) > 0 && argv[0] == "tmux" {
				session := ""
				for i, arg := range argv {
					if arg == "-t" && i+1 < len(argv) {
						session = strings.TrimPrefix(argv[i+1], "=")
					}
				}
				if h.tmuxProbe != nil {
					return h.tmuxProbe(session)
				}
				if h.liveSessions[session] {
					return RunResult{Code: 0}
				}
				return RunResult{Code: 1, Stderr: "can't find session: " + session}
			}
			return defaultRun(argv, cwd)
		},
		RunWithEnv: func(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult {
			if h.runWithEnv != nil {
				return h.runWithEnv(argv, cwd, extraEnv, stdin)
			}
			return defaultRunWithEnv(argv, cwd, extraEnv, stdin)
		},
		Now:           func() time.Time { return time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC) },
		Sleep:         func(time.Duration) {},
		Stdout:        &strings.Builder{},
		Stderr:        &strings.Builder{},
		UserHome:      root,
		JaxosHome:     filepath.Join(root, ".jax-os"),
		AllowlistRoot: root,
		DBPath:        h.dbPath,
		APIBaseURL:    "http://127.0.0.1:3100",
		EventsURL:     "http://127.0.0.1:3100/api/workflow/events",
		CallbacksRoot: filepath.Join(root, ".jax-os", "callbacks"),
		ReadSettings: func() (core.GeneralSettings, error) {
			return core.GeneralSettings{ReposRoot: root}, nil
		},
		Which: func(string) string { return "" },
		Post: func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": true}, nil
		},
	}
	return h
}

func (h *checkpointHarness) write(rel, content string) {
	h.t.Helper()
	full := filepath.Join(h.worktree, rel)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		h.t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		h.t.Fatal(err)
	}
}

func (h *checkpointHarness) git(args ...string) string {
	h.t.Helper()
	return gitCmd(h.t, h.repo, args...)
}

func (h *checkpointHarness) gitWorktree(args ...string) string {
	h.t.Helper()
	return gitCmd(h.t, h.worktree, args...)
}

func (h *checkpointHarness) capture(rootID, runID, stage string) (string, string) {
	h.t.Helper()
	ref, sha, err := captureCheckpoint(h.e, checkpointCaptureOpts{
		ControlRepo: h.repo, Worktree: h.worktree, RootRunID: rootID, RunID: runID,
		Branch: h.branch, BaseSHA: h.baseSHA, Stage: stage, ClaimHeld: false,
	})
	if err != nil {
		h.t.Fatalf("capture %s/%s: %v", rootID, runID, err)
	}
	return ref, sha
}

func (h *checkpointHarness) seedRun(runID, rootID string, finished bool, session string) {
	h.t.Helper()
	payload := map[string]any{
		"repo": h.repo, "target": h.branch, "session": session,
		"root_build_run_id": rootID, "requested_profile": "default",
		"runtime": "opencode-builder", "kind": "build",
	}
	insertEvent(h.t, h.dbPath, runID, h.project, "builder", "run-started", payload)
	if finished {
		insertEvent(h.t, h.dbPath, runID, h.project, "builder", "run-finished", map[string]any{"result": "failure"})
	}
}

func runGitQuiet(dir string, args ...string) (string, bool) {
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
	out, err := cmd.Output()
	return strings.TrimSpace(string(out)), err == nil
}

func (h *checkpointHarness) treeHas(commit, treePath string) bool {
	h.t.Helper()
	_, ok := runGitQuiet(h.repo, "cat-file", "-e", commit+":"+treePath)
	return ok
}

func (h *checkpointHarness) showFile(commit, treePath string) string {
	h.t.Helper()
	dir := h.repo
	content, ok := runGitQuiet(dir, "show", commit+":"+treePath)
	if !ok {
		h.t.Fatalf("git show %s:%s failed", commit, treePath)
	}
	return content
}

func (h *checkpointHarness) refExists(ref string) bool {
	out, ok := runGitQuiet(h.repo, "show-ref", "--verify", "--quiet", ref)
	_ = out
	return ok
}

func (h *checkpointHarness) refs(rootID string) []string {
	h.t.Helper()
	out, _ := runGitQuiet(h.repo, "for-each-ref", "--format=%(refname)", checkpointRefPrefix+rootID+"/")
	if out == "" {
		return nil
	}
	return strings.Split(out, "\n")
}

func indexBytes(t *testing.T, worktree string) []byte {
	t.Helper()
	raw, ok := runGitQuietDir(worktree, "rev-parse", "--git-path", "index")
	if !ok {
		t.Fatal("could not resolve git index path")
	}
	path := raw
	if !filepath.IsAbs(path) {
		path = filepath.Join(worktree, path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func runGitQuietDir(dir string, args ...string) (string, bool) {
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
	out, err := cmd.Output()
	return strings.TrimSpace(string(out)), err == nil
}

func TestCaptureCheckpointBasicAndHidden(t *testing.T) {
	h := newCheckpointHarness(t)
	h.write("tracked.txt", "modified\n")
	h.write("plain.txt", "plain\n")
	h.write("staged.txt", "staged\n")
	h.gitWorktree("add", "staged.txt")
	h.write("both.txt", "staged version\n")
	h.gitWorktree("add", "both.txt")
	h.write("both.txt", "working version\n")
	h.write(".local/note.txt", "runtime\n")
	h.write(".jax-os/status.md", "status\n")
	h.write("ignored/cache.bin", "ignored\n")
	h.write(".env", "SECRET=1\n")
	h.write("id_rsa", "key\n")
	h.write("cert.pem", "cert\n")
	h.write("added.pem", "SECRET=2\n")
	h.gitWorktree("add", "added.pem")
	h.write("iacert.pem", "iacert\n")
	h.gitWorktree("add", "-N", "iacert.pem")

	headBefore := h.gitWorktree("rev-parse", "HEAD")
	branchBefore := h.git("rev-parse", "refs/heads/"+h.branch)
	indexBefore := indexBytes(t, h.worktree)

	ref, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" {
		t.Fatalf("ref = %q", ref)
	}
	if !h.refExists(ref) || h.git("rev-parse", ref) != sha {
		t.Fatalf("checkpoint ref missing or wrong sha")
	}
	message := h.git("log", "-1", "--format=%B", sha)
	for _, want := range []string{
		"Jaxos-Checkpoint-Version: 1", "Jaxos-Root-Run-Id: aaaaaaaaaaaa",
		"Jaxos-Run-Id: aaaaaaaaaaaa", "Jaxos-Stage: pre",
		"Jaxos-Branch: " + h.branch, "Jaxos-Base-Sha: " + h.baseSHA,
		"Jaxos-Head-Sha: " + headBefore,
	} {
		if !strings.Contains(message, want) {
			t.Fatalf("message missing %q:\n%s", want, message)
		}
	}
	for _, present := range []string{"tracked.txt", "plain.txt", "staged.txt", "both.txt"} {
		if !h.treeHas(sha, present) {
			t.Fatalf("checkpoint tree missing %s", present)
		}
	}
	for _, absent := range []string{
		".local/note.txt", ".jax-os/status.md", "ignored/cache.bin",
		".env", "id_rsa", "cert.pem", "added.pem", "iacert.pem",
	} {
		if h.treeHas(sha, absent) {
			t.Fatalf("checkpoint tree leaked %s", absent)
		}
	}
	if got := h.showFile(sha, "tracked.txt"); got != "modified" {
		t.Fatalf("tracked.txt = %q", got)
	}
	if got := h.showFile(sha, "both.txt"); got != "working version" {
		t.Fatalf("both.txt = %q", got)
	}
	if h.gitWorktree("rev-parse", "HEAD") != headBefore {
		t.Fatal("capture moved HEAD")
	}
	if h.git("rev-parse", "refs/heads/"+h.branch) != branchBefore {
		t.Fatal("capture moved the branch")
	}
	if string(indexBytes(t, h.worktree)) != string(indexBefore) {
		t.Fatal("capture modified the real index")
	}

	if strings.Contains(h.git("log", "--oneline"), "jaxos checkpoint") {
		t.Fatal("git log shows the checkpoint")
	}
	if strings.Contains(h.git("branch", "-a"), "jaxos/checkpoints") {
		t.Fatal("git branch -a shows the checkpoint")
	}

	remote := filepath.Join(h.root, "remote.git")
	gitCmd(t, h.root, "init", "-q", "--bare", remote)
	h.git("remote", "add", "origin", remote)
	h.git("push", "-q", "origin", h.branch)
	remoteRefs, _ := runGitQuiet(h.repo, "--git-dir="+remote, "for-each-ref", "--format=%(refname)")
	if strings.Contains(remoteRefs, "refs/jaxos") {
		t.Fatalf("default push leaked checkpoint refs: %s", remoteRefs)
	}
}

func TestCaptureCheckpointEdgeCases(t *testing.T) {
	t.Run("tracked file replaced by directory", func(t *testing.T) {
		h := newCheckpointHarness(t)
		if err := os.Remove(filepath.Join(h.worktree, "replace.txt")); err != nil {
			t.Fatal(err)
		}
		h.write("replace.txt/normal.txt", "normal\n")
		h.write("replace.txt/.env", "SECRET=1\n")
		_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if kind, ok := runGitQuiet(h.repo, "cat-file", "-t", sha+":replace.txt"); ok && kind == "blob" {
			t.Fatal("old tracked file still in checkpoint tree")
		}
		if !h.treeHas(sha, "replace.txt/normal.txt") {
			t.Fatal("normal file inside replacement directory was not captured")
		}
		if h.treeHas(sha, "replace.txt/.env") {
			t.Fatal("secret inside replacement directory leaked")
		}
	})

	t.Run("intent to add secret", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.write("cert.pem", "cert\n")
		h.gitWorktree("add", "-N", "cert.pem")
		_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if h.treeHas(sha, "cert.pem") {
			t.Fatal("intent-to-add secret leaked")
		}
	})

	t.Run("assume unchanged refuses", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.gitWorktree("update-index", "--assume-unchanged", "flag.txt")
		_, _, err := captureCheckpoint(h.e, checkpointCaptureOpts{
			ControlRepo: h.repo, Worktree: h.worktree, RootRunID: "aaaaaaaaaaaa",
			RunID: "aaaaaaaaaaaa", Branch: h.branch, BaseSHA: h.baseSHA, Stage: "pre",
		})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "checkpoint-capture-failed" {
			t.Fatalf("err = %v", err)
		}
		if !strings.Contains(refusal.Hint, "unsupported index flag") || !strings.Contains(refusal.Hint, "flag.txt") {
			t.Fatalf("hint = %q", refusal.Hint)
		}
	})

	t.Run("newly staged then ignored", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.write("late.log", "late\n")
		h.gitWorktree("add", "-f", "late.log")
		_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if h.treeHas(sha, "late.log") {
			t.Fatal("newly staged then ignored file leaked into the tree")
		}
	})

	t.Run("staged deleted ignored and secret files", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.gitWorktree("rm", "--cached", "stagedignored.txt")
		h.gitWorktree("rm", "--cached", "secret-notes.txt")
		_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if h.treeHas(sha, "stagedignored.txt") {
			t.Fatal("staged-deleted ignored file was re-added")
		}
		if h.treeHas(sha, "secret-notes.txt") {
			t.Fatal("staged-deleted secret file was re-added")
		}
		if _, err := os.Stat(filepath.Join(h.worktree, "secret-notes.txt")); err != nil {
			t.Fatal("secret file unexpectedly removed from disk")
		}
	})

	t.Run("sequential allocation", func(t *testing.T) {
		h := newCheckpointHarness(t)
		for want := 1; want <= 3; want++ {
			ref, _ := h.capture("aaaaaaaaaaaa", fmt.Sprintf("%012d", want), "pre")
			if ref != fmt.Sprintf("refs/jaxos/checkpoints/aaaaaaaaaaaa/%d", want) {
				t.Fatalf("ref = %q, want seq %d", ref, want)
			}
		}
	})

	t.Run("git dir outside allowlist", func(t *testing.T) {
		h := newCheckpointHarness(t)
		outside := t.TempDir()
		separate := filepath.Join(h.root, "separate")
		if err := os.MkdirAll(separate, 0o700); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, h.root, "init", "-q", "--separate-git-dir", filepath.Join(outside, "gitdir"), separate)
		_, _, err := captureCheckpoint(h.e, checkpointCaptureOpts{
			ControlRepo: separate, Worktree: "", RootRunID: "aaaaaaaaaaaa",
			RunID: "aaaaaaaaaaaa", Branch: "main", Stage: "pre",
		})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "path-outside-allowlist" {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("git objects symlink outside allowlist", func(t *testing.T) {
		h := newCheckpointHarness(t)
		outside := t.TempDir()
		objectsDir := filepath.Join(h.repo, ".git", "objects")
		movedObjects := filepath.Join(outside, "objects")
		if err := os.Rename(objectsDir, movedObjects); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(movedObjects, objectsDir); err != nil {
			t.Fatal(err)
		}
		_, _, err := captureCheckpoint(h.e, checkpointCaptureOpts{
			ControlRepo: h.repo, Worktree: h.worktree, RootRunID: "aaaaaaaaaaaa",
			RunID: "aaaaaaaaaaaa", Branch: h.branch, BaseSHA: h.baseSHA, Stage: "pre",
		})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "path-outside-allowlist" {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("local symlink outside repo", func(t *testing.T) {
		h := newCheckpointHarness(t)
		outside := t.TempDir()
		if err := os.Symlink(outside, filepath.Join(h.repo, ".local")); err != nil {
			t.Fatal(err)
		}
		_, _, err := captureCheckpoint(h.e, checkpointCaptureOpts{
			ControlRepo: h.repo, Worktree: h.worktree, RootRunID: "aaaaaaaaaaaa",
			RunID: "aaaaaaaaaaaa", Branch: h.branch, BaseSHA: h.baseSHA, Stage: "pre",
		})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "path-outside-allowlist" {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("tracked fifo refuses and untracked fifo skips", func(t *testing.T) {
		h := newCheckpointHarness(t)
		if err := os.Remove(filepath.Join(h.worktree, "fifo.txt")); err != nil {
			t.Fatal(err)
		}
		if err := unix.Mkfifo(filepath.Join(h.worktree, "fifo.txt"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, _, err := captureCheckpoint(h.e, checkpointCaptureOpts{
			ControlRepo: h.repo, Worktree: h.worktree, RootRunID: "aaaaaaaaaaaa",
			RunID: "aaaaaaaaaaaa", Branch: h.branch, BaseSHA: h.baseSHA, Stage: "pre",
		})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "checkpoint-capture-failed" || !strings.Contains(refusal.Hint, "fifo.txt") {
			t.Fatalf("err = %v", err)
		}

		if err := os.Remove(filepath.Join(h.worktree, "fifo.txt")); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, h.worktree, "checkout", "--", "fifo.txt")
		if err := unix.Mkfifo(filepath.Join(h.worktree, "untracked.pipe"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if h.treeHas(sha, "untracked.pipe") {
			t.Fatal("untracked fifo was captured")
		}
	})
}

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

func TestCheckpointListAndDiff(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-a")
	h.seedRun("bbbbbbbbbbbb", "aaaaaaaaaaaa", true, "sess-b")

	if text, err := RunCheckpointList(h.e, "aaaaaaaaaaaa"); err != nil || text != "no checkpoints for aaaaaaaaaaaa\n" {
		t.Fatalf("empty list = %q, %v", text, err)
	}
	if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", ""); !isRefusalCode(err, "checkpoint-not-found") {
		t.Fatalf("empty diff err = %v", err)
	}

	h.write("tracked.txt", "one change\n")
	_, sha1 := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "two changes\n")
	h.write("extra.txt", "extra\n")
	_, sha2 := h.capture("aaaaaaaaaaaa", "bbbbbbbbbbbb", "post")

	for _, runID := range []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"} {
		text, err := RunCheckpointList(h.e, runID)
		if err != nil {
			t.Fatalf("list %s: %v", runID, err)
		}
		lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
		if len(lines) != 2 {
			t.Fatalf("list %s lines = %v", runID, lines)
		}
		if !strings.HasPrefix(lines[0], "1\trefs/jaxos/checkpoints/aaaaaaaaaaaa/1\t"+sha1+"\t") ||
			!strings.Contains(lines[0], "\tpre\trun=aaaaaaaaaaaa\t") ||
			!strings.HasPrefix(lines[1], "2\trefs/jaxos/checkpoints/aaaaaaaaaaaa/2\t"+sha2+"\t") ||
			!strings.Contains(lines[1], "\tpost\trun=bbbbbbbbbbbb\t") {
			t.Fatalf("list %s:\n%s", runID, text)
		}
	}
	chain, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", "")
	if err != nil || !strings.Contains(chain, "two changes") {
		t.Fatalf("default diff = %q, %v", chain, err)
	}
	explicit, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", "1..2")
	if err != nil || !strings.Contains(explicit, "two changes") {
		t.Fatalf("explicit diff = %q, %v", explicit, err)
	}
	full := "refs/jaxos/checkpoints/aaaaaaaaaaaa/1..refs/jaxos/checkpoints/aaaaaaaaaaaa/2"
	var diffArgs []string
	origRun := h.e.Run
	h.e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) >= 6 && argv[0] == "git" && argv[1] == "diff" {
			diffArgs = append([]string(nil), argv...)
		}
		return origRun(argv, cwd)
	}
	if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", full); err != nil {
		t.Fatalf("full ref diff: %v", err)
	}
	h.e.Run = origRun
	if len(diffArgs) < 6 || !isHexSHA(diffArgs[4]) || !isHexSHA(diffArgs[5]) {
		t.Fatalf("expected verified SHAs in git diff args, got %v", diffArgs)
	}
	for _, bad := range []string{"1...2", "-flag..2", "1..2..3", "refs/jaxos/checkpoints/zzzzzzzzzzzz/1..2"} {
		if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", bad); !isRefusalCode(err, "checkpoint-ref-invalid") {
			t.Fatalf("range %q err = %v", bad, err)
		}
	}
	if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", "1..9"); !isRefusalCode(err, "checkpoint-not-found") {
		t.Fatalf("missing seq err = %v", err)
	}
}

func isRefusalCode(err error, code string) bool {
	refusal, ok := asRefusal(err)
	return ok && refusal.Code == code
}

func TestRestoreCheckpointSuccessAndPreservation(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("tracked.txt", "checkpoint content\n")
	if err := os.Remove(filepath.Join(h.worktree, "gone.txt")); err != nil {
		t.Fatal(err)
	}
	h.write("extra.txt", "extra\n")
	ref, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" {
		t.Fatalf("ref = %q", ref)
	}

	h.write("tracked.txt", "later content\n")
	h.write("later.txt", "later\n")
	h.write(".local/keep.txt", "keep\n")
	h.write(".jax-os/keep.txt", "keep\n")
	h.write("ignored/keep.bin", "keep\n")
	h.write(".env", "SECRET=1\n")
	h.write("added.pem", "SECRET=2\n")
	h.gitWorktree("add", "added.pem")
	resumePath := filepath.Join(h.repo, ".local", "runs", "aaaaaaaaaaaa", "resume-checkpoint.json")
	if err := os.MkdirAll(filepath.Dir(resumePath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(resumePath, []byte(`{"untouched":true}`), 0o600); err != nil {
		t.Fatal(err)
	}

	headBefore := h.gitWorktree("rev-parse", "HEAD")
	branchBefore := h.git("rev-parse", "refs/heads/"+h.branch)
	res, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID)
	if err != nil {
		t.Fatalf("restore: %v", err)
	}
	if res.RootRunID != "aaaaaaaaaaaa" || res.Ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" ||
		res.Worktree != ResolveLoose(h.worktree) || res.Branch != h.branch {
		t.Fatalf("result = %#v", res)
	}
	if h.gitWorktree("rev-parse", "HEAD") != headBefore || h.git("rev-parse", "refs/heads/"+h.branch) != branchBefore {
		t.Fatal("restore moved HEAD or the branch")
	}
	if out, _ := runGitQuietDir(h.worktree, "diff", "--cached", "--quiet"); out != "" {
		t.Fatalf("real index not aligned with HEAD: %q", out)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "checkpoint content\n" {
		t.Fatalf("tracked.txt = %q", content)
	}
	if _, err := os.Lstat(filepath.Join(h.worktree, "gone.txt")); !os.IsNotExist(err) {
		t.Fatal("gone.txt not removed")
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "extra.txt")); string(content) != "extra\n" {
		t.Fatalf("extra.txt = %q", content)
	}
	if _, err := os.Lstat(filepath.Join(h.worktree, "later.txt")); !os.IsNotExist(err) {
		t.Fatal("later.txt survived the restore")
	}
	for _, kept := range []string{".local/keep.txt", ".jax-os/keep.txt", "ignored/keep.bin", ".env", "added.pem"} {
		if _, err := os.Lstat(filepath.Join(h.worktree, kept)); err != nil {
			t.Fatalf("%s was not preserved", kept)
		}
	}
	if raw, _ := os.ReadFile(resumePath); string(raw) != `{"untouched":true}` {
		t.Fatal("resume-checkpoint.json was modified")
	}
}

func TestRestoreCheckpointGuards(t *testing.T) {
	t.Run("run active", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", false, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write("tracked.txt", "after\n")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
		if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "after\n" {
			t.Fatal("active-run refusal touched the worktree")
		}
	})

	t.Run("sibling attempt active", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.seedRun("bbbbbbbbbbbb", "bbbbbbbbbbbb", false, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("live tmux session", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-live")
		h.liveSessions["sess-live"] = true
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("tmux permission error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-perm")
		h.tmuxProbe = func(string) RunResult {
			return RunResult{Code: 1, Stderr: "error connecting to /tmp/tmux-1000/default (Permission denied)"}
		}
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("tmux unexpected error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-bad")
		h.tmuxProbe = func(string) RunResult {
			return RunResult{Code: 2, Stderr: "boom"}
		}
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	indexOnly := []struct {
		name  string
		setup func(h *checkpointHarness)
	}{
		{"MM", func(h *checkpointHarness) {
			h.write("tracked.txt", "staged\n")
			h.gitWorktree("add", "tracked.txt")
			h.write("tracked.txt", "unstaged\n")
		}},
		{"AM", func(h *checkpointHarness) {
			h.write("newfile.txt", "staged\n")
			h.gitWorktree("add", "newfile.txt")
			h.write("newfile.txt", "unstaged\n")
		}},
		{"AD", func(h *checkpointHarness) {
			h.write("newfile.txt", "staged\n")
			h.gitWorktree("add", "newfile.txt")
			if err := os.Remove(filepath.Join(h.worktree, "newfile.txt")); err != nil {
				h.t.Fatal(err)
			}
		}},
		{"MD", func(h *checkpointHarness) {
			h.write("tracked.txt", "staged\n")
			h.gitWorktree("add", "tracked.txt")
			if err := os.Remove(filepath.Join(h.worktree, "tracked.txt")); err != nil {
				h.t.Fatal(err)
			}
		}},
		{"UU", func(h *checkpointHarness) {
			h.write("tracked.txt", "worktree change\n")
			h.gitWorktree("commit", "-qam", "worktree change")
			if err := os.WriteFile(filepath.Join(h.repo, "tracked.txt"), []byte("main change\n"), 0o644); err != nil {
				h.t.Fatal(err)
			}
			h.git("commit", "-qam", "main change")
			if _, ok := runGitQuietDir(h.worktree, "merge", "main"); ok {
				h.t.Fatal("merge unexpectedly succeeded")
			}
		}},
		{"D with file on disk", func(h *checkpointHarness) {
			h.gitWorktree("rm", "--cached", "tracked.txt")
		}},
		{"assume unchanged", func(h *checkpointHarness) {
			h.gitWorktree("update-index", "--assume-unchanged", "tracked.txt")
		}},
		{"skip worktree", func(h *checkpointHarness) {
			h.gitWorktree("update-index", "--skip-worktree", "tracked.txt")
		}},
	}
	for _, tc := range indexOnly {
		t.Run("index only "+tc.name, func(t *testing.T) {
			h := newCheckpointHarness(t)
			h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
			_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
			tc.setup(h)
			if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-index-only-changes") {
				t.Fatalf("err = %v", err)
			}
		})
	}

	t.Run("conflict secret removed from HEAD", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.gitWorktree("rm", "-q", "secret-notes.txt")
		h.gitWorktree("commit", "-qm", "drop secret")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict ignored indexed path", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write(".gitignore", ".local/\n.jax-os/\nignored/\n*.log\nstagedignored.txt\nindexed-ignored.txt\n")
		h.write("indexed-ignored.txt", "ignored\n")
		h.gitWorktree("add", "-f", "indexed-ignored.txt")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict gitlink in index", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.gitWorktree("update-index", "--add", "--cacheinfo", "160000,"+strings.Repeat("1", 40)+",submodule")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict to delete path is directory", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write("dirfile.txt", "file\n")
		h.gitWorktree("add", "dirfile.txt")
		h.gitWorktree("commit", "-qm", "add dirfile")
		if err := os.Remove(filepath.Join(h.worktree, "dirfile.txt")); err != nil {
			t.Fatal(err)
		}
		if err := os.Mkdir(filepath.Join(h.worktree, "dirfile.txt"), 0o755); err != nil {
			t.Fatal(err)
		}
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict untracked nested repo", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		nested := filepath.Join(h.worktree, "nested")
		if err := os.MkdirAll(nested, 0o755); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, nested, "init", "-q")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict ancestor symlink", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.write("dir/inner.txt", "inner\n")
		h.gitWorktree("add", "dir/inner.txt")
		h.gitWorktree("commit", "-qm", "add dir")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		outside := t.TempDir()
		if err := os.RemoveAll(filepath.Join(h.worktree, "dir")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, filepath.Join(h.worktree, "dir")); err != nil {
			t.Fatal(err)
		}
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("post write failure is a plain error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write("later.txt", "later\n")
		h.runWithEnv = func(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult {
			for _, arg := range argv {
				if arg == "checkout-index" {
					return RunResult{Code: 1, Stderr: "injected"}
				}
			}
			return defaultRunWithEnv(argv, cwd, extraEnv, stdin)
		}
		_, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID)
		if err == nil {
			t.Fatal("injected checkout-index failure accepted")
		}
		if _, isRefusal := asRefusal(err); isRefusal {
			t.Fatalf("post-write failure returned a refusal: %v", err)
		}
		if _, statErr := os.Lstat(filepath.Join(h.worktree, "later.txt")); !os.IsNotExist(statErr) {
			t.Fatal("removal phase did not run before checkout-index")
		}
	})
}

func TestRestoreCheckpointNumberReuseRegression(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")

	h.write("tracked.txt", "one\n")
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "two\n")
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "three\n")
	_, oldID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if !h.refExists("refs/jaxos/checkpoints/aaaaaaaaaaaa/3") {
		t.Fatal("checkpoint 3 missing")
	}
	h.git("update-ref", "-d", "refs/jaxos/checkpoints/aaaaaaaaaaaa/3")
	h.write("tracked.txt", "new three\n")
	ref, newID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/3" {
		t.Fatalf("reused ref = %q", ref)
	}
	if newID == oldID {
		t.Fatal("reused sequence produced the same commit")
	}

	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", oldID); !isRefusalCode(err, "checkpoint-not-found") {
		t.Fatalf("old ID err = %v", err)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "new three\n" {
		t.Fatalf("old-ID refusal touched the worktree: %q", content)
	}

	h.write("tracked.txt", "dirty\n")
	res, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", newID)
	if err != nil {
		t.Fatalf("new ID restore: %v", err)
	}
	if res.Ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/3" {
		t.Fatalf("res.Ref = %q", res.Ref)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "new three\n" {
		t.Fatalf("worktree content = %q", content)
	}

	refusal, ok := asRefusal(func() error { _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "3"); return err }())
	if !ok || refusal.Code != "checkpoint-ref-invalid" || !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
		t.Fatalf("sequence refusal = %#v", refusal)
	}
}

func TestRestoreCheckpointSelectorRefusals(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("tracked.txt", "checkpoint content\n")
	_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	_, otherRunID := h.capture("cccccccccccc", "cccccccccccc", "pre")
	headID := h.git("rev-parse", "HEAD")

	cases := []struct {
		name     string
		selector string
		wantCode string
	}{
		{"full commit ID", checkpointID, ""},
		{"39-char hex", checkpointID[:39], "checkpoint-ref-invalid"},
		{"12-char hex", checkpointID[:12], "checkpoint-ref-invalid"},
		{"uppercase ID", strings.ToUpper(checkpointID), "checkpoint-ref-invalid"},
		{"full ref name", "refs/jaxos/checkpoints/aaaaaaaaaaaa/1", "checkpoint-ref-invalid"},
		{"range", "1..2", "checkpoint-ref-invalid"},
		{"unknown commit ID", strings.Repeat("b", 40), "checkpoint-not-found"},
		{"repo HEAD commit", headID, "checkpoint-not-found"},
		{"other run checkpoint", otherRunID, "checkpoint-not-found"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h.write("tracked.txt", "dirty\n")
			res, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", tc.selector)
			if tc.wantCode == "" {
				if err != nil {
					t.Fatalf("restore: %v", err)
				}
				if res.Ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" || res.CommitSHA != checkpointID {
					t.Fatalf("result = %#v", res)
				}
				if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "checkpoint content\n" {
					t.Fatalf("worktree content = %q", content)
				}
				return
			}
			refusal, ok := asRefusal(err)
			if !ok || refusal.Code != tc.wantCode {
				t.Fatalf("err = %v, want %s", err, tc.wantCode)
			}
			if !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
				t.Fatalf("hint = %q", refusal.Hint)
			}
			if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "dirty\n" {
				t.Fatalf("refusal touched the worktree: %q", content)
			}
		})
	}
}

func TestRestoreCheckpointRefPointsAtNonCommit(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("tracked.txt", "checkpoint content\n")
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	treeID := h.git("rev-parse", "HEAD^{tree}")
	h.git("update-ref", "refs/jaxos/checkpoints/aaaaaaaaaaaa/2", treeID)

	h.write("tracked.txt", "dirty\n")
	refusal, ok := asRefusal(func() error { _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", treeID); return err }())
	if !ok || refusal.Code != "checkpoint-not-found" || !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
		t.Fatalf("err = %#v", refusal)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "dirty\n" {
		t.Fatalf("refusal touched the worktree: %q", content)
	}
}

func TestRestoreCheckpointListFailure(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	origRun := h.e.Run
	h.e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) >= 2 && argv[0] == "git" && argv[1] == "for-each-ref" {
			return RunResult{Code: 1}
		}
		return origRun(argv, cwd)
	}
	h.write("tracked.txt", "dirty\n")
	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-list-failed") {
		t.Fatalf("err = %v", err)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "dirty\n" {
		t.Fatalf("refusal touched the worktree: %q", content)
	}
}

func TestCheckpointRestoreCLI(t *testing.T) {
	h := newCheckpointHarness(t)
	h.e.APIBaseURL = "http://127.0.0.1:3100"
	validID := strings.Repeat("a", 40)

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, syscall.ECONNREFUSED
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); !isRefusalCode(err, "hub-unreachable") {
		t.Fatalf("unreachable (ECONNREFUSED) = %v", err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("dial failed")}
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); !isRefusalCode(err, "hub-unreachable") {
		t.Fatalf("unreachable (dial OpError) = %v", err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, io.EOF
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); !isRefusalCode(err, "hub-unconfirmed") {
		t.Fatalf("post-connect error = %v", err)
	} else if refusal, ok := asRefusal(err); !ok || !strings.Contains(refusal.Hint, "inspect the worktree") {
		t.Fatalf("post-connect hint = %#v", refusal)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": true, "data": map[string]any{
			"worktree": "/repos/control-feat-x", "ref": "refs/jaxos/checkpoints/aaaaaaaaaaaa/1",
			"commit_sha": validID,
		}}, nil
	}
	text, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
	if err != nil || text != "restored /repos/control-feat-x to refs/jaxos/checkpoints/aaaaaaaaaaaa/1 (aaaaaaaaaaaa)\n" {
		t.Fatalf("ok = %q, %v", text, err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": false, "effect": "not-applied", "audit": "recorded",
			"error": "checkpoint-run-active", "hint": "hint: wait for the run"}, nil
	}
	refusal, ok := asRefusal(func() error { _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); return err }())
	if !ok || refusal.Code != "checkpoint-run-active" || refusal.Hint != "hint: wait for the run" {
		t.Fatalf("refusal = %#v", refusal)
	}

	for _, effectAudit := range [][2]string{{"applied", "pending"}, {"unconfirmed", "abandoned"}} {
		h.e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": false, "effect": effectAudit[0], "audit": effectAudit[1],
				"error": "checkpoint-restore-failed"}, nil
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		refusal, ok := asRefusal(err)
		if !ok || !strings.Contains(refusal.Hint, "inspect the worktree") {
			t.Fatalf("effect %s refusal = %#v", effectAudit[0], err)
		}
	}

	for _, bad := range []string{"1", "1..2", strings.Repeat("a", 12)} {
		err := func() error { _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", bad); return err }()
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "checkpoint-ref-invalid" || !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
			t.Fatalf("bad ref %q = %#v", bad, refusal)
		}
	}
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

func TestCheckpointTrackedDirectoryReplacedByFile(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("dir/file.txt", "inside\n")
	h.gitWorktree("add", "dir/file.txt")
	h.gitWorktree("commit", "-qm", "add dir/file.txt")

	_, sha1 := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if !h.treeHas(sha1, "dir/file.txt") {
		t.Fatal("checkpoint 1 missing dir/file.txt")
	}

	if err := os.RemoveAll(filepath.Join(h.worktree, "dir")); err != nil {
		t.Fatal(err)
	}
	h.write("dir", "regular\n")

	_, sha2 := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "post")
	if h.treeHas(sha2, "dir/file.txt") {
		t.Fatal("checkpoint 2 still contains deleted dir/file.txt")
	}
	if got := h.showFile(sha2, "dir"); got != "regular" {
		t.Fatalf("checkpoint 2 dir = %q, want %q", got, "regular")
	}

	// Restoring to checkpoint 2 while dir is a regular file on disk and
	// dir/file.txt is still in HEAD/index exercises ENOTDIR tolerance in Step 7.
	h.write("dir", "modified\n")
	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", sha2); err != nil {
		t.Fatalf("restore to checkpoint 2: %v", err)
	}
	if content, err := os.ReadFile(filepath.Join(h.worktree, "dir")); err != nil || string(content) != "regular\n" {
		t.Fatalf("dir after restore 2 = %q, %v", content, err)
	}

	// Restoring back to checkpoint 1 removes regular file dir and restores dir/file.txt.
	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", sha1); err != nil {
		t.Fatalf("restore to checkpoint 1: %v", err)
	}
	if content, err := os.ReadFile(filepath.Join(h.worktree, "dir/file.txt")); err != nil || string(content) != "inside\n" {
		t.Fatalf("dir/file.txt after restore 1 = %q, %v", content, err)
	}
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

func TestRestoreEmptyTreeCheckpoint(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")

	excludePath := filepath.Join(h.repo, ".git", "info", "exclude")
	if err := os.WriteFile(excludePath, []byte("ignored/\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	trackedOut := h.gitWorktree("ls-files")
	for _, rel := range strings.Split(trackedOut, "\n") {
		if rel == "" {
			continue
		}
		if err := os.Remove(filepath.Join(h.worktree, rel)); err != nil {
			t.Fatal(err)
		}
	}

	_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if treeListing, ok := runGitQuiet(h.repo, "ls-tree", "-r", "--name-only", sha); !ok || treeListing != "" {
		t.Fatalf("expected empty checkpoint tree, got %q (ok=%v)", treeListing, ok)
	}

	h.write("later.txt", "later\n")
	h.write(".local/keep.txt", "keep\n")
	h.write(".jax-os/keep.txt", "keep\n")
	h.write("ignored/keep.bin", "keep\n")
	h.write(".env", "SECRET=1\n")

	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", sha); err != nil {
		t.Fatalf("restore empty-tree checkpoint: %v", err)
	}
	if _, err := os.Lstat(filepath.Join(h.worktree, "later.txt")); !os.IsNotExist(err) {
		t.Fatal("later.txt survived empty-tree restore")
	}
	if _, err := os.Lstat(filepath.Join(h.worktree, "tracked.txt")); !os.IsNotExist(err) {
		t.Fatal("tracked.txt survived empty-tree restore")
	}
	for _, kept := range []string{".local/keep.txt", ".jax-os/keep.txt", "ignored/keep.bin", ".env"} {
		if _, err := os.Lstat(filepath.Join(h.worktree, kept)); err != nil {
			t.Fatalf("%s was not preserved: %v", kept, err)
		}
	}
}

func TestCheckpointLiteralPathspecFile(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")

	h.write(":(draft).txt", "draft v1\n")
	h.gitWorktree("--literal-pathspecs", "add", "--", ":(draft).txt")
	h.write(":(ignored).log", "skip\n")
	h.gitWorktree("--literal-pathspecs", "add", "-f", "--", ":(ignored).log")

	_, sha := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if !h.treeHas(sha, ":(draft).txt") {
		t.Fatal("checkpoint missing :(draft).txt")
	}
	if h.treeHas(sha, ":(ignored).log") {
		t.Fatal("checkpoint leaked ignored :(ignored).log")
	}
	if got := h.showFile(sha, ":(draft).txt"); got != "draft v1" {
		t.Fatalf(":(draft).txt = %q, want %q", got, "draft v1")
	}

	h.gitWorktree("--literal-pathspecs", "rm", "--cached", "--", ":(ignored).log")
	h.write(":(draft).txt", "draft v2\n")
	h.gitWorktree("--literal-pathspecs", "add", "--", ":(draft).txt")

	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", sha); err != nil {
		t.Fatalf("restore :(draft).txt: %v", err)
	}
	if content, err := os.ReadFile(filepath.Join(h.worktree, ":(draft).txt")); err != nil || string(content) != "draft v1\n" {
		t.Fatalf(":(draft).txt after restore = %q, %v", content, err)
	}
}

func TestCheckpointRestorePostFailureDiagnostics(t *testing.T) {
	validID := strings.Repeat("a", 40)
	t.Run("safe origin wrapped dial error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.e.APIBaseURL = "http://127.0.0.1:3100"
		out, errb := captureStreams(h.e)
		postCalls := 0
		h.e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			dial := &net.OpError{Op: "dial", Net: "tcp", Err: fmt.Errorf("raw %s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED)}
			return 0, nil, fmt.Errorf("post failed: %w", dial)
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		if err == nil {
			t.Fatal("restore accepted a transport failure")
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d, want 1", postCalls)
		}
		assertTransportRefusal(t, h.e, out, errb, err, "http://127.0.0.1:3100/api/workflow/checkpoints/restore", "connection-refused")
		if out.String() != "" {
			t.Fatalf("stdout = %q", out.String())
		}
	})
	t.Run("secret bearing url", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.e.APIBaseURL = "http://user:" + postFailureSecretPass + "@127.0.0.1:3100/" + postFailureSecretPath + "?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag
		out, errb := captureStreams(h.e)
		postCalls := 0
		h.e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 0, nil, fmt.Errorf("dial failed %s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED)
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		if err == nil {
			t.Fatal("restore accepted a transport failure")
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d, want 1", postCalls)
		}
		assertTransportRefusal(t, h.e, out, errb, err, "http://127.0.0.1:3100/<redacted>", "connection-refused",
			postFailureSecretPass, postFailureSecretPath, postFailureSecretQuery, postFailureSecretFrag)
		if out.String() != "" {
			t.Fatalf("stdout = %q", out.String())
		}
	})
	t.Run("ambiguous EOF keeps hub-unconfirmed warning", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.e.APIBaseURL = "http://127.0.0.1:3100"
		out, errb := captureStreams(h.e)
		postCalls := 0
		h.e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 0, nil, fmt.Errorf("raw %s\ninjected-line: %w", postFailureSecretToken, io.EOF)
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		refusal, ok := asRefusal(err)
		wantHint := "hint: request may have reached the hub; inspect the worktree before retrying"
		if !ok || refusal.Code != "hub-unconfirmed" || refusal.Hint != wantHint {
			t.Fatalf("refusal = %#v", refusal)
		}
		if strings.Contains(refusal.Hint, "POST ") {
			t.Fatalf("unconfirmed refusal leaked transport hint: %q", refusal.Hint)
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d, want 1 (no retry)", postCalls)
		}
		if code := failRefusal(h.e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if out.String() != "" || errb.String() != "hub-unconfirmed\n"+wantHint+"\n" {
			t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
		}
		assertNoPostFailureSecrets(t, "stderr", errb.String(), postFailureSecretToken, "injected-line")
		assertNoPostFailureSecrets(t, "stdout", out.String(), postFailureSecretToken, "injected-line")
	})
	responseCases := []struct {
		name     string
		status   int
		decoded  map[string]any
		wantCode string
		wantHint string
	}{
		{"409 rejected", 409, nil, "checkpoint-restore-rejected: 409", ""},
		{"5xx rejected", 500, nil, "checkpoint-restore-rejected: 500", ""},
		{"unsuccessful body rejected", 200, map[string]any{"ok": false, "error": "checkpoint-restore-failed", "effect": "not-applied", "audit": "recorded"}, "checkpoint-restore-failed", ""},
	}
	for _, tc := range responseCases {
		t.Run(tc.name, func(t *testing.T) {
			h := newCheckpointHarness(t)
			h.e.APIBaseURL = "http://127.0.0.1:3100"
			out, errb := captureStreams(h.e)
			postCalls := 0
			h.e.Post = func(string, any) (int, map[string]any, error) {
				postCalls++
				return tc.status, tc.decoded, nil
			}
			_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
			refusal, ok := asRefusal(err)
			if !ok || refusal.Code != tc.wantCode || refusal.Hint != tc.wantHint {
				t.Fatalf("refusal = %#v, want code %q hint %q", refusal, tc.wantCode, tc.wantHint)
			}
			if postCalls != 1 {
				t.Fatalf("post calls = %d, want 1", postCalls)
			}
			if code := failRefusal(h.e, err); code != REFUSED {
				t.Fatalf("code = %d", code)
			}
			wantStderr := tc.wantCode + "\n"
			if tc.wantHint != "" {
				wantStderr += tc.wantHint + "\n"
			}
			if out.String() != "" || errb.String() != wantStderr {
				t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
			}
		})
	}
}
