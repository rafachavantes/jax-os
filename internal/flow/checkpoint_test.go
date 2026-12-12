package flow

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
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
	_, firstSHA := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "two changes\n")
	h.write("extra.txt", "extra\n")
	_, secondSHA := h.capture("aaaaaaaaaaaa", "bbbbbbbbbbbb", "post")

	for _, runID := range []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"} {
		text, err := RunCheckpointList(h.e, runID)
		if err != nil {
			t.Fatalf("list %s: %v", runID, err)
		}
		lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
		if len(lines) != 2 {
			t.Fatalf("list %s lines = %v", runID, lines)
		}
		if !strings.HasPrefix(lines[0], "1\trefs/jaxos/checkpoints/aaaaaaaaaaaa/1\t") ||
			!strings.Contains(lines[0], "\tpre\trun=aaaaaaaaaaaa\t") ||
			!strings.HasPrefix(lines[1], "2\trefs/jaxos/checkpoints/aaaaaaaaaaaa/2\t") ||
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
	full := fmt.Sprintf("refs/jaxos/checkpoints/aaaaaaaaaaaa/1..refs/jaxos/checkpoints/aaaaaaaaaaaa/2")
	if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", full); err != nil {
		t.Fatalf("full ref diff: %v", err)
	}
	for _, bad := range []string{"1...2", "-flag..2", "1..2..3", "refs/jaxos/checkpoints/zzzzzzzzzzzz/1..2"} {
		if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", bad); !isRefusalCode(err, "checkpoint-ref-invalid") {
			t.Fatalf("range %q err = %v", bad, err)
		}
	}
	if _, err := RunCheckpointDiff(h.e, "aaaaaaaaaaaa", "1..9"); !isRefusalCode(err, "checkpoint-not-found") {
		t.Fatalf("missing seq err = %v", err)
	}
	_ = firstSHA
	_ = secondSHA
}

func isRefusalCode(err error, code string) bool {
	refusal, ok := asRefusal(err)
	return ok && refusal.Code == code
}

var _ = errors.As

func TestRestoreCheckpointSuccessAndPreservation(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("tracked.txt", "checkpoint content\n")
	if err := os.Remove(filepath.Join(h.worktree, "gone.txt")); err != nil {
		t.Fatal(err)
	}
	h.write("extra.txt", "extra\n")
	if ref, _ := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre"); ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" {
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
	res, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1")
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
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write("tracked.txt", "after\n")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-run-active") {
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
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("live tmux session", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-live")
		h.liveSessions["sess-live"] = true
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("tmux permission error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-perm")
		h.tmuxProbe = func(string) RunResult {
			return RunResult{Code: 1, Stderr: "error connecting to /tmp/tmux-1000/default (Permission denied)"}
		}
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-run-active") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("tmux unexpected error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "sess-bad")
		h.tmuxProbe = func(string) RunResult {
			return RunResult{Code: 2, Stderr: "boom"}
		}
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-run-active") {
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
			h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
			tc.setup(h)
			if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-index-only-changes") {
				t.Fatalf("err = %v", err)
			}
		})
	}

	t.Run("conflict secret removed from HEAD", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.gitWorktree("rm", "-q", "secret-notes.txt")
		h.gitWorktree("commit", "-qm", "drop secret")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict ignored indexed path", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write(".gitignore", ".local/\n.jax-os/\nignored/\n*.log\nstagedignored.txt\nindexed-ignored.txt\n")
		h.write("indexed-ignored.txt", "ignored\n")
		h.gitWorktree("add", "-f", "indexed-ignored.txt")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict gitlink in index", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.gitWorktree("update-index", "--add", "--cacheinfo", "160000,"+strings.Repeat("1", 40)+",submodule")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict to delete path is directory", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write("dirfile.txt", "file\n")
		h.gitWorktree("add", "dirfile.txt")
		h.gitWorktree("commit", "-qm", "add dirfile")
		if err := os.Remove(filepath.Join(h.worktree, "dirfile.txt")); err != nil {
			t.Fatal(err)
		}
		if err := os.Mkdir(filepath.Join(h.worktree, "dirfile.txt"), 0o755); err != nil {
			t.Fatal(err)
		}
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict untracked nested repo", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		nested := filepath.Join(h.worktree, "nested")
		if err := os.MkdirAll(nested, 0o755); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, nested, "init", "-q")
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("conflict ancestor symlink", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.write("dir/inner.txt", "inner\n")
		h.gitWorktree("add", "dir/inner.txt")
		h.gitWorktree("commit", "-qm", "add dir")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		outside := t.TempDir()
		if err := os.RemoveAll(filepath.Join(h.worktree, "dir")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, filepath.Join(h.worktree, "dir")); err != nil {
			t.Fatal(err)
		}
		if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "checkpoint-restore-conflict") {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("post write failure is a plain error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
		h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
		h.write("later.txt", "later\n")
		h.runWithEnv = func(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult {
			for _, arg := range argv {
				if arg == "checkout-index" {
					return RunResult{Code: 1, Stderr: "injected"}
				}
			}
			return defaultRunWithEnv(argv, cwd, extraEnv, stdin)
		}
		_, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "1")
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

func TestCheckpointRestoreCLI(t *testing.T) {
	h := newCheckpointHarness(t)
	h.e.APIBaseURL = "http://127.0.0.1:3100"

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, errors.New("connection refused")
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", "1"); !isRefusalCode(err, "hub-unreachable") {
		t.Fatalf("unreachable = %v", err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": true, "data": map[string]any{
			"worktree": "/repos/control-feat-x", "ref": "refs/jaxos/checkpoints/aaaaaaaaaaaa/1",
			"commit_sha": strings.Repeat("a", 40),
		}}, nil
	}
	text, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", "1")
	if err != nil || text != "restored /repos/control-feat-x to refs/jaxos/checkpoints/aaaaaaaaaaaa/1 (aaaaaaaaaaaa)\n" {
		t.Fatalf("ok = %q, %v", text, err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": false, "effect": "not-applied", "audit": "recorded",
			"error": "checkpoint-run-active", "hint": "hint: wait for the run"}, nil
	}
	refusal, ok := asRefusal(func() error { _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", "1"); return err }())
	if !ok || refusal.Code != "checkpoint-run-active" || refusal.Hint != "hint: wait for the run" {
		t.Fatalf("refusal = %#v", refusal)
	}

	for _, effectAudit := range [][2]string{{"applied", "pending"}, {"unconfirmed", "abandoned"}} {
		h.e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": false, "effect": effectAudit[0], "audit": effectAudit[1],
				"error": "checkpoint-restore-failed"}, nil
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", "1")
		refusal, ok := asRefusal(err)
		if !ok || !strings.Contains(refusal.Hint, "inspect the worktree") {
			t.Fatalf("effect %s refusal = %#v", effectAudit[0], err)
		}
	}

	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", "1..2"); !isRefusalCode(err, "checkpoint-ref-invalid") {
		t.Fatalf("bad ref = %v", err)
	}
}
