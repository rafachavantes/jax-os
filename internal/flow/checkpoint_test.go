package flow

import (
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
