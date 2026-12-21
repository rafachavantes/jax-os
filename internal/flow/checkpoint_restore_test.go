package flow

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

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
