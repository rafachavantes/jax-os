package jinit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"
)

func directArgs(path, name string, extra ...string) []string {
	base := []string{
		"--path", path, "--name", name, "--preset", "direct", "--stack", "other",
		"--threat-model", "internal-single-user",
	}
	return append(base, extra...)
}

func mustRead(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func writeProfile(t *testing.T, home, name, content string) {
	t.Helper()
	dir := filepath.Join(home, "profiles")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name+".md"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDirectPresetWithGitFreshDir(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	out := runInit(t, Options{AllowlistRoot: root}, directArgs(target, "Demo")...)
	if out.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
	}
	keys := []string{"path", "created", "kept", "ran", "refused", "head"}
	if len(out.body) != len(keys) {
		t.Fatalf("envelope keys = %v", out.body)
	}
	for _, key := range keys {
		if _, ok := out.body[key]; !ok {
			t.Fatalf("missing envelope key %q", key)
		}
	}
	head, ok := out.body["head"].(string)
	if !ok || len(head) != 40 {
		t.Fatalf("head = %v, want a 40-char sha", out.body["head"])
	}
	created := stringList(t, out.body, "created")
	for _, want := range []string{".gitignore", ".local/handoff.md", "CLAUDE.md", ".jax-os/status.md"} {
		if !contains(created, want) {
			t.Fatalf("created = %v, want %q", created, want)
		}
	}
	status := mustRead(t, filepath.Join(target, ".jax-os", "status.md"))
	if !strings.Contains(status, "branch: main\n") {
		t.Fatalf("status.md = %q, want branch: main", status)
	}
	if !strings.Contains(status, "## Now\nInitialised by jax-init (direct); ready for work.\n") {
		t.Fatalf("status.md = %q, want direct Now body", status)
	}
	if branch := git(t, target, "branch", "--show-current"); branch != "main" {
		t.Fatalf("branch = %q, want main", branch)
	}
	if branches, _ := gitAllowFail(t, target, "branch", "--list", "staging"); branches != "" {
		t.Fatalf("staging branch = %q, want none", branches)
	}
}

func TestDirectPresetAdoptsExistingGitRepo(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	git(t, target, "init", "-b", "main")
	if err := os.WriteFile(filepath.Join(target, "README.md"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	git(t, target, "add", "-A")
	git(t, target, "commit", "-m", "init")
	out := runInit(t, Options{AllowlistRoot: root}, directArgs(target, "Demo")...)
	if out.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
	}
	if head, ok := out.body["head"].(string); !ok || len(head) != 40 {
		t.Fatalf("head = %v", out.body["head"])
	}
	if _, err := os.Stat(filepath.Join(target, "README.md")); err != nil {
		t.Fatal("adoption must preserve existing files")
	}
	status := mustRead(t, filepath.Join(target, ".jax-os", "status.md"))
	if !strings.Contains(status, "branch: main\n") {
		t.Fatalf("status.md = %q, want branch: main", status)
	}
}

func TestDirectNoGitFreshDir(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	out := runInit(t, Options{AllowlistRoot: root}, directArgs(target, "Demo", "--no-git")...)
	if out.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
	}
	if out.body["head"] != nil {
		t.Fatalf("head = %v, want null", out.body["head"])
	}
	if ran := stringList(t, out.body, "ran"); len(ran) != 0 {
		t.Fatalf("ran = %v, want []", ran)
	}
	created := stringList(t, out.body, "created")
	for _, want := range []string{
		".local/docs/specs", ".local/docs/plans", ".local/reports", ".local/scratch", ".jax-os",
		".local/handoff.md", "CLAUDE.md", ".jax-os/status.md",
	} {
		if !contains(created, want) {
			t.Fatalf("created = %v, want %q", created, want)
		}
	}
	if !contains(created, ".gitignore") {
		// expected: --no-git skips .gitignore
	} else {
		t.Fatal(".gitignore must not be created with --no-git")
	}
	if _, err := os.Stat(filepath.Join(target, ".git")); !os.IsNotExist(err) {
		t.Fatal(".git must not exist with --no-git")
	}
	status := mustRead(t, filepath.Join(target, ".jax-os", "status.md"))
	if strings.Contains(status, "branch:") {
		t.Fatalf("status.md = %q, want no branch line", status)
	}
	if !strings.Contains(status, "## Now\nInitialised by jax-init (direct); ready for work.\n") {
		t.Fatalf("status.md = %q, want direct Now body", status)
	}
}

func TestDirectNoGitExistingNonGitDir(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	if err := os.MkdirAll(filepath.Join(target, ".local", "docs", "specs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(target, "user.txt"), []byte("keep me\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := runInit(t, Options{AllowlistRoot: root}, directArgs(target, "Demo", "--no-git")...)
	if out.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
	}
	if out.body["head"] != nil {
		t.Fatalf("head = %v, want null", out.body["head"])
	}
	if got := mustRead(t, filepath.Join(target, "user.txt")); got != "keep me\n" {
		t.Fatalf("user.txt = %q", got)
	}
	if kept := stringList(t, out.body, "kept"); !contains(kept, ".local/docs/specs") {
		t.Fatalf("kept = %v, want .local/docs/specs", kept)
	}
}

func TestDirectNoGitDryRun(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	out := runInit(t, Options{AllowlistRoot: root}, directArgs(target, "Demo", "--no-git", "--dry-run")...)
	if out.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
	}
	if out.body["head"] != nil {
		t.Fatalf("head = %v, want null", out.body["head"])
	}
	created := stringList(t, out.body, "created")
	want := "would-create: .local/docs/specs"
	if !contains(created, want) {
		t.Fatalf("created = %v, want %q", created, want)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("dry-run must not create the target dir")
	}
}

func TestDirectNoGitRefusals(t *testing.T) {
	setupGitIdentity(t)
	cases := []struct {
		name  string
		setup func(t *testing.T, root, target string)
		args  []string
		want  string
	}{
		{
			name: "no-git on git preset",
			args: []string{"--path", "", "--name", "Demo", "--preset", "single-branch", "--stack", "other",
				"--threat-model", "internal-single-user", "--no-git"},
			want: "no-git-requires-direct",
		},
		{
			name: "no-git with remote",
			args: directArgs("", "Demo", "--no-git", "--remote"),
			want: "no-git-remote-conflict",
		},
		{
			name: "no-git with explicit hooks",
			args: directArgs("", "Demo", "--no-git", "--hooks", "preserve"),
			want: "no-git-git-flag-conflict",
		},
		{
			name: "no-git with explicit subject",
			args: directArgs("", "Demo", "--no-git", "--initial-commit-subject", "chore: init"),
			want: "no-git-git-flag-conflict",
		},
		{
			name: "existing git repo root",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
				git(t, target, "init", "-b", "main")
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-is-git-repo",
		},
		{
			name: "corrupt git directory",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(filepath.Join(target, ".git"), 0o755); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-is-git-repo",
		},
		{
			name: "regular .git file",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(target, ".git"), []byte("gitdir: /nowhere\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-is-git-repo",
		},
		{
			name: "dangling .git symlink",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink("/nonexistent/gitdir", filepath.Join(target, ".git")); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-is-git-repo",
		},
		{
			name: "non-empty subdir inside parent git repo",
			setup: func(t *testing.T, root, target string) {
				parent := filepath.Dir(target)
				if err := os.MkdirAll(parent, 0o755); err != nil {
					t.Fatal(err)
				}
				git(t, parent, "init", "-b", "main")
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(target, "user.txt"), []byte("x\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-nested-in-repo",
		},
		{
			name: "subdir inside ancestor with corrupt git marker",
			setup: func(t *testing.T, root, target string) {
				ancestor := filepath.Dir(target)
				if err := os.MkdirAll(ancestor, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(ancestor, ".git"), []byte("not a gitdir\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-nested-in-repo",
		},
		{
			name: "symlink at .local",
			setup: func(t *testing.T, root, target string) {
				outside := t.TempDir()
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outside, filepath.Join(target, ".local")); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-outside-allowlist",
		},
		{
			name: "symlink at status file",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(filepath.Join(target, ".jax-os"), 0o755); err != nil {
					t.Fatal(err)
				}
				outside := t.TempDir()
				if err := os.Symlink(filepath.Join(outside, "status.md"), filepath.Join(target, ".jax-os", "status.md")); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "path-outside-allowlist",
		},
		{
			name: "regular file at .local",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(target, ".local"), []byte("nope\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "command-failed: .local",
		},
		{
			name: "directory at CLAUDE.md",
			setup: func(t *testing.T, root, target string) {
				if err := os.MkdirAll(filepath.Join(target, "CLAUDE.md"), 0o755); err != nil {
					t.Fatal(err)
				}
			},
			args: directArgs("", "Demo", "--no-git"),
			want: "command-failed: CLAUDE.md",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			target := filepath.Join(root, "demo")
			if tc.setup != nil {
				tc.setup(t, root, target)
			}
			args := tc.args
			for i, arg := range args {
				if arg == "" && i > 0 && args[i-1] == "--path" {
					args[i] = target
				}
			}
			out := runInit(t, Options{AllowlistRoot: root}, args...)
			if out.code != 2 {
				t.Fatalf("exit = %d, want 2; stdout=%s stderr=%s", out.code, out.stdout, out.stderr)
			}
			if got := out.body["refused"]; got != tc.want {
				t.Fatalf("refused = %v, want %s", got, tc.want)
			}
			if !strings.Contains(out.stderr, "refused: "+tc.want) {
				t.Fatalf("stderr = %q, want refused line", out.stderr)
			}
		})
	}
}

func TestGitPresetClassDOrderingUnchanged(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	parent := filepath.Join(root, "parent")
	target := filepath.Join(parent, "nested")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	git(t, parent, "init", "-b", "main")
	if err := os.WriteFile(filepath.Join(target, "user.txt"), []byte("x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := runInit(t, Options{AllowlistRoot: root}, directArgs(target, "Demo")...)
	if out.code != 2 || out.body["refused"] != "path-not-empty" {
		t.Fatalf("got exit=%d refused=%v, want path-not-empty", out.code, out.body["refused"])
	}
}

func TestProfileFlag(t *testing.T) {
	setupGitIdentity(t)
	t.Run("valid profile with git direct", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		writeProfile(t, home, "custom-platform", "# profile\n")
		target := filepath.Join(root, "demo")
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(target, "Demo", "--profile", "custom-platform")...)
		if out.code != 0 {
			t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
		}
		if _, err := os.Stat(filepath.Join(target, "AGENTS.md")); !os.IsNotExist(err) {
			t.Fatal("jax-init must not write AGENTS.md")
		}
		if got := mustRead(t, filepath.Join(home, "profiles", "custom-platform.md")); got != "# profile\n" {
			t.Fatalf("profile mutated: %q", got)
		}
	})
	t.Run("valid profile with no-git direct", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		writeProfile(t, home, "custom-platform", "# profile\n")
		target := filepath.Join(root, "demo")
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(target, "Demo", "--no-git", "--profile", "custom-platform")...)
		if out.code != 0 {
			t.Fatalf("exit = %d, stderr = %s", out.code, out.stderr)
		}
	})
	t.Run("profile on git preset", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		writeProfile(t, home, "custom-platform", "# profile\n")
		args := []string{"--path", filepath.Join(root, "demo"), "--name", "Demo", "--preset", "single-branch",
			"--stack", "other", "--threat-model", "internal-single-user", "--profile", "custom-platform"}
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, args...)
		if out.code != 2 || out.body["refused"] != "profile-requires-direct" {
			t.Fatalf("got exit=%d refused=%v", out.code, out.body["refused"])
		}
	})
	t.Run("explicit empty profile", func(t *testing.T) {
		root := t.TempDir()
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: t.TempDir()}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile=")...)
		if out.code != 2 || out.body["refused"] != "invalid-profile" {
			t.Fatalf("got exit=%d refused=%v", out.code, out.body["refused"])
		}
	})
	t.Run("invalid profile tokens", func(t *testing.T) {
		root := t.TempDir()
		for _, name := range []string{"../bad", "Bad_Name", strings.Repeat("a", 65)} {
			out := runInit(t, Options{AllowlistRoot: root, JaxosHome: t.TempDir()}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", name)...)
			if out.code != 2 || out.body["refused"] != "invalid-profile" {
				t.Fatalf("%q: exit=%d refused=%v", name, out.code, out.body["refused"])
			}
		}
	})
	t.Run("missing profiles dir and file", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-not-found" {
			t.Fatalf("missing dir: exit=%d refused=%v", out.code, out.body["refused"])
		}
		if err := os.MkdirAll(filepath.Join(home, "profiles"), 0o755); err != nil {
			t.Fatal(err)
		}
		out = runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-not-found" {
			t.Fatalf("missing file: exit=%d refused=%v", out.code, out.body["refused"])
		}
	})
	t.Run("profiles dir escaping jaxos home", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		external := t.TempDir()
		if err := os.WriteFile(filepath.Join(external, "foo.md"), []byte("x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(external, filepath.Join(home, "profiles")); err != nil {
			t.Fatal(err)
		}
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-outside-allowlist" {
			t.Fatalf("external: exit=%d refused=%v", out.code, out.body["refused"])
		}
	})
	t.Run("dangling profiles dir and self-pointing profiles dir", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		if err := os.Symlink("/nonexistent/profiles", filepath.Join(home, "profiles")); err != nil {
			t.Fatal(err)
		}
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-outside-allowlist" {
			t.Fatalf("dangling: exit=%d refused=%v", out.code, out.body["refused"])
		}
		home2 := t.TempDir()
		if err := os.WriteFile(filepath.Join(home2, "foo.md"), []byte("x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(home2, filepath.Join(home2, "profiles")); err != nil {
			t.Fatal(err)
		}
		out = runInit(t, Options{AllowlistRoot: root, JaxosHome: home2}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-outside-allowlist" {
			t.Fatalf("self: exit=%d refused=%v", out.code, out.body["refused"])
		}
	})
	t.Run("candidate symlink escaping profiles", func(t *testing.T) {
		root := t.TempDir()
		for _, dangling := range []bool{false, true} {
			home := t.TempDir()
			profiles := filepath.Join(home, "profiles")
			if err := os.MkdirAll(profiles, 0o755); err != nil {
				t.Fatal(err)
			}
			var target string
			if dangling {
				target = "/nonexistent/foo.md"
			} else {
				external := t.TempDir()
				target = filepath.Join(external, "foo.md")
				if err := os.WriteFile(target, []byte("x\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			if err := os.Symlink(target, filepath.Join(profiles, "foo.md")); err != nil {
				t.Fatal(err)
			}
			out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
			if out.code != 2 || out.body["refused"] != "profile-outside-allowlist" {
				t.Fatalf("dangling=%v: exit=%d refused=%v", dangling, out.code, out.body["refused"])
			}
		}
	})
	t.Run("directory and fifo profile", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		if err := os.MkdirAll(filepath.Join(home, "profiles", "foo.md"), 0o755); err != nil {
			t.Fatal(err)
		}
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-invalid" {
			t.Fatalf("directory: exit=%d refused=%v", out.code, out.body["refused"])
		}
		home2 := t.TempDir()
		if err := os.MkdirAll(filepath.Join(home2, "profiles"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := unix.Mkfifo(filepath.Join(home2, "profiles", "foo.md"), 0o600); err != nil {
			t.Fatal(err)
		}
		out = runInit(t, Options{AllowlistRoot: root, JaxosHome: home2}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 2 || out.body["refused"] != "profile-invalid" {
			t.Fatalf("fifo: exit=%d refused=%v", out.code, out.body["refused"])
		}
	})
	t.Run("in-profiles symlinks allowed", func(t *testing.T) {
		root := t.TempDir()
		home := t.TempDir()
		profiles := filepath.Join(home, "profiles")
		if err := os.MkdirAll(profiles, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(profiles, "real.md"), []byte("x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(profiles, "real.md"), filepath.Join(profiles, "foo.md")); err != nil {
			t.Fatal(err)
		}
		out := runInit(t, Options{AllowlistRoot: root, JaxosHome: home}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 0 {
			t.Fatalf("file symlink: exit=%d refused=%v stderr=%s", out.code, out.body["refused"], out.stderr)
		}
		home2 := t.TempDir()
		if err := os.MkdirAll(filepath.Join(home2, "profiles-real"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(home2, "profiles-real", "foo.md"), []byte("x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(home2, "profiles-real"), filepath.Join(home2, "profiles")); err != nil {
			t.Fatal(err)
		}
		out = runInit(t, Options{AllowlistRoot: root, JaxosHome: home2}, directArgs(filepath.Join(root, "demo"), "Demo", "--profile", "foo")...)
		if out.code != 0 {
			t.Fatalf("dir symlink: exit=%d refused=%v stderr=%s", out.code, out.body["refused"], out.stderr)
		}
	})
}
