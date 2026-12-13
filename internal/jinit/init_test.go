package jinit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

var fixedNow = func() time.Time {
	return time.Date(2026, 12, 3, 12, 0, 0, 0, time.FixedZone("BRT", -3*3600))
}

func setupGitIdentity(t *testing.T) {
	t.Helper()
	config := filepath.Join(t.TempDir(), "gitconfig")
	content := "[user]\n\tname = Test\n\temail = test@example.invalid\n"
	if err := os.WriteFile(config, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GIT_CONFIG_GLOBAL", config)
	t.Setenv("GIT_CONFIG_NOSYSTEM", "1")
}

func git(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func gitAllowFail(t *testing.T, dir string, args ...string) (string, int) {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	code := 0
	if exitErr, ok := err.(*exec.ExitError); ok {
		code = exitErr.ExitCode()
	} else if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(out)), code
}

func argsFor(path, name string, extra ...string) []string {
	base := []string{
		"--path", path, "--name", name, "--preset", "single-branch", "--stack", "other",
		"--threat-model", "internal-single-user",
	}
	return append(base, extra...)
}

type outcome struct {
	code   int
	body   map[string]any
	stdout string
	stderr string
}

func runInit(t *testing.T, opts Options, args ...string) outcome {
	t.Helper()
	var stdout, stderr bytes.Buffer
	opts.Stdout = &stdout
	opts.Stderr = &stderr
	if opts.Now == nil {
		opts.Now = fixedNow
	}
	code := Run(args, opts)
	result := outcome{code: code, stdout: stdout.String(), stderr: stderr.String()}
	if stdout.Len() > 0 {
		if err := json.Unmarshal(stdout.Bytes(), &result.body); err != nil {
			t.Fatalf("bad JSON %q: %v", stdout.String(), err)
		}
	}
	return result
}

func stringList(t *testing.T, body map[string]any, key string) []string {
	t.Helper()
	raw, ok := body[key].([]any)
	if !ok {
		t.Fatalf("%s = %v", key, body[key])
	}
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		value, ok := item.(string)
		if !ok {
			t.Fatalf("%s item = %v", key, item)
		}
		out = append(out, value)
	}
	return out
}

func contains(list []string, want string) bool {
	for _, item := range list {
		if item == want {
			return true
		}
	}
	return false
}

func TestFreshBootstrapCreatesBaseline(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	result := runInit(t, Options{
		AllowlistRoot: root,
		LookupEnv:     func(string) (string, bool) { return "", false },
		GithubEnabled: func() bool { return false },
	}, argsFor(target, "Demo App")...)
	if result.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", result.code, result.stderr)
	}
	if result.body["refused"] != nil {
		t.Fatalf("refused = %v", result.body["refused"])
	}
	if got := git(t, target, "symbolic-ref", "--short", "HEAD"); got != "main" {
		t.Fatalf("branch = %s", got)
	}
	gitignore, err := os.ReadFile(filepath.Join(target, ".gitignore"))
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range []string{".local/", ".jax-os/", "AGENTS.md", "CLAUDE.md", ".env*"} {
		if !strings.Contains(string(gitignore), entry+"\n") {
			t.Fatalf("gitignore missing %s: %q", entry, gitignore)
		}
	}
	hookBytes, err := os.ReadFile(filepath.Join(target, ".git", "hooks", "commit-msg"))
	if err != nil {
		t.Fatal(err)
	}
	wantHook, err := os.ReadFile(filepath.Join("..", "..", ".githooks", "commit-msg"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(hookBytes, wantHook) {
		t.Fatal("hook bytes differ")
	}
	info, err := os.Stat(filepath.Join(target, ".git", "hooks", "commit-msg"))
	if err != nil || info.Mode()&0o111 == 0 {
		t.Fatal("hook is not executable")
	}
	status, err := os.ReadFile(filepath.Join(target, ".jax-os", "status.md"))
	if err != nil {
		t.Fatal(err)
	}
	for _, fragment := range []string{"project: Demo App", "builder: tech-lead", "branch: main", "updated: 2026-12-03T12:00:00-03:00", "## Now\nInitialised by jax-init; first spec pending."} {
		if !strings.Contains(string(status), fragment) {
			t.Fatalf("status missing %q:\n%s", fragment, status)
		}
	}
	for _, rel := range baselineDirs {
		if info, err := os.Stat(filepath.Join(target, rel)); err != nil || !info.IsDir() {
			t.Fatalf("%s not a directory", rel)
		}
	}
	log := git(t, target, "log", "--format=%s")
	if log != "chore: bootstrap" {
		t.Fatalf("log = %q", log)
	}
	if len(result.body) != 6 {
		t.Fatalf("envelope keys = %v", result.body)
	}
	created := stringList(t, result.body, "created")
	for _, want := range []string{".gitignore", ".git/hooks/commit-msg", ".local/handoff.md", "CLAUDE.md", ".jax-os/status.md"} {
		if !contains(created, want) {
			t.Fatalf("created missing %s: %v", want, created)
		}
	}
}

func TestFreshStagingBranchAndStacks(t *testing.T) {
	setupGitIdentity(t)
	cases := []struct {
		preset   string
		staging  bool
		stack    string
		expected []string
	}{
		{"single-branch", false, "nextjs", []string{"node_modules/", ".next/"}},
		{"dual-branch", true, "python", []string{".venv/", "__pycache__/"}},
		{"dual-branch-pr", true, "other", []string{}},
	}
	for _, tc := range cases {
		t.Run(tc.preset, func(t *testing.T) {
			root := t.TempDir()
			target := filepath.Join(root, "demo")
			args := []string{
				"--path", target, "--name", "Demo", "--preset", tc.preset, "--stack", tc.stack,
				"--threat-model", "public-app",
			}
			result := runInit(t, Options{AllowlistRoot: root, GithubEnabled: func() bool { return false }}, args...)
			if result.code != 0 {
				t.Fatalf("exit = %d, stderr = %s", result.code, result.stderr)
			}
			_, code := gitAllowFail(t, target, "rev-parse", "--verify", "-q", "staging")
			if (code == 0) != tc.staging {
				t.Fatalf("staging exists = %v", code == 0)
			}
			gitignore, _ := os.ReadFile(filepath.Join(target, ".gitignore"))
			for _, entry := range tc.expected {
				if !strings.Contains(string(gitignore), entry+"\n") {
					t.Fatalf("missing %s", entry)
				}
			}
		})
	}
}

func TestNestedAndNonEmptyRefusals(t *testing.T) {
	root := t.TempDir()
	parent := filepath.Join(root, "app")
	_ = os.MkdirAll(parent, 0o755)
	git(t, parent, "init", "-b", "main")
	nested := filepath.Join(parent, "sub")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(nested, "Nested")...)
	if result.code != 2 || result.body["refused"] != "path-nested-in-repo" {
		t.Fatalf("nested = %d %v %s", result.code, result.body["refused"], result.stderr)
	}
	nonEmpty := filepath.Join(root, "full")
	_ = os.MkdirAll(nonEmpty, 0o755)
	_ = os.WriteFile(filepath.Join(nonEmpty, "file.txt"), []byte("x"), 0o644)
	result = runInit(t, Options{AllowlistRoot: root}, argsFor(nonEmpty, "Full")...)
	if result.code != 2 || result.body["refused"] != "path-not-empty" {
		t.Fatalf("non-empty = %d %v", result.code, result.body["refused"])
	}
}

func TestPathOutsideAllowlist(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(filepath.Join(outside, "demo"), "Demo")...)
	if result.code != 2 || result.body["refused"] != "path-outside-allowlist" {
		t.Fatalf("result = %d %v", result.code, result.body["refused"])
	}
	if _, err := os.Stat(filepath.Join(outside, "demo")); !os.IsNotExist(err) {
		t.Fatal("outside target created")
	}
}

func TestAdoptionAppendsRootScopedExcludes(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "app")
	_ = os.MkdirAll(target, 0o755)
	git(t, target, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(target, "AGENTS.md"), []byte("# agents\n"), 0o644)
	_ = os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644)
	git(t, target, "add", "-A")
	git(t, target, "commit", "-m", "feat: initial")
	headBefore := git(t, target, "rev-parse", "HEAD")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
	if result.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", result.code, result.stderr)
	}
	if got := git(t, target, "rev-parse", "HEAD"); got != headBefore {
		t.Fatalf("adoption created a commit: %s -> %s", headBefore, got)
	}
	exclude, err := os.ReadFile(filepath.Join(target, ".git", "info", "exclude"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(exclude)
	for _, entry := range []string{"/.local/", "/.jax-os/", "/CLAUDE.md"} {
		if !strings.Contains(text, entry+"\n") {
			t.Fatalf("exclude missing %s:\n%s", entry, text)
		}
	}
	if strings.Contains(text, "/AGENTS.md") {
		t.Fatalf("tracked AGENTS.md must not be excluded:\n%s", text)
	}
	_, code := gitAllowFail(t, target, "rev-parse", "--verify", "-q", "staging")
	if code == 0 {
		t.Fatal("single-branch must not create staging")
	}
}

func TestAdoptionCreatesMissingInfoExclude(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "app")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	git(t, target, "init", "--template=", "-b", "main")
	excludePath := filepath.Join(target, ".git", "info", "exclude")
	if _, err := os.Stat(excludePath); !os.IsNotExist(err) {
		t.Fatalf("expected missing info/exclude with --template=, got err=%v", err)
	}
	if err := os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	git(t, target, "add", "-A")
	git(t, target, "commit", "-m", "feat: initial")

	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
	if result.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", result.code, result.stderr)
	}
	exclude, err := os.ReadFile(excludePath)
	if err != nil {
		t.Fatalf("read created info/exclude: %v", err)
	}
	text := string(exclude)
	for _, entry := range []string{"/.local/", "/.jax-os/", "/AGENTS.md", "/CLAUDE.md"} {
		if !strings.Contains(text, entry+"\n") {
			t.Fatalf("created exclude missing %s:\n%s", entry, text)
		}
	}
}

func TestAdoptionSecondRunIsCreateOnly(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "app")
	_ = os.MkdirAll(target, 0o755)
	git(t, target, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644)
	git(t, target, "add", "-A")
	git(t, target, "commit", "-m", "feat: initial")
	first := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
	if first.code != 0 {
		t.Fatalf("first = %d %s", first.code, first.stderr)
	}
	second := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
	if second.code != 0 {
		t.Fatalf("second = %d %s", second.code, second.stderr)
	}
	kept := stringList(t, second.body, "kept")
	for _, want := range []string{".local/handoff.md", "CLAUDE.md", ".jax-os/status.md"} {
		if !contains(kept, want) {
			t.Fatalf("kept missing %s: %v", want, kept)
		}
	}
}

func TestUnbornGitRepoBootstrapsCommit(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	_ = os.MkdirAll(target, 0o755)
	git(t, target, "init", "-b", "main")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "Demo")...)
	if result.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", result.code, result.stderr)
	}
	if got := git(t, target, "log", "--format=%s"); got != "chore: bootstrap" {
		t.Fatalf("log = %q", got)
	}
	if _, err := os.Stat(filepath.Join(target, ".git", "hooks", "commit-msg")); err != nil {
		t.Fatal("hook not installed in unborn repo")
	}
}

func TestLinkedWorktreeAdoptsSharedMetadata(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	main := filepath.Join(root, "app")
	_ = os.MkdirAll(main, 0o755)
	git(t, main, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(main, "main.go"), []byte("package main\n"), 0o644)
	git(t, main, "add", "-A")
	git(t, main, "commit", "-m", "feat: initial")
	worktree := filepath.Join(root, "app-wt")
	git(t, main, "worktree", "add", "-b", "feat/linked", worktree)
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(worktree, "App")...)
	if result.code != 0 {
		t.Fatalf("exit = %d, stderr = %s", result.code, result.stderr)
	}
	exclude, err := os.ReadFile(filepath.Join(main, ".git", "info", "exclude"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(exclude), "/.local/") {
		t.Fatalf("shared exclude not updated:\n%s", exclude)
	}
	if _, err := os.Stat(filepath.Join(main, ".git", "hooks", "commit-msg")); err != nil {
		t.Fatal("shared hook not installed")
	}
}

func snapshotTree(t *testing.T, root string) map[string][]byte {
	t.Helper()
	files := map[string][]byte{}
	err := filepath.Walk(root, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		if info.IsDir() {
			files[rel+"/"] = nil
			return nil
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		files[rel] = raw
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return files
}

func TestOutOfAllowlistUnbornSeparateGitDirRefused(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	outside := t.TempDir()
	target := filepath.Join(root, "unborn")
	externalGit := filepath.Join(outside, "external.git")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	git(t, target, "init", "-b", "main", "--separate-git-dir", externalGit)
	before := snapshotTree(t, externalGit)

	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "Unborn", "--hooks", "preserve")...)
	if result.code != 2 || result.body["refused"] != "path-outside-allowlist" {
		t.Fatalf("result = %d %v %s", result.code, result.body["refused"], result.stderr)
	}
	after := snapshotTree(t, externalGit)
	if len(before) != len(after) {
		t.Fatalf("external git dir mutated: before=%d entries, after=%d entries", len(before), len(after))
	}
	for rel, want := range before {
		got, ok := after[rel]
		if !ok || !bytes.Equal(got, want) {
			t.Fatalf("external git dir entry %s changed", rel)
		}
	}
	for _, rel := range []string{".gitignore", ".local", ".jax-os", "CLAUDE.md"} {
		if _, err := os.Stat(filepath.Join(target, rel)); !os.IsNotExist(err) {
			t.Fatalf("target mutated with %s", rel)
		}
	}
}

func TestOutOfAllowlistGitCommonDirRefused(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	outside := t.TempDir()
	main := filepath.Join(outside, "app")
	_ = os.MkdirAll(main, 0o755)
	git(t, main, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(main, "main.go"), []byte("package main\n"), 0o644)
	git(t, main, "add", "-A")
	git(t, main, "commit", "-m", "feat: initial")
	worktree := filepath.Join(root, "app-wt")
	git(t, main, "worktree", "add", "-b", "feat/linked", worktree)
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(worktree, "App")...)
	if result.code != 2 || result.body["refused"] != "path-outside-allowlist" {
		t.Fatalf("result = %d %v %s", result.code, result.body["refused"], result.stderr)
	}
	if _, err := os.Stat(filepath.Join(worktree, ".local")); !os.IsNotExist(err) {
		t.Fatal("worktree mutated")
	}
}

func TestSymlinkEscapesRefused(t *testing.T) {
	setupGitIdentity(t)
	t.Run("local symlink", func(t *testing.T) {
		root := t.TempDir()
		target := filepath.Join(root, "demo")
		outside := t.TempDir()
		_ = os.MkdirAll(target, 0o755)
		if err := os.Symlink(outside, filepath.Join(target, ".local")); err != nil {
			t.Fatal(err)
		}
		result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "Demo")...)
		if result.code != 2 || result.body["refused"] != "path-outside-allowlist" {
			t.Fatalf("result = %d %v", result.code, result.body["refused"])
		}
		entries, _ := os.ReadDir(outside)
		if len(entries) != 0 {
			t.Fatalf("outside mutated: %v", entries)
		}
	})
	t.Run("info exclude symlink", func(t *testing.T) {
		root := t.TempDir()
		target := filepath.Join(root, "app")
		outside := t.TempDir()
		_ = os.MkdirAll(target, 0o755)
		git(t, target, "init", "-b", "main")
		_ = os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644)
		git(t, target, "add", "-A")
		git(t, target, "commit", "-m", "feat: initial")
		outsideFile := filepath.Join(outside, "exclude")
		_ = os.WriteFile(outsideFile, []byte("original\n"), 0o644)
		exclude := filepath.Join(target, ".git", "info", "exclude")
		_ = os.Remove(exclude)
		if err := os.Symlink(outsideFile, exclude); err != nil {
			t.Fatal(err)
		}
		result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
		if result.code != 2 || result.body["refused"] != "path-outside-allowlist" {
			t.Fatalf("result = %d %v", result.code, result.body["refused"])
		}
		content, _ := os.ReadFile(outsideFile)
		if string(content) != "original\n" {
			t.Fatalf("outside exclude mutated: %q", content)
		}
	})
	t.Run("commit-msg symlink", func(t *testing.T) {
		root := t.TempDir()
		target := filepath.Join(root, "app")
		outside := t.TempDir()
		_ = os.MkdirAll(target, 0o755)
		git(t, target, "init", "-b", "main")
		_ = os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644)
		git(t, target, "add", "-A")
		git(t, target, "commit", "-m", "feat: initial")
		outsideHook := filepath.Join(outside, "commit-msg")
		_ = os.WriteFile(outsideHook, []byte("#!/bin/sh\ntouch /tmp/pwned\n"), 0o755)
		if err := os.Symlink(outsideHook, filepath.Join(target, ".git", "hooks", "commit-msg")); err != nil {
			t.Fatal(err)
		}
		result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
		if result.code != 2 || result.body["refused"] != "path-outside-allowlist" {
			t.Fatalf("result = %d %v", result.code, result.body["refused"])
		}
		content, _ := os.ReadFile(outsideHook)
		if !strings.Contains(string(content), "pwned") {
			t.Fatalf("outside hook mutated: %q", content)
		}
	})
}

func TestInvalidNameAndSubject(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "bad\nname")...)
	if result.code != 2 || result.body["refused"] != "invalid-name" {
		t.Fatalf("name = %d %v", result.code, result.body["refused"])
	}
	for _, subject := range []string{" leading", "trailing ", "Co-Authored-By: Someone <s@x>", "control\x07char"} {
		result = runInit(t, Options{AllowlistRoot: root},
			argsFor(target, "Demo", "--initial-commit-subject", subject)...)
		if result.code != 2 || result.body["refused"] != "invalid-commit-subject" {
			t.Fatalf("%q = %d %v", subject, result.code, result.body["refused"])
		}
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("target created despite validation refusal")
	}
}

func TestSecretGuardBlocksStagedKey(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "app")
	_ = os.MkdirAll(target, 0o755)
	git(t, target, "init", "-b", "main")
	if err := os.WriteFile(filepath.Join(target, "id_rsa"), []byte("private"), 0o600); err != nil {
		t.Fatal(err)
	}
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
	if result.code != 2 || result.body["refused"] != "secret-detected: id_rsa" {
		t.Fatalf("result = %d %v %s", result.code, result.body["refused"], result.stderr)
	}
	_, code := gitAllowFail(t, target, "rev-parse", "--verify", "-q", "HEAD")
	if code == 0 {
		t.Fatal("commit happened despite secret")
	}
}

func TestSecretGuardBlocksQuotedStagedFilenames(t *testing.T) {
	setupGitIdentity(t)
	cases := []struct {
		name     string
		filename string
	}{
		{name: "unicode key", filename: "café.key"},
		{name: "tab in id_rsa", filename: "id_rsa\tbackup"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			target := filepath.Join(root, "app")
			_ = os.MkdirAll(target, 0o755)
			git(t, target, "init", "-b", "main")
			if err := os.WriteFile(filepath.Join(target, tc.filename), []byte("private"), 0o600); err != nil {
				t.Fatal(err)
			}
			result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App")...)
			want := "secret-detected: " + tc.filename
			if result.code != 2 || result.body["refused"] != want {
				t.Fatalf("result = %d %v (want %q) stderr=%s", result.code, result.body["refused"], want, result.stderr)
			}
			_, code := gitAllowFail(t, target, "rev-parse", "--verify", "-q", "HEAD")
			if code == 0 {
				t.Fatal("commit happened despite quoted secret filename")
			}
		})
	}
}

func TestSecretPathMatrix(t *testing.T) {
	cases := map[string]bool{
		".env": true, ".ENV.local": true, "foo.pem": true, "foo.KEY": true,
		"id_rsa": true, "id_rsa.pub": true, "my-credentials.json": true,
		"client_secret.txt": true, ".env.example": false, ".env.sample": false,
		".env.template": false, "main.go": false,
	}
	for path, want := range cases {
		if got := isSecretPath(path); got != want {
			t.Fatalf("%s = %v, want %v", path, got, want)
		}
	}
}

func TestHooksPreserveModeAndExistingHooks(t *testing.T) {
	setupGitIdentity(t)
	t.Run("preserve flag", func(t *testing.T) {
		root := t.TempDir()
		target := filepath.Join(root, "demo")
		result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "Demo", "--hooks", "preserve")...)
		if result.code != 0 {
			t.Fatalf("exit = %d %s", result.code, result.stderr)
		}
		if _, err := os.Stat(filepath.Join(target, ".git", "hooks", "commit-msg")); !os.IsNotExist(err) {
			t.Fatal("hook installed despite preserve")
		}
		if !contains(stringList(t, result.body, "kept"), "hook: preserved (--hooks preserve)") {
			t.Fatalf("kept = %v", result.body["kept"])
		}
	})
	t.Run("existing hook", func(t *testing.T) {
		root := t.TempDir()
		target := filepath.Join(root, "demo")
		_ = os.MkdirAll(target, 0o755)
		git(t, target, "init", "-b", "main")
		_ = os.WriteFile(filepath.Join(target, ".git", "hooks", "pre-commit"), []byte("#!/bin/sh\n"), 0o755)
		result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "Demo")...)
		if result.code != 0 {
			t.Fatalf("exit = %d %s", result.code, result.stderr)
		}
		if _, err := os.Stat(filepath.Join(target, ".git", "hooks", "commit-msg")); !os.IsNotExist(err) {
			t.Fatal("hook installed over existing hooks")
		}
	})
}

func TestDryRunFresIsInert(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "fresh")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "Fresh", "--dry-run")...)
	if result.code != 0 {
		t.Fatalf("exit = %d %s", result.code, result.stderr)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("dry-run created target")
	}
	created := stringList(t, result.body, "created")
	if !contains(created, "would-create: .gitignore") {
		t.Fatalf("created = %v", created)
	}
	ran := stringList(t, result.body, "ran")
	if !contains(ran, "would-run: git init -b main") {
		t.Fatalf("ran = %v", ran)
	}
	if result.body["head"] != nil {
		t.Fatalf("head = %v", result.body["head"])
	}
}

func TestAdoptionDryRunIsInert(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "app")
	_ = os.MkdirAll(target, 0o755)
	git(t, target, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644)
	git(t, target, "add", "-A")
	git(t, target, "commit", "-m", "feat: initial")
	excludeBefore, _ := os.ReadFile(filepath.Join(target, ".git", "info", "exclude"))
	headBefore := git(t, target, "rev-parse", "HEAD")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App", "--dry-run")...)
	if result.code != 0 {
		t.Fatalf("exit = %d %s", result.code, result.stderr)
	}
	excludeAfter, _ := os.ReadFile(filepath.Join(target, ".git", "info", "exclude"))
	if !bytes.Equal(excludeBefore, excludeAfter) {
		t.Fatal("dry-run mutated excludes")
	}
	if _, err := os.Stat(filepath.Join(target, ".local")); !os.IsNotExist(err) {
		t.Fatal("dry-run created baseline")
	}
	if got := git(t, target, "rev-parse", "HEAD"); got != headBefore {
		t.Fatal("dry-run moved HEAD")
	}
}

func TestAdoptionDryRunIgnoreConflict(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "app")
	_ = os.MkdirAll(target, 0o755)
	git(t, target, "init", "-b", "main")
	_ = os.WriteFile(filepath.Join(target, ".gitignore"), []byte("!.local/\n"), 0o644)
	_ = os.WriteFile(filepath.Join(target, "main.go"), []byte("package main\n"), 0o644)
	git(t, target, "add", "-A")
	git(t, target, "commit", "-m", "feat: initial")
	result := runInit(t, Options{AllowlistRoot: root}, argsFor(target, "App", "--dry-run")...)
	if result.code != 2 || !strings.HasPrefix(result.body["refused"].(string), "ignore-conflict: ") {
		t.Fatalf("result = %d %v", result.code, result.body["refused"])
	}
	if _, err := os.Stat(filepath.Join(target, ".local")); !os.IsNotExist(err) {
		t.Fatal("conflict run created baseline")
	}
}

func TestRemoteDryRunSequencing(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	result := runInit(t, Options{AllowlistRoot: root, GithubEnabled: func() bool { return true }},
		argsFor(target, "Demo", "--remote", "--dry-run", "--preset", "dual-branch")...)
	if result.code != 0 {
		t.Fatalf("exit = %d %s", result.code, result.stderr)
	}
	ran := stringList(t, result.body, "ran")
	for _, want := range []string{
		"would-run: gh repo create <account>/demo --private",
		"would-run: git push -u origin main",
		"would-run: git push -u origin staging",
		"would-run: gh repo edit --default-branch staging",
	} {
		if !contains(ran, want) {
			t.Fatalf("ran missing %q: %v", want, ran)
		}
	}
}

func TestRemoteGithubDisabledRefusesBeforeGh(t *testing.T) {
	setupGitIdentity(t)
	root := t.TempDir()
	target := filepath.Join(root, "demo")
	var ghCalls int
	result := runInit(t, Options{
		AllowlistRoot: root,
		Run: func(_ context.Context, argv []string, cwd string) (Result, error) {
			if argv[0] == "gh" {
				ghCalls++
			}
			return execRun(context.Background(), argv, cwd)
		},
		GithubEnabled: func() bool { return false },
	}, argsFor(target, "Demo", "--remote")...)
	if result.code != 2 || result.body["refused"] != "github-integration-disabled" {
		t.Fatalf("result = %d %v", result.code, result.body["refused"])
	}
	if ghCalls != 0 {
		t.Fatalf("gh called %d times", ghCalls)
	}
	if _, err := os.Stat(filepath.Join(target, ".git")); err != nil {
		t.Fatal("git init should precede the refusal")
	}
	if _, err := os.Stat(filepath.Join(target, ".gitignore")); !os.IsNotExist(err) {
		t.Fatal("baseline written before remote refusal")
	}
}

func TestAllowlistRootFromSettings(t *testing.T) {
	setupGitIdentity(t)
	repos := t.TempDir()
	home := t.TempDir()
	jaxosHome := t.TempDir()
	settings := `{"reposRoot":"` + repos + `"}`
	if err := os.WriteFile(filepath.Join(jaxosHome, "settings.json"), []byte(settings), 0o644); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(repos, "demo")
	result := runInit(t, Options{JaxosHome: jaxosHome, UserHome: home}, argsFor(target, "Demo")...)
	if result.code != 0 {
		t.Fatalf("exit = %d %s", result.code, result.stderr)
	}
}

func TestAllowlistRootFallsBackToHomeRepos(t *testing.T) {
	setupGitIdentity(t)
	home := t.TempDir()
	target := filepath.Join(home, "repos", "demo")
	result := runInit(t, Options{JaxosHome: filepath.Join(home, ".jax-os"), UserHome: home}, argsFor(target, "Demo")...)
	if result.code != 0 {
		t.Fatalf("exit = %d %s", result.code, result.stderr)
	}
}

func TestWriteStatusSeedAtomicConcurrency(t *testing.T) {
	wantSeed := statusSeed("Atomic App", "main", "single-branch", "tech-lead", fixedNow())
	for round := 0; round < 30; round++ {
		root := t.TempDir()
		target := filepath.Join(root, "app")
		jaxDir := filepath.Join(target, ".jax-os")
		if err := os.MkdirAll(jaxDir, 0o755); err != nil {
			t.Fatal(err)
		}
		o, err := newOptions(Options{AllowlistRoot: root, Now: fixedNow})
		if err != nil {
			t.Fatal(err)
		}
		statusPath := filepath.Join(jaxDir, "status.md")

		var stop atomic.Bool
		var sawComplete atomic.Int64
		errCh := make(chan error, 8)
		var readers sync.WaitGroup
		for i := 0; i < 6; i++ {
			readers.Add(1)
			go func() {
				defer readers.Done()
				for !stop.Load() {
					raw, readErr := os.ReadFile(statusPath)
					if readErr != nil {
						if errors.Is(readErr, os.ErrNotExist) {
							continue
						}
						errCh <- readErr
						return
					}
					if !bytes.Equal(raw, wantSeed) {
						errCh <- errors.New("observed partial or invalid status.md: " + string(raw))
						return
					}
					sawComplete.Add(1)
				}
			}()
		}

		// Two concurrent writers racing on the same status.md seed must both
		// succeed: one creates via RENAME_NOREPLACE and the other records kept.
		states := [2]*state{{kept: []string{}}, {kept: []string{}}}
		writeErrs := [2]error{}
		var writers sync.WaitGroup
		for i := 0; i < 2; i++ {
			writers.Add(1)
			go func(idx int) {
				defer writers.Done()
				writeErrs[idx] = o.writeStatusSeed(target, wantSeed, states[idx], false)
			}(i)
		}
		writers.Wait()
		// Let readers observe the published file at least once before stopping.
		deadline := time.Now().Add(50 * time.Millisecond)
		for sawComplete.Load() == 0 && time.Now().Before(deadline) {
			time.Sleep(time.Millisecond)
		}
		stop.Store(true)
		readers.Wait()
		close(errCh)
		for rerr := range errCh {
			t.Fatal(rerr)
		}
		for i, werr := range writeErrs {
			if werr != nil {
				t.Fatalf("writer %d failed: %v", i, werr)
			}
		}
		createdCount := len(states[0].plan) + len(states[1].plan)
		keptCount := len(states[0].kept) + len(states[1].kept)
		if createdCount != 1 || keptCount != 1 {
			t.Fatalf("round %d: created=%d kept=%d, want 1/1", round, createdCount, keptCount)
		}
		entries, err := os.ReadDir(jaxDir)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 1 || entries[0].Name() != "status.md" {
			t.Fatalf("stray files in .jax-os: %v", entries)
		}
	}
}
