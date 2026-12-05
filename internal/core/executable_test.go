package core

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func writeCandidate(t *testing.T, path string, mode os.FileMode) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"), mode); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, mode); err != nil {
		t.Fatal(err)
	}
	return path
}

func failExecutableFn(t *testing.T) func() (string, error) {
	return func() (string, error) {
		t.Fatal("executableFn must not be called")
		return "", nil
	}
}

func failLookPathFn(t *testing.T) func(string) (string, error) {
	return func(string) (string, error) {
		t.Fatal("lookPathFn must not be called")
		return "", nil
	}
}

func fixedExecutableFn(path string, err error) func() (string, error) {
	return func() (string, error) { return path, err }
}

func fixedLookPathFn(path string, err error) func(string) (string, error) {
	return func(string) (string, error) { return path, err }
}

func TestResolveJaxosExecutableExplicitAbsolute(t *testing.T) {
	exe := writeCandidate(t, filepath.Join(t.TempDir(), "bin", "jaxos"), 0o755)
	got, err := ResolveJaxosExecutable(exe, failExecutableFn(t), failLookPathFn(t))
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got != exe {
		t.Fatalf("got %q, want %q", got, exe)
	}
}

func TestResolveJaxosExecutableRelativeSymlinkAlias(t *testing.T) {
	root := t.TempDir()
	t.Chdir(root)
	target := writeCandidate(t, filepath.Join(root, "target", "jaxos"), 0o755)
	alias := filepath.Join(root, "bin", "jaxflow")
	if err := os.MkdirAll(filepath.Dir(alias), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, alias); err != nil {
		t.Fatal(err)
	}
	got, err := ResolveJaxosExecutable("./bin/jaxflow", failExecutableFn(t), failLookPathFn(t))
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got != alias {
		t.Fatalf("got %q, want %q", got, alias)
	}
	if filepath.Base(got) != "jaxflow" {
		t.Fatalf("basename = %q, want jaxflow", filepath.Base(got))
	}
}

func TestResolveJaxosExecutableResolvesParentSymlinkTraversal(t *testing.T) {
	root := t.TempDir()
	base := filepath.Join(root, "base")
	nested := filepath.Join(root, "other", "nested")
	if err := os.MkdirAll(base, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(nested, filepath.Join(base, "link")); err != nil {
		t.Fatal(err)
	}
	baseExe := writeCandidate(t, filepath.Join(base, "jaxos"), 0o755)
	otherExe := writeCandidate(t, filepath.Join(root, "other", "jaxos"), 0o755)
	raw := base + string(os.PathSeparator) + "link" + string(os.PathSeparator) + ".." + string(os.PathSeparator) + "jaxos"
	got, err := ResolveJaxosExecutable(raw, failExecutableFn(t), failLookPathFn(t))
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got != otherExe {
		t.Fatalf("got %q, want %q (base exe %q)", got, otherExe, baseExe)
	}
}

func TestResolveJaxosExecutablePreservesTrailingSpace(t *testing.T) {
	root := t.TempDir()
	plain := writeCandidate(t, filepath.Join(root, "jaxos"), 0o755)
	spaced := writeCandidate(t, filepath.Join(root, "jaxos "), 0o755)
	cases := []struct {
		name         string
		configured   string
		executableFn func() (string, error)
		lookPathFn   func(string) (string, error)
	}{
		{"configured", spaced, failExecutableFn(t), failLookPathFn(t)},
		{"executableFn", "", fixedExecutableFn(spaced, nil), failLookPathFn(t)},
		{"lookPathFn", "", fixedExecutableFn("", exec.ErrNotFound), fixedLookPathFn(spaced, nil)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolveJaxosExecutable(tc.configured, tc.executableFn, tc.lookPathFn)
			if err != nil {
				t.Fatalf("resolve: %v", err)
			}
			if got != spaced {
				t.Fatalf("got %q, want untrimmed %q (plain %q must not win)", got, spaced, plain)
			}
		})
	}
}

func TestResolveJaxosExecutableRejectsInvalidExplicitWithoutFallback(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "dir")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(root, "missing")
	notExecutable := writeCandidate(t, filepath.Join(root, "jaxos-600"), 0o600)
	groupOnly := writeCandidate(t, filepath.Join(root, "jaxos-055"), 0o055)
	reservedInit := writeCandidate(t, filepath.Join(root, "jax-init"), 0o755)
	reservedHook := writeCandidate(t, filepath.Join(root, "jaxflow-hook"), 0o755)

	cases := []struct {
		name string
		path string
		skip bool
	}{
		{"missing", missing, false},
		{"directory", dir, false},
		{"not-executable", notExecutable, false},
		{"group-only-execute", groupOnly, os.Geteuid() == 0},
		{"reserved-init", reservedInit, false},
		{"reserved-hook", reservedHook, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.skip {
				t.Skip("root bypasses execute-permission checks")
			}
			if _, err := ResolveJaxosExecutable(tc.path, failExecutableFn(t), failLookPathFn(t)); err == nil {
				t.Fatalf("expected error for %q", tc.path)
			}
		})
	}
}

func TestResolveJaxosExecutableFallsThroughExecutableFn(t *testing.T) {
	root := t.TempDir()
	errExe := writeCandidate(t, filepath.Join(root, "errored", "jaxos"), 0o755)
	fallbackExe := writeCandidate(t, filepath.Join(root, "fallback", "jaxos"), 0o755)

	cases := []struct {
		name string
		path string
		err  error
		skip bool
	}{
		{"non-empty-path-with-error", errExe, os.ErrNotExist, false},
		{"empty-path", "", nil, false},
		{"missing", filepath.Join(root, "missing"), nil, false},
		{"directory", root, nil, false},
		{"not-executable", writeCandidate(t, filepath.Join(root, "jaxos-600"), 0o600), nil, false},
		{"group-only-execute", writeCandidate(t, filepath.Join(root, "jaxos-055"), 0o055), nil, os.Geteuid() == 0},
		{"reserved-init", writeCandidate(t, filepath.Join(root, "jax-init"), 0o755), nil, false},
		{"reserved-hook", writeCandidate(t, filepath.Join(root, "jaxflow-hook"), 0o755), nil, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.skip {
				t.Skip("root bypasses execute-permission checks")
			}
			got, err := ResolveJaxosExecutable("", fixedExecutableFn(tc.path, tc.err), fixedLookPathFn(fallbackExe, nil))
			if err != nil {
				t.Fatalf("resolve: %v", err)
			}
			if got != fallbackExe {
				t.Fatalf("got %q, want LookPath fallback %q", got, fallbackExe)
			}
		})
	}
}

func TestResolveJaxosExecutablePrefersValidExecutableFn(t *testing.T) {
	root := t.TempDir()
	exe := writeCandidate(t, filepath.Join(root, "jaxos"), 0o755)
	got, err := ResolveJaxosExecutable("", fixedExecutableFn(exe, nil), failLookPathFn(t))
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got != exe {
		t.Fatalf("got %q, want %q", got, exe)
	}
}

func TestResolveJaxosExecutableWhitespaceConfiguredFallsThrough(t *testing.T) {
	root := t.TempDir()
	exe := writeCandidate(t, filepath.Join(root, "jaxos"), 0o755)
	got, err := ResolveJaxosExecutable("   ", fixedExecutableFn(exe, nil), failLookPathFn(t))
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got != exe {
		t.Fatalf("got %q, want %q", got, exe)
	}
}

func TestResolveJaxosExecutableRejectsInvalidLookPath(t *testing.T) {
	root := t.TempDir()
	dotDir := filepath.Join(root, "dotwd")
	writeCandidate(t, filepath.Join(dotDir, "jaxos"), 0o755)
	notExecutable := writeCandidate(t, filepath.Join(root, "jaxos-600"), 0o600)
	groupOnly := writeCandidate(t, filepath.Join(root, "jaxos-055"), 0o055)
	reserved := writeCandidate(t, filepath.Join(root, "jax-init"), 0o755)
	cases := []struct {
		name  string
		path  string
		err   error
		chdir string
		skip  bool
	}{
		{"dot-relative-err", "./jaxos", exec.ErrDot, dotDir, false},
		{"empty", "", nil, "", false},
		{"missing", filepath.Join(root, "missing"), nil, "", false},
		{"not-executable", notExecutable, nil, "", false},
		{"group-only-execute", groupOnly, nil, "", os.Geteuid() == 0},
		{"reserved", reserved, nil, "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.skip {
				t.Skip("root bypasses execute-permission checks")
			}
			if tc.chdir != "" {
				t.Chdir(tc.chdir)
			}
			if _, err := ResolveJaxosExecutable("", fixedExecutableFn("", exec.ErrNotFound), fixedLookPathFn(tc.path, tc.err)); err == nil {
				t.Fatalf("expected error for lookPath %q", tc.path)
			}
		})
	}
}

func TestResolveJaxosExecutableBothSourcesFail(t *testing.T) {
	if _, err := ResolveJaxosExecutable("", fixedExecutableFn("", exec.ErrNotFound), fixedLookPathFn("", exec.ErrNotFound)); err == nil {
		t.Fatal("expected error when both sources fail")
	}
}
