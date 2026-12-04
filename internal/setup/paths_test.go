package setup

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func fixedNow() time.Time {
	return time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
}

func TestAtomicReplaceWritesModeAndContent(t *testing.T) {
	opts := testOptions(t)
	g := newGuard(opts)
	path := filepath.Join(opts.JaxosHome, "settings.json")
	if err := g.ensureDir(opts.JaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := g.atomicReplace(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("mode = %o", info.Mode().Perm())
	}
	raw, _ := os.ReadFile(path)
	if string(raw) != "hello" {
		t.Fatalf("content = %q", raw)
	}
}

func TestAtomicReplaceRefusesSymlinkedParent(t *testing.T) {
	opts := testOptions(t)
	g := newGuard(opts)
	external := t.TempDir()
	if err := os.MkdirAll(opts.UserHome, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, filepath.Join(opts.UserHome, ".claude")); err != nil {
		t.Fatal(err)
	}
	err := g.atomicReplace(filepath.Join(opts.UserHome, ".claude", "settings.json"), []byte("{}"), 0o600)
	if err == nil {
		t.Fatal("expected symlinked parent refusal")
	}
	entries, _ := os.ReadDir(external)
	if len(entries) != 0 {
		t.Fatalf("wrote through symlink: %v", entries)
	}
}

func TestAtomicReplaceRefusesSymlinkedLeaf(t *testing.T) {
	opts := testOptions(t)
	g := newGuard(opts)
	external := filepath.Join(t.TempDir(), "target.json")
	if err := os.WriteFile(external, []byte("external"), 0o600); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(opts.JaxosHome, "settings.json")
	if err := g.ensureDir(opts.JaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, target); err != nil {
		t.Fatal(err)
	}
	if err := g.atomicReplace(target, []byte("{}"), 0o600); err == nil {
		t.Fatal("expected symlinked leaf refusal")
	}
	raw, _ := os.ReadFile(external)
	if string(raw) != "external" {
		t.Fatalf("external file changed: %q", raw)
	}
}

func TestBackupFileIsExclusive0600(t *testing.T) {
	opts := testOptions(t)
	g := newGuard(opts)
	path := filepath.Join(opts.JaxosHome, ".env")
	if err := g.ensureDir(opts.JaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("KEY=value\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	backup, err := g.backupFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(filepath.Base(backup), ".bak-") {
		t.Fatalf("backup name = %s", backup)
	}
	info, err := os.Stat(backup)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("backup mode = %o", info.Mode().Perm())
	}
}

func TestInstallShimLifecycle(t *testing.T) {
	opts := testOptions(t)
	g := newGuard(opts)
	bin := filepath.Join(opts.UserHome, "jaxos")
	makeExecutable(t, bin)
	link := filepath.Join(opts.UserHome, ".local", "bin", "jaxflow")

	action, err := g.installShim(link, bin)
	if err != nil || action != "create" {
		t.Fatalf("create: %s %v", action, err)
	}
	resolved, err := filepath.EvalSymlinks(link)
	if err != nil || resolved != bin {
		t.Fatalf("link target = %s, %v", resolved, err)
	}
	action, err = g.installShim(link, bin)
	if err != nil || action != "keep" {
		t.Fatalf("keep: %s %v", action, err)
	}

	wrong := filepath.Join(opts.UserHome, "other-jaxos")
	makeExecutable(t, wrong)
	action, err = g.installShim(link, wrong)
	if err != nil || action != "update" {
		t.Fatalf("wrong link update: %s %v", action, err)
	}
	resolved, _ = filepath.EvalSymlinks(link)
	if resolved != wrong {
		t.Fatalf("link still points at %s", resolved)
	}

	regular := filepath.Join(opts.UserHome, ".local", "bin", "jax-init")
	if err := os.WriteFile(regular, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	action, err = g.installShim(regular, bin)
	if err != nil || action != "update" {
		t.Fatalf("regular update: %s %v", action, err)
	}
	matches, _ := filepath.Glob(regular + ".bak-*")
	if len(matches) != 1 {
		t.Fatalf("expected one backup, found %v", matches)
	}
}

func TestInstallShimRefusesDirectoryLeaf(t *testing.T) {
	opts := testOptions(t)
	g := newGuard(opts)
	bin := filepath.Join(opts.UserHome, "jaxos")
	makeExecutable(t, bin)
	leaf := filepath.Join(opts.UserHome, ".local", "bin", "jaxflow")
	if err := os.MkdirAll(leaf, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := g.installShim(leaf, bin); err == nil {
		t.Fatal("expected directory refusal")
	}
}

func TestGuardRefusesSymlinkedUserHomeAndAncestors(t *testing.T) {
	external := t.TempDir()
	sentinel := filepath.Join(external, "keep.txt")
	if err := os.WriteFile(sentinel, []byte("untouched"), 0o600); err != nil {
		t.Fatal(err)
	}

	parent := t.TempDir()
	symHome := filepath.Join(parent, "user-home")
	if err := os.Symlink(external, symHome); err != nil {
		t.Fatal(err)
	}

	opts := testOptions(t)
	opts.UserHome = symHome
	opts.JaxosHome = filepath.Join(symHome, ".jax-os")
	g := newGuard(opts)

	if err := g.ensureDir(opts.JaxosHome, 0o700); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("ensureDir on symlinked userHome = %v, want ErrUnsafePath", err)
	}
	if err := g.atomicReplace(filepath.Join(opts.JaxosHome, "settings.json"), []byte("{}"), 0o600); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("atomicReplace on symlinked userHome = %v, want ErrUnsafePath", err)
	}
	bin := filepath.Join(t.TempDir(), "jaxos")
	makeExecutable(t, bin)
	if _, err := g.installShim(filepath.Join(symHome, ".local", "bin", "jaxflow"), bin); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("installShim on symlinked userHome = %v, want ErrUnsafePath", err)
	}

	// Also reject a symlinked ancestor of jaxosHome outside userHome.
	symRoot := filepath.Join(t.TempDir(), "sym-parent")
	if err := os.Symlink(external, symRoot); err != nil {
		t.Fatal(err)
	}
	opts2 := testOptions(t)
	opts2.JaxosHome = filepath.Join(symRoot, "nested", ".jax-os")
	g2 := newGuard(opts2)
	if err := g2.ensureDir(opts2.JaxosHome, 0o700); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("ensureDir on symlinked jaxosHome ancestor = %v, want ErrUnsafePath", err)
	}

	entries, err := os.ReadDir(external)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "keep.txt" {
		t.Fatalf("external target mutated through symlink: %v", entries)
	}
	raw, _ := os.ReadFile(sentinel)
	if string(raw) != "untouched" {
		t.Fatalf("sentinel mutated: %q", raw)
	}
}

func TestShellSafePathRejectsMetacharacters(t *testing.T) {
	for _, good := range []string{
		"/usr/local/bin/jaxos",
		"/home/rafa/.local/bin/jaxflow-hook",
		"/opt/jax-os_v1.2+build/bin/jaxos",
	} {
		if err := shellSafePath(good); err != nil {
			t.Fatalf("shellSafePath(%q) unexpected error: %v", good, err)
		}
	}

	if err := shellSafePath(""); err == nil {
		t.Fatal("expected empty path refusal")
	}
	badChars := []rune{
		';', '&', '|', '<', '>', '(', ')', '$', '`', '\\', '"', '\'',
		'*', '?', '[', ']', '{', '}', '~', '#', '!',
		' ', '\t', '\n', '\r', 0x00, 0x1f, 0x7f,
	}
	for _, ch := range badChars {
		path := "/tmp/dir" + string(ch) + "name/jaxos"
		if err := shellSafePath(path); err == nil {
			t.Fatalf("shellSafePath(%q) should have rejected %q", path, ch)
		}
	}
}
