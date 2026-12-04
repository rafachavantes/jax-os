package setup

import (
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
