package configedit

import (
	"os"
	"path/filepath"
	"testing"
)

func TestClaimLockRejectsSymlinkAndContention(t *testing.T) {
	root := t.TempDir()
	realDir := filepath.Join(root, "real")
	if err := os.Mkdir(realDir, 0o700); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(root, "link")
	if err := os.Symlink(realDir, link); err != nil {
		t.Fatal(err)
	}
	if _, err := ClaimLock(filepath.Join(link, "agent-settings.lock")); err == nil {
		t.Fatal("expected symlink refusal")
	} else if code, _ := CodeOf(err); code != "agent-settings-symlink" {
		t.Fatalf("unexpected code: %v", err)
	}

	lock := filepath.Join(realDir, "agent-settings.lock")
	first, err := ClaimLock(lock)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = first.Close() }()
	if _, err := ClaimLock(lock); err == nil {
		t.Fatal("expected contention refusal")
	} else if code, _ := CodeOf(err); code != "agent-settings-permissions" {
		t.Fatalf("unexpected contention code: %v", err)
	}
}

func TestClaimLockAcceptsRootOwnedAncestors(t *testing.T) {
	dir := t.TempDir() // e.g. /tmp/Test...: /tmp and / are root-owned
	claim, err := ClaimLock(filepath.Join(dir, "jaxos", "agent-settings.lock"))
	if err != nil {
		t.Fatal(err)
	}
	if err := claim.Close(); err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(filepath.Join(dir, "jaxos")); err != nil || !info.IsDir() {
		t.Fatalf("expected created parent: %v", err)
	}
}

func TestPublishTwoPhaseBacksUpAndPublishes(t *testing.T) {
	root := t.TempDir()
	configDir := filepath.Join(root, ".config", "opencode")
	if err := os.MkdirAll(configDir, 0o700); err != nil {
		t.Fatal(err)
	}
	native := filepath.Join(configDir, "opencode.json")
	if err := os.WriteFile(native, []byte("{\"a\":1}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	settings := filepath.Join(root, "agent-settings.json")
	if err := os.WriteFile(settings, []byte("{\"revision\":\"old\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	pending, err := PublishTwoPhase("op-1", []FileCandidate{{Path: native, Content: []byte("{\"a\":2}\n"), Cap: SourceCap}},
		&FileCandidate{Path: settings, Content: []byte("{\"revision\":\"new\"}\n"), Cap: 128 * 1024}, nil)
	if err != nil || pending {
		t.Fatalf("publish failed: pending=%v err=%v", pending, err)
	}
	if raw, _ := os.ReadFile(native); string(raw) != "{\"a\":2}\n" {
		t.Fatalf("native not published: %q", raw)
	}
	if raw, _ := os.ReadFile(settings); string(raw) != "{\"revision\":\"new\"}\n" {
		t.Fatalf("settings not published: %q", raw)
	}
	if _, err := os.Stat(native + ".bak-op-1"); err != nil {
		t.Fatalf("missing backup: %v", err)
	}
}

func TestPublishTwoPhaseVerifyAbortLeavesFiles(t *testing.T) {
	root := t.TempDir()
	native := filepath.Join(root, "opencode.json")
	if err := os.WriteFile(native, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	settings := filepath.Join(root, "agent-settings.json")
	if err := os.WriteFile(settings, []byte("old-settings"), 0o600); err != nil {
		t.Fatal(err)
	}
	pending, err := PublishTwoPhase("op-2", []FileCandidate{{Path: native, Content: []byte("new"), Cap: SourceCap}},
		&FileCandidate{Path: settings, Content: []byte("new-settings"), Cap: 128 * 1024},
		func() error { return Refuse("agent-settings-source-changed") })
	if err == nil || pending {
		t.Fatalf("expected verify abort, pending=%v err=%v", pending, err)
	}
	if raw, _ := os.ReadFile(native); string(raw) != "old" {
		t.Fatalf("native changed on abort: %q", raw)
	}
	if raw, _ := os.ReadFile(settings); string(raw) != "old-settings" {
		t.Fatalf("settings changed on abort: %q", raw)
	}
}

func TestPublishTwoPhaseSettingsFailureIsActivationPending(t *testing.T) {
	root := t.TempDir()
	native := filepath.Join(root, "opencode.json")
	if err := os.WriteFile(native, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	settings := filepath.Join(root, "agent-settings.json")
	if err := os.WriteFile(settings, []byte("old-settings"), 0o600); err != nil {
		t.Fatal(err)
	}
	pending, err := PublishTwoPhase("op-3", []FileCandidate{{Path: native, Content: []byte("new"), Cap: SourceCap}},
		&FileCandidate{Path: settings, Content: []byte("new-settings"), Cap: 128 * 1024},
		func() error {
			if err := os.Remove(settings); err != nil {
				return err
			}
			return os.Mkdir(settings, 0o700)
		})
	if err != nil || !pending {
		t.Fatalf("expected activation-pending, pending=%v err=%v", pending, err)
	}
	if raw, _ := os.ReadFile(native); string(raw) != "new" {
		t.Fatalf("native should be published: %q", raw)
	}
}
