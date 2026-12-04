package configedit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/BurntSushi/toml"
)

func TestTOMLMultilineStringHeaderIsNotATable(t *testing.T) {
	src := "note = \"\"\"\n[plugins.\"p\"]\nenabled = true\n\"\"\"\n\n[plugins.\"p\"]\nenabled = false\n"
	text, prior, err := EditCodexPluginEnabled(src, "p", true)
	if err != nil {
		t.Fatal(err)
	}
	if prior {
		t.Fatal("prior should be false")
	}
	if !strings.Contains(text, "note = \"\"\"\n[plugins.\"p\"]\nenabled = true\n\"\"\"") {
		t.Fatalf("multiline string changed: %q", text)
	}
	var doc map[string]any
	if _, err := toml.Decode(text, &doc); err != nil {
		t.Fatal(err)
	}
	plugins := doc["plugins"].(map[string]any)
	if plugins["p"].(map[string]any)["enabled"] != true {
		t.Fatalf("real table not edited: %#v", plugins)
	}
	if doc["note"] != "[plugins.\"p\"]\nenabled = true\n" {
		t.Fatalf("note value changed: %#v", doc["note"])
	}
}

func TestTOMLMultilineStringSkillHeaderIsNotATable(t *testing.T) {
	canonical := "/home/u/skills/one/SKILL.md"
	src := "note = '''\n[[skills.config]]\npath = \"/home/u/skills/other/SKILL.md\"\nenabled = true\n'''\n\n[[skills.config]]\npath = \"" + canonical + "\"\nenabled = true\n"
	text, prov, err := EditCodexSkillEnabled(src, canonical, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if prov["prior"] != true {
		t.Fatalf("provenance: %#v", prov)
	}
	if !strings.Contains(text, "note = '''\n[[skills.config]]\npath = \"/home/u/skills/other/SKILL.md\"\nenabled = true\n'''") {
		t.Fatalf("multiline string changed: %q", text)
	}
	var doc map[string]any
	if _, err := toml.Decode(text, &doc); err != nil {
		t.Fatal(err)
	}
	entries := doc["skills"].(map[string]any)["config"].([]map[string]any)
	if entries[0]["path"] != canonical || entries[0]["enabled"] != false {
		t.Fatalf("real entry not edited: %#v", entries)
	}
}

func TestReadFileCappedRejectsSymlinkedAncestorAndLeaf(t *testing.T) {
	root := t.TempDir()
	realDir := filepath.Join(root, "real")
	if err := os.Mkdir(realDir, 0o700); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(realDir, "file")
	if err := os.WriteFile(target, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	linkDir := filepath.Join(root, "link")
	if err := os.Symlink(realDir, linkDir); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadFileProtected(filepath.Join(linkDir, "file")); err == nil {
		t.Fatal("expected ancestor symlink refusal")
	} else if code, _ := CodeOf(err); code != "agent-settings-symlink" {
		t.Fatalf("unexpected code: %v", err)
	}
	leaf := filepath.Join(root, "leaf")
	if err := os.Symlink(target, leaf); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadFileCapped(leaf, SourceCap, "inventory"); err == nil {
		t.Fatal("expected leaf symlink refusal")
	} else if code, _ := CodeOf(err); code != "inventory-symlink" {
		t.Fatalf("unexpected code: %v", err)
	}
}

func TestPublishFileAtomicRechecksBeforeRename(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "settings.json")
	if err := os.WriteFile(target, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	PublishRenameHook = func(kind, leaf string) {
		if kind == "atomic" {
			_ = os.WriteFile(target, []byte("external"), 0o600)
		}
	}
	defer func() { PublishRenameHook = nil }()
	err := PublishFileAtomic(target, []byte("old"), []byte("new"), "op-1")
	if err == nil {
		t.Fatal("expected source-changed refusal")
	} else if code, _ := CodeOf(err); code != "inventory-source-changed" {
		t.Fatalf("unexpected code: %v", err)
	}
	raw, _ := os.ReadFile(target)
	if string(raw) != "external" {
		t.Fatalf("intervening write overwritten: %q", raw)
	}
}

func TestPublishTwoPhaseSecondNativeFailureIsActivationPending(t *testing.T) {
	root := t.TempDir()
	first := filepath.Join(root, "first.json")
	second := filepath.Join(root, "second.json")
	settings := filepath.Join(root, "agent-settings.json")
	for path, content := range map[string]string{first: "old-first", second: "old-second", settings: "old-settings"} {
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	PublishRenameHook = func(kind, leaf string) {
		if kind == "native" && leaf == "second.json" {
			_ = os.Remove(second)
			_ = os.Mkdir(second, 0o700)
		}
	}
	defer func() { PublishRenameHook = nil }()
	pending, err := PublishTwoPhase("op-2",
		[]FileCandidate{
			{Path: first, Content: []byte("new-first"), Cap: SourceCap},
			{Path: second, Content: []byte("new-second"), Cap: SourceCap},
		},
		&FileCandidate{Path: settings, Content: []byte("new-settings"), Cap: 128 * 1024},
		nil)
	if err != nil || !pending {
		t.Fatalf("expected activation-pending, pending=%v err=%v", pending, err)
	}
	if raw, _ := os.ReadFile(first); string(raw) != "new-first" {
		t.Fatalf("first native not published: %q", raw)
	}
	if raw, _ := os.ReadFile(settings); string(raw) != "old-settings" {
		t.Fatalf("settings should stay old: %q", raw)
	}
}

func TestEditCodexSkillInitialDisableNeedsNoProvenance(t *testing.T) {
	canonical := "/home/u/skills/a/SKILL.md"
	text, prov, err := EditCodexSkillEnabled("[other]\nx = 1\n", canonical, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if prov["createdEntry"] != true || prov["selector"] != canonical || prov["priorPresent"] != false {
		t.Fatalf("provenance: %#v", prov)
	}
	restored, _, err := EditCodexSkillEnabled(text, canonical, true, prov)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(restored, "[[skills.config]]") {
		t.Fatalf("created entry not removed: %q", restored)
	}
}
