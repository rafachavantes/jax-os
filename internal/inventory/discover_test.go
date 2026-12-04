package inventory

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func write(t *testing.T, path, text string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
}

func fixtureRoots(t *testing.T) Roots {
	t.Helper()
	root := t.TempDir()
	roots := DefaultRoots(filepath.Join(root, "home"), filepath.Join(root, "jaxos"))
	write(t, filepath.Join(roots.ClaudeDir, "settings.json"), `{
  "enabledPlugins": {"p@market": true},
  "skillOverrides": {"override-skill": "off"}
}`)
	write(t, filepath.Join(roots.ClaudeDir, "skills", "independent", "SKILL.md"), "---\ndescription: Independent skill\n---\nbody\n")
	write(t, filepath.Join(roots.ClaudeDir, "plugins", "cache", "market", "p", "1.2.0", "skills", "bundled", "SKILL.md"), "---\ndescription: Bundled\n---\n")
	write(t, filepath.Join(roots.ClaudeDir, "agents", "helper.md"), "---\ndescription: Helper agent\n---\n")

	write(t, filepath.Join(roots.CodexDir, "config.toml"), `[plugins."p@openai-market"]
enabled = true
`)
	write(t, filepath.Join(roots.CodexDir, "skills", "dirskill", "SKILL.md"), "---\ndescription: Dir skill\n---\n")
	write(t, filepath.Join(roots.CodexDir, "agents", "codex-helper.md"), "helper\n")

	write(t, filepath.Join(roots.OpenCodeDir, "opencode.jsonc"), `{
  // inventory fixture
  "plugin": ["pkg@1.2.3", "./local.ts"],
  "permission": {"skill": {"denied": "deny", "asked": "ask"}}
}`)
	write(t, filepath.Join(roots.OpenCodeDir, "plugin", "local.ts"), "export {};\n")

	write(t, filepath.Join(roots.AgyDir, "config.json"), `{"plugins":{"agyplug":{"enabled":true}}}`)
	write(t, filepath.Join(roots.AgyDir, "plugins", "agyplug", "plugin.json"), `{"name":"Agy Plug","description":"read only"}`)
	write(t, filepath.Join(roots.AgentsDir, "skills", "shared", "SKILL.md"), "shared\n")
	return roots
}

func findByName(items []Item, name string) *Item {
	for i := range items {
		if items[i].Name == name {
			return &items[i]
		}
	}
	return nil
}

func TestSnapshotDiscoversAllExecutors(t *testing.T) {
	roots := fixtureRoots(t)
	data := Snapshot(roots)
	for _, executor := range []string{"claude", "codex", "opencode", "agy"} {
		bucket, ok := data.Executors[executor]
		if !ok || !bucket.OK {
			t.Fatalf("bucket %s: %#v", executor, bucket)
		}
	}
	if len(data.Executors["codex"].Unsupported) != 1 || data.Executors["codex"].Unsupported[0] != "agent" {
		t.Fatalf("codex unsupported: %#v", data.Executors["codex"].Unsupported)
	}
	if len(data.Executors["opencode"].LoadingSources) != 1 || data.Executors["opencode"].LoadingSources[0] != "opencode.jsonc" {
		t.Fatalf("loading sources: %#v", data.Executors["opencode"].LoadingSources)
	}
	claude := data.Executors["claude"].Items
	plugin := findByName(claude, "p@market")
	if plugin == nil || plugin.State != "enabled" || plugin.InstalledVersion == nil || *plugin.InstalledVersion != "1.2.0" {
		t.Fatalf("plugin: %#v", plugin)
	}
	bundled := findByName(claude, "bundled")
	if bundled == nil || bundled.Parent == nil || *bundled.Parent != "p@market" {
		t.Fatalf("bundled: %#v", bundled)
	}
	codex := data.Executors["codex"].Items
	joined := findByName(codex, "dirskill")
	if joined == nil || joined.Origin != "independent" {
		t.Fatalf("codex dir skill: %#v", joined)
	}
	if item := findByName(data.Executors["opencode"].Items, "denied"); item == nil || item.State != "disabled" {
		t.Fatalf("opencode denied: %#v", item)
	}
	if item := findByName(data.Executors["agy"].Items, "Agy Plug"); item == nil {
		t.Fatalf("agy plugin missing: %#v", data.Executors["agy"].Items)
	}
	if itemID(ExecutorClaude, KindPlugin, "p@market") != plugin.ID {
		t.Fatalf("item id vector mismatch")
	}
}

func TestProjectTools(t *testing.T) {
	roots := fixtureRoots(t)
	data := Snapshot(roots)
	tools := ProjectTools(data, filepath.Dir(roots.ClaudeDir))
	claude := tools.Claude.(AppTools)
	if len(claude.Plugins) != 1 || claude.Plugins[0].Name != "p" || claude.Plugins[0].Marketplace == nil || *claude.Plugins[0].Marketplace != "market" {
		t.Fatalf("claude plugins: %#v", claude.Plugins)
	}
	if len(claude.Skills) < 2 {
		t.Fatalf("claude skills: %#v", claude.Skills)
	}
	codex := tools.Codex.(AppTools)
	if len(codex.Plugins) != 1 || codex.Plugins[0].Group != "system" {
		t.Fatalf("codex group: %#v", codex.Plugins)
	}
	opencode := tools.OpenCode.(AppTools)
	names := []string{}
	for _, plugin := range opencode.Plugins {
		names = append(names, plugin.Name)
	}
	if len(names) != 3 {
		t.Fatalf("opencode plugins: %#v", opencode.Plugins)
	}
	if !contains(names, "pkg") || !contains(names, "local") || !contains(names, "./local.ts") {
		t.Fatalf("opencode names: %#v", names)
	}
	if len(opencode.LoadingSources) != 1 {
		t.Fatalf("loadingSources: %#v", opencode.LoadingSources)
	}
}

func contains(values []string, target string) bool {
	for _, value := range values {
		if value == target {
			return true
		}
	}
	return false
}

func TestCodexSkillJoinAndDigest(t *testing.T) {
	roots := fixtureRoots(t)
	configPath := filepath.Join(roots.CodexDir, "config.toml")
	existing, _ := os.ReadFile(configPath)
	write(t, configPath, string(existing)+`
[[skills.config]]
path = "`+filepath.Join(roots.CodexDir, "skills", "dirskill", "SKILL.md")+`"
enabled = false
`)
	data := Snapshot(roots)
	item := findByName(data.Executors["codex"].Items, "dirskill")
	if item == nil || item.State != "disabled" {
		t.Fatalf("joined skill: %#v", item)
	}
	if item.Origin != "config-path" || item.CanonicalTarget == nil {
		t.Fatalf("join identity: %#v", item)
	}
	if RevisionFor(roots, *item) == "" {
		t.Fatal("empty revision")
	}
}

func TestMalformedBucketIsolated(t *testing.T) {
	roots := fixtureRoots(t)
	write(t, filepath.Join(roots.CodexDir, "config.toml"), "[plugins]\nbroken = 1\n")
	data := Snapshot(roots)
	if data.Executors["codex"].OK {
		t.Fatal("expected codex failure")
	}
	if !data.Executors["claude"].OK {
		t.Fatal("claude should stay healthy")
	}
	var _ = configedit.Refuse
}
