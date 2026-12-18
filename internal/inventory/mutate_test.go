package inventory

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
)

func findItemByName(t *testing.T, roots Roots, executor string, name string) Item {
	t.Helper()
	for _, item := range Snapshot(roots).Executors[executor].Items {
		if item.Name == name {
			return item
		}
	}
	t.Fatalf("item %s missing from %s", name, executor)
	return Item{}
}

func TestClaudePluginDisableEnableRoundTrip(t *testing.T) {
	roots := fixtureRoots(t)
	settingsPath := filepath.Join(roots.ClaudeDir, "settings.json")
	write(t, settingsPath, "{\n  \"enabledPlugins\": {\"p@market\": true},\n  \"theme\": \"x\"\n}\n")
	item := findItemByName(t, roots, "claude", "p@market")
	preview, err := Preview(roots, item.ID, ChangeDisable, nil)
	if err != nil {
		t.Fatal(err)
	}
	if preview.Effect == nil || !strings.Contains(*preview.Effect, "disable plugin") {
		t.Fatalf("preview: %#v", preview)
	}
	result, err := Apply(roots, item.ID, ChangeDisable, itemRevision(t, roots, item), "11111111-1111-1111-1111-111111111111", nil)
	if err != nil {
		t.Fatal(err)
	}
	provenance := result["provenance"]
	raw, _ := os.ReadFile(settingsPath)
	if !strings.Contains(string(raw), `"theme": "x"`) {
		t.Fatalf("formatting lost: %s", raw)
	}
	value, _ := configedit.ParseJSONObject(string(raw), false)
	if value["enabledPlugins"].(map[string]any)["p@market"] != false {
		t.Fatalf("plugin not disabled: %#v", value)
	}
	item = findItemByName(t, roots, "claude", "p@market")
	if _, err := Apply(roots, item.ID, ChangeEnable, itemRevision(t, roots, item), "22222222-2222-2222-2222-222222222222", provenance); err != nil {
		t.Fatal(err)
	}
	value, _ = configedit.ParseJSONObject(string(readString(t, settingsPath)), false)
	if value["enabledPlugins"].(map[string]any)["p@market"] != true {
		t.Fatalf("plugin not restored: %#v", value)
	}
}

func itemRevision(t *testing.T, roots Roots, item Item) string {
	t.Helper()
	revision := RevisionFor(roots, item)
	if revision == "" {
		t.Fatal("empty revision")
	}
	return revision
}

func readString(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestCodexSkillDisableEnablePreservesComments(t *testing.T) {
	roots := fixtureRoots(t)
	configPath := filepath.Join(roots.CodexDir, "config.toml")
	write(t, configPath, `# keep me
[plugins."p@openai-market"]
enabled = true

[[skills.config]]
# path comment
path = "`+filepath.Join(roots.CodexDir, "skills", "dirskill", "SKILL.md")+`"
enabled = true
`)
	item := findItemByName(t, roots, "codex", "dirskill")
	result, err := Apply(roots, item.ID, ChangeDisable, itemRevision(t, roots, item), "33333333-3333-3333-3333-333333333333", nil)
	if err != nil {
		t.Fatal(err)
	}
	provenance := result["provenance"]
	raw := readString(t, configPath)
	if !strings.Contains(raw, "# keep me") || !strings.Contains(raw, "# path comment") {
		t.Fatalf("comments lost: %s", raw)
	}
	doc, _ := configedit.ParseCodexTOML(raw)
	entries := doc["skills"].(map[string]any)["config"].([]map[string]any)
	if entries[0]["enabled"] != false {
		t.Fatalf("not disabled: %#v", entries)
	}
	item = findItemByName(t, roots, "codex", "dirskill")
	if _, err := Apply(roots, item.ID, ChangeEnable, itemRevision(t, roots, item), "44444444-4444-4444-4444-444444444444", provenance); err != nil {
		t.Fatal(err)
	}
	doc, _ = configedit.ParseCodexTOML(readString(t, configPath))
	entries = doc["skills"].(map[string]any)["config"].([]map[string]any)
	if entries[0]["enabled"] != true {
		t.Fatalf("not restored: %#v", entries)
	}
}

func writeMinimalSettings(t *testing.T, roots Roots, revision string, mode os.FileMode) {
	t.Helper()
	settings := `{"schema_version":1,"revision":"` + revision + `","reviewers":{"claude":{"model":"sonnet","effort":"xhigh"},"codex":{"model":"gpt-5.6-luna","effort":"xhigh"}},"builders":{"default":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null},"fallback":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null}},"source_revisions":{"opencode.json":"absent","opencode.jsonc":"absent"}}`
	path := filepath.Join(roots.JaxOS, "agent-settings.json")
	write(t, path, settings)
	if err := os.Chmod(path, mode); err != nil {
		t.Fatal(err)
	}
}

func TestOpenCodeSkillDisableEnablePreservesPermission(t *testing.T) {
	roots := fixtureRoots(t)
	writeMinimalSettings(t, roots, strings.Repeat("a", 32), 0o600)
	item := findItemByName(t, roots, "opencode", "asked")
	result, err := Apply(roots, item.ID, ChangeDisable, itemRevision(t, roots, item), "55555555-5555-5555-5555-555555555555", nil)
	if err != nil {
		t.Fatal(err)
	}
	provenance := result["provenance"]
	if provenance == nil {
		t.Fatalf("disable should return provenance: %#v", result)
	}
	raw := readString(t, filepath.Join(roots.OpenCodeDir, "opencode.jsonc"))
	if !strings.Contains(raw, "// inventory fixture") {
		t.Fatalf("comment lost: %s", raw)
	}
	value, _ := configedit.ParseJSONObject(raw, true)
	policy := value["permission"].(map[string]any)["skill"].(map[string]any)
	if policy["asked"] != "deny" {
		t.Fatalf("not disabled: %#v", policy)
	}
	if value["plugin"] == nil {
		t.Fatalf("unrelated plugin list lost: %#v", value)
	}
	item = findItemByName(t, roots, "opencode", "asked")
	enabled, err := Apply(roots, item.ID, ChangeEnable, itemRevision(t, roots, item), "66666666-6666-6666-6666-666666666666", provenance)
	if err != nil {
		t.Fatal(err)
	}
	if _, present := enabled["provenance"]; present {
		t.Fatalf("enable should not return provenance: %#v", enabled)
	}
	value, _ = configedit.ParseJSONObject(readString(t, filepath.Join(roots.OpenCodeDir, "opencode.jsonc")), true)
	policy = value["permission"].(map[string]any)["skill"].(map[string]any)
	if policy["asked"] != "ask" {
		t.Fatalf("not restored: %#v", policy)
	}
}

func TestOpenCodeRemovePlugin(t *testing.T) {
	roots := fixtureRoots(t)
	writeMinimalSettings(t, roots, strings.Repeat("a", 32), 0o600)
	jsoncPath := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
	jsonPath := filepath.Join(roots.OpenCodeDir, "opencode.json")
	jsonText := `{"plugin": ["jsonpkg@9.9.9", "./json.ts"], "permission": {"skill": {"asked": "ask"}}}`
	write(t, jsonPath, jsonText)
	item := findItemByName(t, roots, "opencode", "pkg@1.2.3")
	previous := configedit.PublishRenameHook
	t.Cleanup(func() { configedit.PublishRenameHook = previous })
	events := []string{}
	configedit.PublishRenameHook = func(kind, leaf string) {
		events = append(events, kind+":"+leaf)
		claim, err := configedit.ClaimLock(pathsFor(roots).Lock)
		if err == nil {
			_ = claim.Close()
			t.Errorf("lock was free during %s rename for %s", kind, leaf)
			return
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-permissions" {
			t.Errorf("lock contention during %s rename for %s: %v", kind, leaf, err)
		}
	}
	result, err := Apply(roots, item.ID, ChangeRemoveRegistration, itemRevision(t, roots, item), "12121212-1212-4121-8121-121212121212", nil)
	if err != nil {
		t.Fatal(err)
	}
	if result["effect"] != "published" {
		t.Fatalf("result: %#v", result)
	}
	if _, present := result["provenance"]; present {
		t.Fatalf("removal should not return provenance: %#v", result)
	}
	if len(events) != 2 || events[0] != "native:opencode.jsonc" || events[1] != "settings:agent-settings.json" {
		t.Fatalf("rename events: %#v", events)
	}
	raw := readString(t, jsoncPath)
	if !strings.Contains(raw, "// inventory fixture") {
		t.Fatalf("comment lost: %s", raw)
	}
	value, err := configedit.ParseJSONObject(raw, true)
	if err != nil {
		t.Fatal(err)
	}
	plugins, _ := value["plugin"].([]any)
	if len(plugins) != 1 || plugins[0] != "./local.ts" {
		t.Fatalf("plugins: %#v", plugins)
	}
	if got := readString(t, jsonPath); got != jsonText {
		t.Fatalf("json changed: %s", got)
	}
	claim, err := configedit.ClaimLock(pathsFor(roots).Lock)
	if err != nil {
		t.Fatalf("lock not reclaimed after success: %v", err)
	}
	if err := claim.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestRemoveRegistrationLink(t *testing.T) {
	roots := fixtureRoots(t)
	target := filepath.Join(roots.ClaudeDir, "skills", "independent")
	link := filepath.Join(roots.ClaudeDir, "skills", "linked")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	item := findItemByName(t, roots, "claude", "linked")
	if _, err := Apply(roots, item.ID, ChangeRemoveRegistration, itemRevision(t, roots, item), "77777777-7777-7777-7777-777777777777", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(link); !os.IsNotExist(err) {
		t.Fatalf("link still exists: %v", err)
	}
	if _, err := os.Stat(target); err != nil {
		t.Fatalf("target removed too: %v", err)
	}
}

func TestQuarantineInstallation(t *testing.T) {
	roots := fixtureRoots(t)
	install := filepath.Join(roots.CodexDir, "skills", "install")
	write(t, filepath.Join(install, "SKILL.md"), "payload")
	write(t, filepath.Join(install, "file.txt"), "payload")
	item := findItemByName(t, roots, "codex", "install")
	result, err := Apply(roots, item.ID, ChangeRemoveInstallation, itemRevision(t, roots, item), "88888888-8888-8888-8888-888888888888", nil)
	if err != nil {
		t.Fatal(err)
	}
	recovery, _ := result["recovery"].(string)
	if recovery == "" || !strings.Contains(recovery, "removed-tools") {
		t.Fatalf("recovery: %#v", result)
	}
	if _, err := os.Stat(filepath.Join(recovery, "file.txt")); err != nil {
		t.Fatalf("quarantined file missing: %v", err)
	}
	if _, err := os.Lstat(install); !os.IsNotExist(err) {
		t.Fatalf("original still present: %v", err)
	}
	// destination collision for a second item under the same operation
	second := filepath.Join(roots.CodexDir, "skills", "install2")
	write(t, filepath.Join(second, "SKILL.md"), "payload")
	item = findItemByName(t, roots, "codex", "install2")
	if _, err := Apply(roots, item.ID, ChangeRemoveInstallation, itemRevision(t, roots, item), "88888888-8888-8888-8888-888888888888", nil); err == nil {
		t.Fatal("expected destination-exists refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-destination-exists" {
		t.Fatalf("unexpected code: %v", err)
	}
}

func TestOwnershipProofRejectsSymlinksAndSharedOrigins(t *testing.T) {
	roots := fixtureRoots(t)
	install := filepath.Join(roots.CodexDir, "skills", "install")
	write(t, filepath.Join(install, "SKILL.md"), "payload")
	write(t, filepath.Join(install, "file.txt"), "payload")
	if err := os.Symlink(filepath.Join(install, "file.txt"), filepath.Join(install, "link")); err != nil {
		t.Fatal(err)
	}
	if err := ownershipProof(roots, install); err == nil {
		t.Fatal("expected symlink refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-symlink" {
		t.Fatalf("unexpected code: %v", err)
	}
	if err := os.Remove(filepath.Join(install, "link")); err != nil {
		t.Fatal(err)
	}
	shared := filepath.Join(roots.OpenCodeDir, "plugin", "alias")
	if err := os.Symlink(install, shared); err != nil {
		t.Fatal(err)
	}
	if err := ownershipProof(roots, install); err == nil {
		t.Fatal("expected shared-origin refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-shared-origin" {
		t.Fatalf("unexpected code: %v", err)
	}
	if err := ownershipProof(roots, filepath.Join(roots.ClaudeDir, "settings.json")); err == nil {
		t.Fatal("expected outside-scope refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-outside-scope" {
		t.Fatalf("unexpected code: %v", err)
	}
}

func TestReconcileWithExistingOperationBackup(t *testing.T) {
	roots := fixtureRoots(t)
	writeMinimalSettings(t, roots, strings.Repeat("a", 32), 0o600)
	operation := "99999999-9999-9999-9999-999999999999"
	write(t, filepath.Join(roots.JaxOS, "agent-settings.json.bak-"+operation), "older")
	pair, err := currentPair(roots)
	if err != nil {
		t.Fatal(err)
	}
	result, err := Reconcile(roots, pair, operation)
	if err != nil {
		t.Fatalf("reconcile failed: %v", err)
	}
	if result["effect"] != "published" {
		t.Fatalf("result: %#v", result)
	}
	backups, err := filepath.Glob(filepath.Join(roots.JaxOS, "agent-settings.json.bak-*"))
	if err != nil || len(backups) < 2 {
		t.Fatalf("expected fresh backup: %#v %v", backups, err)
	}
}

func currentPair(roots Roots) (RevisionPair, error) {
	pair, err := agentsettings.CurrentRevisionPair(pathsFor(roots))
	if err != nil {
		return RevisionPair{}, err
	}
	return RevisionPair{Settings: pair.Settings, Sources: pair.Sources}, nil
}
