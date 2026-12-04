package configedit

import (
	"strings"
	"testing"
)

func TestEditCodexPluginEnabledPreservesComments(t *testing.T) {
	src := `# top comment
[plugins."foo@bar"]
# inner
enabled = true
other = 1
`
	text, prior, err := EditCodexPluginEnabled(src, "foo@bar", false)
	if err != nil {
		t.Fatal(err)
	}
	if !prior {
		t.Fatalf("prior should be true")
	}
	if !strings.Contains(text, "# top comment") || !strings.Contains(text, "# inner") || !strings.Contains(text, "other = 1") {
		t.Fatalf("comments/keys lost: %q", text)
	}
	doc, err := ParseCodexTOML(text)
	if err != nil {
		t.Fatal(err)
	}
	plugins := doc["plugins"].(map[string]any)
	entry := plugins["foo@bar"].(map[string]any)
	if entry["enabled"] != false {
		t.Fatalf("enabled not false: %#v", entry)
	}
}

func TestEditCodexSkillRoundTrip(t *testing.T) {
	src := `[skills]
# keep
[[skills.config]]
path = "/home/u/.codex/skills/one/SKILL.md"
enabled = true
`
	text, prov, err := EditCodexSkillEnabled(src, "/home/u/.codex/skills/one/SKILL.md", false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if prov["prior"] != true {
		t.Fatalf("prior: %#v", prov)
	}
	if !strings.Contains(text, "# keep") {
		t.Fatalf("comment lost")
	}
	restored, _, err := EditCodexSkillEnabled(text, "/home/u/.codex/skills/one/SKILL.md", true, prov)
	if err != nil {
		t.Fatal(err)
	}
	doc, err := ParseCodexTOML(restored)
	if err != nil {
		t.Fatal(err)
	}
	entries := doc["skills"].(map[string]any)["config"].([]map[string]any)
	if entries[0]["enabled"] != true {
		t.Fatalf("not restored: %#v", entries)
	}
}

func TestEditCodexSkillCreatesAndRemovesEntry(t *testing.T) {
	src := "[other]\nx = 1\n"
	text, prov, err := EditCodexSkillEnabled(src, "/tmp/skills/a/SKILL.md", false, map[string]any{"selector": "/tmp/skills/a/SKILL.md"})
	if err != nil {
		t.Fatal(err)
	}
	if prov["createdEntry"] != true || prov["createdRoot"] != true {
		t.Fatalf("provenance: %#v", prov)
	}
	if !strings.Contains(text, "[[skills.config]]") {
		t.Fatalf("entry not created: %q", text)
	}
	restored, _, err := EditCodexSkillEnabled(text, "/tmp/skills/a/SKILL.md", true, prov)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(restored, "[[skills.config]]") || strings.Contains(restored, "[skills]") {
		t.Fatalf("created entry not removed: %q", restored)
	}
	if !strings.Contains(restored, "[other]") {
		t.Fatalf("unrelated table lost: %q", restored)
	}
}
