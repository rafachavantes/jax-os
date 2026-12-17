package inventory

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func TestOpenCodePermissionOrderPreserved(t *testing.T) {
	roots := fixtureRoots(t)
	writeMinimalSettings(t, roots, strings.Repeat("b", 32), 0o600)
	write(t, filepath.Join(roots.OpenCodeDir, "opencode.jsonc"), `{
  // ordered fixture
  "permission": {"skill": {"*": "allow", "target": "ask", "private-*": "deny"}}
}
`)
	item := findItemByName(t, roots, "opencode", "target")
	revision := itemRevision(t, roots, item)
	result, err := Apply(roots, item.ID, ChangeDisable, revision, "cccccccc-cccc-4ccc-8ccc-cccccccccccc", nil)
	if err != nil {
		t.Fatal(err)
	}
	policyKeys := func() []string {
		raw := readString(t, filepath.Join(roots.OpenCodeDir, "opencode.jsonc"))
		ordered, err := configedit.ParseJSONObjectOrdered(raw, true)
		if err != nil {
			t.Fatal(err)
		}
		permission, _ := configedit.ObjectGet(ordered, "permission")
		permissionObj, _ := permission.(configedit.Object)
		skill, _ := configedit.ObjectGet(permissionObj, "skill")
		skillObj, _ := skill.(configedit.Object)
		keys := []string{}
		for _, entry := range skillObj {
			keys = append(keys, entry.Key)
		}
		return keys
	}
	if keys := policyKeys(); strings.Join(keys, ",") != "*,private-*,target" {
		t.Fatalf("disable order: %#v", keys)
	}
	item = findItemByName(t, roots, "opencode", "target")
	if _, err := Apply(roots, item.ID, ChangeEnable, itemRevision(t, roots, item), "dddddddd-dddd-4ddd-8ddd-dddddddddddd", result["provenance"]); err != nil {
		t.Fatal(err)
	}
	if keys := policyKeys(); strings.Join(keys, ",") != "*,target,private-*" {
		t.Fatalf("restore order: %#v", keys)
	}
}

func TestOpenCodeApplyRefusesStaleRevision(t *testing.T) {
	roots := fixtureRoots(t)
	writeMinimalSettings(t, roots, strings.Repeat("e", 32), 0o600)
	item := findItemByName(t, roots, "opencode", "asked")
	revision := itemRevision(t, roots, item)
	path := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
	write(t, path, `{
  // changed externally
  "plugin": ["pkg@1.2.3", "./local.ts"],
  "permission": {"skill": {"denied": "deny", "asked": "allow"}}
}
`)
	before := readString(t, path)
	if _, err := Apply(roots, item.ID, ChangeDisable, revision, "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee", nil); err == nil {
		t.Fatal("expected stale revision refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-source-changed" {
		t.Fatalf("unexpected code: %v", err)
	}
	if after := readString(t, path); after != before {
		t.Fatalf("file changed on stale refusal: %s", after)
	}
}

func TestOpenCodeApplyRefusesExternalEditBeforeLockedLoad(t *testing.T) {
	external := `{
  // external edit after prepare and before locked LoadSources
  "plugin": ["pkg@1.2.3", "./local.ts"],
  "permission": {"skill": {"denied": "deny", "asked": "allow"}}
}
`
	cases := []struct {
		name   string
		item   string
		change Change
		opID   string
	}{
		{name: "skill-change", item: "asked", change: ChangeDisable, opID: "12121212-1212-4121-8121-121212121212"},
		{name: "remove-plugin", item: "pkg@1.2.3", change: ChangeRemoveRegistration, opID: "34343434-3434-4343-8343-343434343434"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			roots := fixtureRoots(t)
			writeMinimalSettings(t, roots, strings.Repeat("e", 32), 0o600)
			item := findItemByName(t, roots, "opencode", tc.item)
			revision := itemRevision(t, roots, item)
			if _, err := Prepare(roots, item.ID, tc.change, revision, nil, tc.opID); err != nil {
				t.Fatalf("prepare: %v", err)
			}
			path := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
			openCodeBeforeLoadSources = func() {
				write(t, path, external)
			}
			defer func() { openCodeBeforeLoadSources = nil }()
			if _, err := Apply(roots, item.ID, tc.change, revision, tc.opID, nil); err == nil {
				t.Fatal("expected inventory-source-changed refusal")
			} else if code, _ := configedit.CodeOf(err); code != "inventory-source-changed" {
				t.Fatalf("unexpected code: %v", err)
			}
			if got := readString(t, path); got != external {
				t.Fatalf("external edit was overwritten: %s", got)
			}
			claim, err := configedit.ClaimLock(pathsFor(roots).Lock)
			if err != nil {
				t.Fatalf("lock not reclaimed after refusal: %v", err)
			}
			if err := claim.Close(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestOpenCodeDirectorySkillJoinsPermission(t *testing.T) {
	roots := fixtureRoots(t)
	writeMinimalSettings(t, roots, strings.Repeat("f", 32), 0o600)
	write(t, filepath.Join(roots.OpenCodeDir, "skills", "nameskill", "SKILL.md"), "---\ndescription: Nameskill\n---\n")
	write(t, filepath.Join(roots.OpenCodeDir, "opencode.jsonc"), `{
  // join fixture
  "permission": {"skill": {"nameskill": "ask"}}
}
`)
	count := 0
	var item Item
	for _, candidate := range Snapshot(roots).Executors["opencode"].Items {
		if candidate.Name == "nameskill" {
			count++
			item = candidate
		}
	}
	if count != 1 {
		t.Fatalf("expected a single joined item, got %d", count)
	}
	if item.Origin != "independent" {
		t.Fatalf("unexpected origin: %#v", item)
	}
	result, err := Apply(roots, item.ID, ChangeDisable, itemRevision(t, roots, item), "ffffffff-ffff-4fff-8fff-ffffffffffff", nil)
	if err != nil {
		t.Fatal(err)
	}
	count = 0
	for _, candidate := range Snapshot(roots).Executors["opencode"].Items {
		if candidate.Name == "nameskill" {
			count++
			item = candidate
		}
	}
	if count != 1 || item.State != "disabled" {
		t.Fatalf("joined disabled item: count=%d item=%#v", count, item)
	}
	if _, err := Apply(roots, item.ID, ChangeEnable, itemRevision(t, roots, item), "abababab-abab-4bab-8bab-abababababab", result["provenance"]); err != nil {
		t.Fatal(err)
	}
}

func TestOwnershipProofRecursiveReferenceScan(t *testing.T) {
	roots := fixtureRoots(t)
	target := filepath.Join(roots.CodexDir, "skills", "install")
	write(t, filepath.Join(target, "SKILL.md"), "payload")
	nestedDir := filepath.Join(roots.ClaudeDir, "plugins", "cache", "market", "p", "1.2.0", "skills")
	if err := os.MkdirAll(nestedDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, filepath.Join(nestedDir, "link")); err != nil {
		t.Fatal(err)
	}
	if err := ownershipProof(roots, target); err == nil {
		t.Fatal("expected nested shared-origin refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-shared-origin" {
		t.Fatalf("unexpected code: %v", err)
	}
	if err := os.Remove(filepath.Join(nestedDir, "link")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(target, "SKILL.md"), filepath.Join(nestedDir, "link")); err != nil {
		t.Fatal(err)
	}
	if err := ownershipProof(roots, target); err == nil {
		t.Fatal("expected descendant shared-origin refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-shared-origin" {
		t.Fatalf("unexpected code: %v", err)
	}
}

func TestOwnershipProofFailsClosedOnUnreadableScanDir(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read mode-000 directories")
	}
	roots := fixtureRoots(t)
	target := filepath.Join(roots.CodexDir, "skills", "install")
	write(t, filepath.Join(target, "SKILL.md"), "payload")
	blocked := filepath.Join(roots.OpenCodeDir, "skills", "blocked")
	if err := os.MkdirAll(blocked, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(blocked, 0o000); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chmod(blocked, 0o700) }()
	if err := ownershipProof(roots, target); err == nil {
		t.Fatal("expected fail-closed refusal")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-permissions" {
		t.Fatalf("unexpected code: %v", err)
	}
}

func TestQuarantineFailsClosedOnUnreadableSymlinkTarget(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can traverse mode-000 directories")
	}
	roots := fixtureRoots(t)
	target := filepath.Join(roots.CodexDir, "skills", "install")
	write(t, filepath.Join(target, "SKILL.md"), "---\ndescription: Install\n---\n")

	secretDir := filepath.Join(t.TempDir(), "sealed")
	if err := os.MkdirAll(secretDir, 0o700); err != nil {
		t.Fatal(err)
	}
	hiddenLink := filepath.Join(secretDir, "ref")
	if err := os.Symlink(target, hiddenLink); err != nil {
		t.Fatal(err)
	}
	scanLink := filepath.Join(roots.OpenCodeDir, "skills", "opaque-link")
	if err := os.MkdirAll(filepath.Dir(scanLink), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(hiddenLink, scanLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(secretDir, 0o000); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chmod(secretDir, 0o700) }()

	item := findItemByName(t, roots, "codex", "install")
	revision := itemRevision(t, roots, item)
	if _, err := Apply(roots, item.ID, ChangeRemoveInstallation, revision, "56565656-5656-4565-8565-565656565656", nil); err == nil {
		t.Fatal("expected quarantine to fail closed on unreadable symlink intermediate dir")
	} else if code, _ := configedit.CodeOf(err); code != "inventory-permissions" {
		t.Fatalf("unexpected code: %v", err)
	}
	if _, err := os.Stat(target); err != nil {
		t.Fatalf("target should remain untouched on refusal: %v", err)
	}

	// Replace with a genuinely dangling symlink: EvalSymlinks returns ErrNotExist,
	// so it cannot reference the existing target and quarantine succeeds.
	if err := os.Remove(scanLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(t.TempDir(), "does-not-exist"), scanLink); err != nil {
		t.Fatal(err)
	}
	if err := ownershipProof(roots, target); err != nil {
		t.Fatalf("dangling symlink should be ignored: %v", err)
	}
}

func TestRecoveryAlwaysSerializesAsArray(t *testing.T) {
	roots := fixtureRoots(t)
	data := Snapshot(roots)
	if data.Recovery == nil {
		t.Fatal("recovery must be non-nil")
	}
	encoded, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(encoded), `"recovery":[]`) {
		t.Fatalf("missing empty recovery: %s", encoded)
	}
}

func TestFrontmatterDescriptionRuneSafe(t *testing.T) {
	description := strings.Repeat("—", 600)
	text := "---\ndescription: " + description + "\n---\n"
	got := frontmatterDescription(&text)
	if !utf8.ValidString(got) {
		t.Fatal("invalid UTF-8 description")
	}
	if len([]rune(got)) != descriptionCap {
		t.Fatalf("rune length: %d", len([]rune(got)))
	}
}
