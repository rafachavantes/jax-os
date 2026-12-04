package inventory

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

const (
	nativeCap        = 1024 * 1024
	ownershipWalkCap = 4096
	descriptionCap   = 512
)

var (
	versionRE         = regexp.MustCompile(`^\d+(\.\d+){1,3}$`)
	claudeOverride    = map[string]bool{"on": true, "name-only": true, "user-invocable-only": true, "off": true}
	openCodePolicy    = map[string]bool{"allow": true, "ask": true, "deny": true}
	localPluginSuffix = map[string]bool{".js": true, ".ts": true, ".tsx": true}
)

func readBytes(path string) ([]byte, error) {
	raw, err := configedit.ReadFileCapped(path, nativeCap, "inventory")
	return raw, err
}

func readText(path string) (*string, error) {
	raw, err := readBytes(path)
	if err != nil || raw == nil {
		return nil, err
	}
	if !utf8.Valid(raw) {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	text := string(raw)
	return &text, nil
}

func parseJSONText(text *string) (map[string]any, error) {
	if text == nil {
		return nil, nil
	}
	return configedit.ParseJSONObject(*text, true)
}

func parseJSONFile(path string) (map[string]any, error) {
	text, err := readText(path)
	if err != nil {
		return nil, err
	}
	doc, err := parseJSONText(text)
	if err != nil {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	return doc, nil
}

func parseTOMLFile(path string) (map[string]any, error) {
	text, err := readText(path)
	if err != nil {
		return nil, err
	}
	if text == nil {
		return nil, nil
	}
	return configedit.ParseCodexTOML(*text)
}

func children(path string, keep func(string, os.FileInfo) bool) ([]string, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, configedit.Refuse("inventory-permissions")
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		info, err := entry.Info()
		if err != nil {
			return nil, configedit.Refuse("inventory-permissions")
		}
		if keep != nil && !keep(entry.Name(), info) {
			continue
		}
		names = append(names, entry.Name())
	}
	sort.Strings(names)
	if len(names) > ownershipWalkCap {
		return nil, configedit.Refuse("inventory-too-large")
	}
	return names, nil
}

func orderedKeys(ordered configedit.Object, key string) []string {
	value, ok := configedit.ObjectGet(ordered, key)
	if !ok {
		return nil
	}
	obj, ok := value.(configedit.Object)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(obj))
	for _, entry := range obj {
		out = append(out, entry.Key)
	}
	return out
}

func newItem(executor Executor, kind Kind, registration, name string) Item {
	return Item{
		ID:           itemID(executor, kind, registration),
		Executor:     executor,
		Kind:         kind,
		Registration: registration,
		Name:         name,
		Scope:        "user",
		Origin:       "native",
		State:        "unknown",
		Capabilities: map[string]Capability{},
	}
}

func itemID(executor Executor, kind Kind, registration string) string {
	sum := sha256.Sum256([]byte(string(executor) + "\x1f" + string(kind) + "\x1f" + registration))
	return hex.EncodeToString(sum[:])
}

func truncateRunes(value string, limit int) string {
	runes := []rune(value)
	if len(runes) <= limit {
		return value
	}
	return string(runes[:limit])
}

func frontmatterDescription(text *string) string {
	if text == nil {
		return ""
	}
	source := truncateRunes(*text, 8192)
	re := regexp.MustCompile(`(?s)^---\r?\n(.*?)\r?\n---(?:\r?\n|$)`)
	match := re.FindStringSubmatch(source)
	if match == nil {
		return ""
	}
	for _, line := range strings.Split(match[1], "\n") {
		index := strings.Index(line, ": ")
		if index > 0 && strings.TrimSpace(line[:index]) == "description" {
			return truncateRunes(strings.TrimSpace(line[index+2:]), descriptionCap)
		}
	}
	return ""
}

func scanSkillDirs(executor Executor, root string, overrides map[string]string) ([]Item, error) {
	items := []Item{}
	info, err := os.Stat(root)
	if err != nil || !info.IsDir() {
		return items, nil
	}
	names, err := children(root, nil)
	if err != nil {
		return nil, err
	}
	for _, name := range names {
		if strings.HasPrefix(name, ".") {
			continue
		}
		path := filepath.Join(root, name)
		link, err := os.Lstat(path)
		if err != nil {
			return nil, configedit.Refuse("inventory-permissions")
		}
		if link.Mode()&os.ModeSymlink != 0 {
			target, _ := os.Readlink(path)
			state := "enabled"
			if _, err := os.Stat(path); err != nil {
				state = "broken"
			}
			item := newItem(executor, KindSkill, path, name)
			item.Path = path
			item.Origin = "registration-link"
			item.State = state
			item.CanonicalTarget = &target
			if state == "enabled" {
				item.Capabilities["remove-registration"] = available()
			}
			items = append(items, item)
			continue
		}
		if !link.IsDir() {
			continue
		}
		skillMD := filepath.Join(path, "SKILL.md")
		if mdInfo, err := os.Stat(skillMD); err != nil || !mdInfo.Mode().IsRegular() {
			continue
		}
		registration := path
		override := ""
		if overrides != nil {
			override = overrides[name]
		}
		state := "enabled"
		disabled := false
		switch override {
		case "off":
			state, disabled = "disabled", true
		case "name-only", "user-invocable-only":
			state = "restricted"
		}
		descriptionText, err := readText(skillMD)
		if err != nil {
			return nil, err
		}
		item := newItem(executor, KindSkill, registration, name)
		item.Path = path
		item.Origin = "independent"
		item.Description = frontmatterDescription(descriptionText)
		item.State = state
		if disabled {
			item.Capabilities["disable"] = unavailable("already-disabled")
			item.Capabilities["enable"] = unavailable("no-managed-state")
		} else {
			item.Capabilities["disable"] = available()
		}
		item.Capabilities["remove-installation"] = available()
		items = append(items, item)
	}
	return items, nil
}

func scanAgentDir(executor Executor, root string) ([]Item, error) {
	items := []Item{}
	info, err := os.Stat(root)
	if err != nil || !info.IsDir() {
		return items, nil
	}
	names, err := children(root, nil)
	if err != nil {
		return nil, err
	}
	for _, name := range names {
		if strings.HasPrefix(name, ".") || !strings.HasSuffix(name, ".md") {
			continue
		}
		path := filepath.Join(root, name)
		info, err := os.Stat(path)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		text, err := readText(path)
		if err != nil {
			return nil, err
		}
		item := newItem(executor, KindAgent, path, strings.TrimSuffix(name, ".md"))
		item.Path = path
		item.Origin = "local-agent"
		item.Description = frontmatterDescription(text)
		item.State = "enabled"
		items = append(items, item)
	}
	return items, nil
}

func boolMap(doc map[string]any, key string) (map[string]any, error) {
	value, ok := doc[key]
	if !ok || value == nil {
		return map[string]any{}, nil
	}
	obj, ok := value.(map[string]any)
	if !ok {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	return obj, nil
}

// Snapshot discovers every executor bucket, isolating per-app failures.
func Snapshot(roots Roots) Data {
	data := Data{Executors: map[string]Bucket{}, Recovery: []Recovery{}}
	for _, name := range []string{"claude", "codex", "opencode", "agy"} {
		var items []Item
		var err error
		var loading []string
		switch name {
		case "claude":
			items, err = snapshotClaude(roots)
		case "codex":
			items, err = snapshotCodex(roots)
		case "opencode":
			items, loading, err = snapshotOpenCode(roots)
		case "agy":
			items, err = snapshotAgy(roots)
		}
		if err != nil {
			code := "inventory-helper-failed"
			if refusal, ok := configedit.CodeOf(err); ok {
				code = refusal
			}
			text := code
			data.Executors[name] = Bucket{OK: false, Error: &text, Items: []Item{}}
			continue
		}
		bucket := Bucket{OK: true, Items: items}
		if name == "codex" {
			bucket.Unsupported = []string{"agent"}
		}
		if name == "opencode" {
			bucket.LoadingSources = loading
		}
		data.Executors[name] = bucket
	}
	return data
}
