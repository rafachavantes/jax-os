package inventory

import (
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

var (
	hex64RE = regexp.MustCompile(`^[0-9a-f]{64}$`)
	uuidRE  = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
)

var capabilityRefusals = map[string]string{
	"already-disabled":       "inventory-already-settled",
	"already-enabled":        "inventory-already-settled",
	"no-managed-state":       "inventory-no-managed-state",
	"unsupported":            "inventory-unsupported",
	"duplicate-registration": "inventory-unsupported",
}

func asMap(value any) map[string]any {
	obj, _ := value.(map[string]any)
	return obj
}

func findItem(roots Roots, itemID string) (Item, Executor, error) {
	if !hex64RE.MatchString(itemID) {
		return Item{}, "", configedit.Refuse("inventory-malformed")
	}
	snapshot := Snapshot(roots)
	unavailable := ""
	for _, name := range []string{"claude", "codex", "opencode", "agy"} {
		bucket := snapshot.Executors[name]
		if !bucket.OK {
			if bucket.Error != nil {
				unavailable = *bucket.Error
			}
			continue
		}
		for _, item := range bucket.Items {
			if item.ID == itemID {
				return item, Executor(name), nil
			}
		}
	}
	if unavailable != "" {
		return Item{}, "", configedit.Refuse("inventory-source-unavailable")
	}
	return Item{}, "", configedit.Refuse("inventory-item-unknown")
}

func requireCapability(item Item, change Change) error {
	capability, ok := item.Capabilities[string(change)]
	if ok && capability.Available {
		return nil
	}
	reason := ""
	if capability.Reason != nil {
		reason = *capability.Reason
	}
	if code, exists := capabilityRefusals[reason]; exists {
		return configedit.Refuse(code)
	}
	return configedit.Refuse("inventory-unsupported")
}

func requireEnable(roots Roots, item Item, provenance any) error {
	if capability, ok := item.Capabilities["enable"]; ok && capability.Available {
		return nil
	}
	prov := asMap(provenance)
	reason := ""
	if capability, ok := item.Capabilities["enable"]; ok && capability.Reason != nil {
		reason = *capability.Reason
	}
	if item.Kind != KindSkill {
		if code, exists := capabilityRefusals[reason]; exists {
			return configedit.Refuse(code)
		}
		return configedit.Refuse("inventory-unsupported")
	}
	selector, _ := prov["selector"].(string)
	_, hasContainer := prov["container"]
	if selector == "" && !hasContainer {
		if code, exists := capabilityRefusals[reason]; exists {
			return configedit.Refuse(code)
		}
		return configedit.Refuse("inventory-no-managed-state")
	}
	if digest, ok := prov["digest"].(string); ok && digest != "" {
		if ManagedDisableDigest(roots, item.Executor, KindSkill, item.Registration) != digest {
			return configedit.Refuse("inventory-source-changed")
		}
	}
	return nil
}

func codexSkillPath(item Item) string {
	if strings.HasSuffix(item.Registration, "/SKILL.md") {
		return item.Registration
	}
	return item.Registration + "/SKILL.md"
}

func codexSkillEntries(doc map[string]any) []map[string]any {
	skills, _ := doc["skills"].(map[string]any)
	if skills == nil {
		return nil
	}
	switch list := skills["config"].(type) {
	case []map[string]any:
		return list
	case []any:
		out := []map[string]any{}
		for _, item := range list {
			if row, ok := item.(map[string]any); ok {
				out = append(out, row)
			}
		}
		return out
	}
	return nil
}

func disableRestoration(roots Roots, item Item) any {
	switch item.Executor {
	case ExecutorClaude:
		doc, err := parseJSONFile(filepath.Join(roots.ClaudeDir, "settings.json"))
		if err != nil {
			return nil
		}
		overrides, _ := doc["skillOverrides"].(map[string]any)
		if item.Origin == "skill-override" {
			prior := overrides[item.Registration]
			selector := item.Registration
			return map[string]any{"selector": selector, "prior": prior, "priorPresent": prior != nil}
		}
		if item.Origin == "independent" {
			prior := overrides[item.Name]
			return map[string]any{"selector": item.Name, "prior": prior, "priorPresent": prior != nil}
		}
		return nil
	case ExecutorCodex:
		if item.Origin != "config-path" && item.Origin != "independent" {
			return nil
		}
		doc, err := parseTOMLFile(filepath.Join(roots.CodexDir, "config.toml"))
		if err != nil {
			doc = map[string]any{}
		}
		canonical := codexSkillPath(item)
		for _, entry := range codexSkillEntries(doc) {
			if path, _ := entry["path"].(string); path != canonical {
				continue
			}
			prior, present := entry["enabled"]
			return map[string]any{"selector": canonical, "prior": prior, "priorPresent": present}
		}
		skills, _ := doc["skills"].(map[string]any)
		_, hasConfig := skills["config"]
		return map[string]any{
			"selector": canonical, "prior": nil, "priorPresent": false,
			"createdEntry": true, "createdContainer": !hasConfig, "createdRoot": skills == nil,
		}
	case ExecutorOpenCode:
		items, _, err := snapshotOpenCode(roots)
		if err != nil {
			return nil
		}
		for _, candidate := range items {
			if candidate.Kind == KindSkill && candidate.Name == item.Name {
				text, err := loadOpenCodeText(roots)
				if err != nil || text == nil {
					return nil
				}
				ordered, err := configedit.ParseJSONObjectOrdered(*text, true)
				if err != nil {
					return nil
				}
				return disableRestorationFromOrdered(ordered, item.Name)
			}
		}
		return nil
	}
	return nil
}

func loadOpenCodeText(roots Roots) (*string, error) {
	overlayPath := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
	overlay, err := readText(overlayPath)
	if err != nil {
		return nil, err
	}
	if overlay != nil {
		return overlay, nil
	}
	return readText(filepath.Join(roots.OpenCodeDir, "opencode.json"))
}
