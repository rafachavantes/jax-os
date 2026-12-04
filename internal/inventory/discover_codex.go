package inventory

import (
	"path/filepath"
	"sort"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func snapshotCodex(roots Roots) ([]Item, error) {
	path := filepath.Join(roots.CodexDir, "config.toml")
	configText, err := readText(path)
	if err != nil {
		return nil, err
	}
	var doc map[string]any
	if configText != nil {
		doc, err = configedit.ParseCodexTOML(*configText)
		if err != nil {
			return nil, err
		}
	}
	items := []Item{}
	plugins, ok := doc["plugins"].(map[string]any)
	if doc["plugins"] != nil && !ok {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	pluginIDs := []string{}
	seenPlugins := map[string]bool{}
	if configText != nil {
		for _, id := range configedit.CodexPluginIDs(*configText) {
			if !seenPlugins[id] {
				seenPlugins[id] = true
				pluginIDs = append(pluginIDs, id)
			}
		}
	}
	extraIDs := []string{}
	for id := range plugins {
		if !seenPlugins[id] {
			extraIDs = append(extraIDs, id)
		}
	}
	sort.Strings(extraIDs)
	pluginIDs = append(pluginIDs, extraIDs...)
	for _, id := range pluginIDs {
		value, ok := plugins[id].(map[string]any)
		if !ok {
			return nil, configedit.Refuse("inventory-format-unsupported")
		}
		enabled := false
		hasEnabled := false
		if raw, present := value["enabled"]; present {
			flag, ok := raw.(bool)
			if !ok {
				return nil, configedit.Refuse("inventory-format-unsupported")
			}
			enabled = flag
			hasEnabled = true
		}
		item := newItem(ExecutorCodex, KindPlugin, id, id)
		item.Path = path
		item.Origin = "config"
		if hasEnabled && enabled {
			item.State = "enabled"
			item.Capabilities["disable"] = available()
			item.Capabilities["enable"] = unavailable("already-enabled")
		} else {
			item.State = "disabled"
			item.Capabilities["disable"] = unavailable("already-disabled")
			item.Capabilities["enable"] = available()
		}
		items = append(items, item)
	}
	var entries []map[string]any
	if skills, ok := doc["skills"].(map[string]any); ok {
		if raw, present := skills["config"]; present {
			switch list := raw.(type) {
			case []map[string]any:
				entries = list
			case []any:
				for _, item := range list {
					row, ok := item.(map[string]any)
					if !ok {
						return nil, configedit.Refuse("inventory-format-unsupported")
					}
					entries = append(entries, row)
				}
			default:
				return nil, configedit.Refuse("inventory-format-unsupported")
			}
		}
	}
	for _, entry := range entries {
		pathSel, hasPath := entry["path"]
		nameSel, hasName := entry["name"]
		if hasPath {
			if _, ok := pathSel.(string); !ok {
				return nil, configedit.Refuse("inventory-format-unsupported")
			}
		}
		if hasName {
			if _, ok := nameSel.(string); !ok {
				return nil, configedit.Refuse("inventory-format-unsupported")
			}
		}
		if !hasPath && !hasName {
			continue
		}
		enabled, hasEnabled := entry["enabled"].(bool)
		if _, present := entry["enabled"]; present && !hasEnabled {
			return nil, configedit.Refuse("inventory-format-unsupported")
		}
		if hasPath {
			canonical := pathSel.(string)
			item := newItem(ExecutorCodex, KindSkill, canonical, filepath.Base(canonical))
			item.Path = canonical
			item.Origin = "config-path"
			target := canonical
			item.CanonicalTarget = &target
			disabled := hasEnabled && !enabled
			if disabled {
				item.State = "disabled"
				item.Capabilities["disable"] = unavailable("already-disabled")
				item.Capabilities["enable"] = unavailable("no-managed-state")
			} else {
				item.State = "enabled"
				item.Capabilities["disable"] = available()
				if hasEnabled {
					item.Capabilities["enable"] = unavailable("already-enabled")
				} else {
					item.Capabilities["enable"] = available()
				}
			}
			items = append(items, item)
		} else {
			item := newItem(ExecutorCodex, KindSkill, nameSel.(string), nameSel.(string))
			item.Path = ""
			item.Origin = "config-name"
			if hasEnabled && !enabled {
				item.State = "disabled"
			} else {
				item.State = "enabled"
			}
			items = append(items, item)
		}
	}
	joined, consumed, err := joinCodexDirSkills(roots, items)
	if err != nil {
		return nil, err
	}
	filtered := []Item{}
	for _, item := range items {
		if item.Kind == KindSkill && item.Origin == "config-path" && consumed[item.Registration] {
			continue
		}
		filtered = append(filtered, item)
	}
	filtered = append(filtered, joined...)
	agents, err := scanAgentDir(ExecutorCodex, filepath.Join(roots.CodexDir, "agents"))
	if err != nil {
		return nil, err
	}
	return append(filtered, agents...), nil
}

func joinCodexDirSkills(roots Roots, items []Item) ([]Item, map[string]bool, error) {
	byPath := map[string]Item{}
	for _, item := range items {
		if item.Kind == KindSkill && item.Origin == "config-path" {
			byPath[item.Registration] = item
		}
	}
	scanned, err := scanSkillDirs(ExecutorCodex, filepath.Join(roots.CodexDir, "skills"), nil)
	if err != nil {
		return nil, nil, err
	}
	joined := []Item{}
	consumed := map[string]bool{}
	for _, item := range scanned {
		canonical := item.Registration + "/SKILL.md"
		entry, ok := byPath[canonical]
		if item.Origin == "independent" && ok {
			consumed[canonical] = true
			item.Origin = "config-path"
			target := canonical
			item.CanonicalTarget = &target
			item.State = entry.State
			item.Capabilities = entry.Capabilities
		}
		joined = append(joined, item)
	}
	return joined, consumed, nil
}
