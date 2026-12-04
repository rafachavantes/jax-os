package inventory

import (
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func snapshotOpenCode(roots Roots) ([]Item, []string, error) {
	basePath := filepath.Join(roots.OpenCodeDir, "opencode.json")
	overlayPath := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
	overlayText, err := readText(overlayPath)
	if err != nil {
		return nil, nil, err
	}
	baseText, err := readText(basePath)
	if err != nil {
		return nil, nil, err
	}
	var doc map[string]any
	var chosen *string
	sourcePath := basePath
	present := []string{}
	if overlayText != nil {
		doc, err = parseJSONText(overlayText)
		chosen = overlayText
		sourcePath = overlayPath
		present = []string{"opencode.jsonc"}
	} else if baseText != nil {
		doc, err = parseJSONText(baseText)
		chosen = baseText
		present = []string{"opencode.json"}
	} else {
		doc = map[string]any{}
	}
	if err != nil {
		return nil, nil, err
	}
	var ordered configedit.Object
	if chosen != nil {
		ordered, _ = configedit.ParseJSONObjectOrdered(*chosen, true)
	}
	items := []Item{}
	if plugins, ok := doc["plugin"]; ok && plugins != nil {
		list, ok := plugins.([]any)
		if !ok {
			return nil, nil, configedit.Refuse("inventory-format-unsupported")
		}
		counts := map[string]int{}
		order := []string{}
		for _, entry := range list {
			text, ok := entry.(string)
			if !ok {
				return nil, nil, configedit.Refuse("inventory-format-unsupported")
			}
			if counts[text] == 0 {
				order = append(order, text)
			}
			counts[text]++
		}
		for _, entry := range order {
			unique := counts[entry] == 1
			item := newItem(ExecutorOpenCode, KindPlugin, entry, entry)
			item.Path = sourcePath
			item.Origin = "config-array"
			item.State = "enabled"
			if unique {
				item.Capabilities["remove-registration"] = available()
			} else {
				item.Capabilities["remove-registration"] = unavailable("duplicate-registration")
			}
			items = append(items, item)
		}
	}
	policyMap := map[string]string{}
	if permission, ok := doc["permission"].(map[string]any); ok {
		if policy, ok := permission["skill"].(map[string]any); ok {
			names := []string{}
			if permissionOrdered, ok := configedit.ObjectGet(ordered, "permission"); ok {
				if permissionObj, ok := permissionOrdered.(configedit.Object); ok {
					if skillOrdered, ok := configedit.ObjectGet(permissionObj, "skill"); ok {
						if skillObj, ok := skillOrdered.(configedit.Object); ok {
							for _, entry := range skillObj {
								names = append(names, entry.Key)
							}
						}
					}
				}
			}
			if names == nil {
				for name := range policy {
					names = append(names, name)
				}
				sort.Strings(names)
			}
			for _, name := range names {
				if name == "*" {
					continue
				}
				value, ok := policy[name].(string)
				if !ok || !openCodePolicy[value] {
					continue
				}
				policyMap[name] = value
				state := map[string]string{"allow": "enabled", "ask": "restricted", "deny": "disabled"}[value]
				item := newItem(ExecutorOpenCode, KindSkill, name, name)
				item.Path = sourcePath
				item.Origin = "permission-map"
				item.State = state
				if value != "deny" {
					item.Capabilities["disable"] = available()
				} else {
					item.Capabilities["disable"] = unavailable("already-disabled")
				}
				item.Capabilities["enable"] = unavailable("no-managed-state")
				items = append(items, item)
			}
		}
	}
	skills, err := scanSkillDirs(ExecutorOpenCode, filepath.Join(roots.OpenCodeDir, "skills"), nil)
	if err != nil {
		return nil, nil, err
	}
	consumed := map[string]bool{}
	for i := range skills {
		policy, ok := policyMap[skills[i].Name]
		if !ok {
			continue
		}
		consumed[skills[i].Name] = true
		skills[i].State = map[string]string{"allow": "enabled", "ask": "restricted", "deny": "disabled"}[policy]
		if policy != "deny" {
			skills[i].Capabilities["disable"] = available()
		} else {
			skills[i].Capabilities["disable"] = unavailable("already-disabled")
		}
		skills[i].Capabilities["enable"] = unavailable("no-managed-state")
	}
	filtered := items[:0]
	for _, item := range items {
		if item.Origin == "permission-map" && consumed[item.Name] {
			continue
		}
		filtered = append(filtered, item)
	}
	items = filtered
	items = append(items, skills...)
	agents, err := scanAgentDir(ExecutorOpenCode, filepath.Join(roots.OpenCodeDir, "agents"))
	if err != nil {
		return nil, nil, err
	}
	items = append(items, agents...)
	locals, err := scanLocalPlugins(roots, sourcePath)
	if err != nil {
		return nil, nil, err
	}
	items = append(items, locals...)
	return items, present, nil
}

func scanLocalPlugins(roots Roots, sourcePath string) ([]Item, error) {
	items := []Item{}
	root := filepath.Join(roots.OpenCodeDir, "plugin")
	info, err := os.Stat(root)
	if err != nil || !info.IsDir() {
		return items, nil
	}
	names, err := children(root, nil)
	if err != nil {
		return nil, err
	}
	for _, name := range names {
		path := filepath.Join(root, name)
		info, err := os.Lstat(path)
		if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			continue
		}
		if !localPluginSuffix[strings.ToLower(filepath.Ext(name))] {
			continue
		}
		item := newItem(ExecutorOpenCode, KindPlugin, path, name)
		item.Path = path
		item.Origin = "local-file"
		item.State = "enabled"
		item.Capabilities["remove-installation"] = available()
		items = append(items, item)
	}
	return items, nil
}
