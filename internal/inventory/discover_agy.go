package inventory

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func snapshotAgy(roots Roots) ([]Item, error) {
	items := []Item{}
	for _, root := range []string{filepath.Join(roots.AgentsDir, "skills"), filepath.Join(roots.AgyDir, "skills")} {
		scanned, err := scanSkillDirs(ExecutorAgy, root, nil)
		if err != nil {
			return nil, err
		}
		items = append(items, scanned...)
	}
	config, err := parseJSONFile(filepath.Join(roots.AgyDir, "config.json"))
	if err != nil {
		return nil, err
	}
	pluginsConfig, ok := config["plugins"].(map[string]any)
	if config["plugins"] != nil && !ok {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	pluginRoot := filepath.Join(roots.AgyDir, "plugins")
	if info, err := os.Stat(pluginRoot); err == nil && info.IsDir() {
		names, err := children(pluginRoot, nil)
		if err != nil {
			return nil, err
		}
		for _, name := range names {
			if strings.HasPrefix(name, ".") {
				continue
			}
			dir := filepath.Join(pluginRoot, name)
			info, err := os.Stat(dir)
			if err != nil || !info.IsDir() {
				continue
			}
			manifestText, err := readText(filepath.Join(dir, "plugin.json"))
			if err != nil {
				return nil, err
			}
			if manifestText == nil {
				continue
			}
			manifest, err := parseJSONText(manifestText)
			if err != nil {
				return nil, err
			}
			override, _ := pluginsConfig[name].(map[string]any)
			if pluginsConfig[name] != nil && override == nil {
				return nil, configedit.Refuse("inventory-format-unsupported")
			}
			var enabled *bool
			if override != nil {
				if value, present := override["enabled"]; present {
					flag, ok := value.(bool)
					if !ok {
						return nil, configedit.Refuse("inventory-format-unsupported")
					}
					enabled = &flag
				}
			}
			if enabled == nil {
				value := manifest["disabled"] != true
				enabled = &value
			}
			displayName := name
			if text, ok := manifest["name"].(string); ok && text != "" {
				displayName = text
			}
			description, _ := manifest["description"].(string)
			item := newItem(ExecutorAgy, KindPlugin, name, displayName)
			item.Path = dir
			item.Origin = "config"
			item.Description = description
			if *enabled {
				item.State = "enabled"
			} else {
				item.State = "disabled"
			}
			items = append(items, item)
		}
	}
	for i := range items {
		items[i].Capabilities = map[string]Capability{}
	}
	return items, nil
}
