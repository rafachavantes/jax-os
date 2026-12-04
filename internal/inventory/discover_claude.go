package inventory

import (
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"os"
	"path/filepath"
	"sort"
)

type cacheEntry struct {
	pluginDir  string
	versionDir string
}

func versionKey(name string) []int {
	out := []int{}
	for _, part := range strings.Split(name, ".") {
		value := 0
		for _, r := range part {
			if r < '0' || r > '9' {
				value = -1
				break
			}
			value = value*10 + int(r-'0')
		}
		if value < 0 {
			continue
		}
		out = append(out, value)
	}
	return out
}

func selectVersionDir(dirs []string) string {
	numeric := []string{}
	for _, dir := range dirs {
		if versionRE.MatchString(dir) {
			numeric = append(numeric, dir)
		}
	}
	if len(numeric) > 0 {
		sort.Slice(numeric, func(i, j int) bool {
			left, right := versionKey(numeric[i]), versionKey(numeric[j])
			for k := 0; k < len(left) && k < len(right); k++ {
				if left[k] != right[k] {
					return left[k] < right[k]
				}
			}
			return len(left) < len(right)
		})
		return numeric[len(numeric)-1]
	}
	candidates := []string{}
	for _, dir := range dirs {
		if dir != "unknown" {
			candidates = append(candidates, dir)
		}
	}
	if len(candidates) > 0 {
		sort.Strings(candidates)
		return candidates[len(candidates)-1]
	}
	if len(dirs) > 0 {
		sort.Strings(dirs)
		return dirs[0]
	}
	return ""
}

func claudeCacheIndex(roots Roots) (map[string]cacheEntry, error) {
	index := map[string]cacheEntry{}
	cache := filepath.Join(roots.ClaudeDir, "plugins", "cache")
	info, err := os.Stat(cache)
	if err != nil || !info.IsDir() {
		return index, nil
	}
	marketplaces, err := children(cache, nil)
	if err != nil {
		return nil, err
	}
	for _, marketplace := range marketplaces {
		if strings.HasPrefix(marketplace, ".") {
			continue
		}
		marketplacePath := filepath.Join(cache, marketplace)
		if info, err := os.Stat(marketplacePath); err != nil || !info.IsDir() {
			continue
		}
		plugins, err := children(marketplacePath, nil)
		if err != nil {
			return nil, err
		}
		for _, plugin := range plugins {
			if strings.HasPrefix(plugin, ".") {
				continue
			}
			pluginPath := filepath.Join(marketplacePath, plugin)
			if info, err := os.Stat(pluginPath); err != nil || !info.IsDir() {
				continue
			}
			versions, err := children(pluginPath, func(name string, info os.FileInfo) bool {
				return info.IsDir() && !strings.HasPrefix(name, ".")
			})
			if err != nil {
				return nil, err
			}
			selected := selectVersionDir(versions)
			versionDir := ""
			if selected != "" {
				versionDir = filepath.Join(pluginPath, selected)
			}
			index[plugin+"@"+marketplace] = cacheEntry{pluginDir: pluginPath, versionDir: versionDir}
		}
	}
	return index, nil
}

func snapshotClaude(roots Roots) ([]Item, error) {
	settingsPath := filepath.Join(roots.ClaudeDir, "settings.json")
	settingsText, err := readText(settingsPath)
	if err != nil {
		return nil, err
	}
	doc, err := parseJSONText(settingsText)
	if err != nil {
		return nil, err
	}
	var ordered configedit.Object
	if settingsText != nil {
		ordered, _ = configedit.ParseJSONObjectOrdered(*settingsText, true)
	}
	items := []Item{}
	enabled, err := boolMap(doc, "enabledPlugins")
	if err != nil {
		return nil, err
	}
	keys := orderedKeys(ordered, "enabledPlugins")
	if keys == nil {
		for key := range enabled {
			keys = append(keys, key)
		}
		sort.Strings(keys)
	}
	for _, pluginID := range keys {
		value, ok := enabled[pluginID].(bool)
		if !ok {
			return nil, configedit.Refuse("inventory-format-unsupported")
		}
		item := newItem(ExecutorClaude, KindPlugin, pluginID, pluginID)
		item.Path = settingsPath
		item.Origin = "settings"
		if value {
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
	overrides, err := boolMap(doc, "skillOverrides")
	if err != nil {
		return nil, err
	}
	overrideNames := orderedKeys(ordered, "skillOverrides")
	if overrideNames == nil {
		for name := range overrides {
			overrideNames = append(overrideNames, name)
		}
		sort.Strings(overrideNames)
	}
	for _, name := range overrideNames {
		value, ok := overrides[name].(string)
		if !ok || !claudeOverride[value] {
			return nil, configedit.Refuse("inventory-format-unsupported")
		}
		disabled := value == "off"
		item := newItem(ExecutorClaude, KindSkill, name, name)
		item.Path = settingsPath
		item.Origin = "skill-override"
		if disabled {
			item.State = "disabled"
			item.Capabilities["disable"] = unavailable("already-disabled")
			item.Capabilities["enable"] = unavailable("no-managed-state")
		} else {
			item.State = "restricted"
			item.Capabilities["disable"] = available()
			item.Capabilities["enable"] = unavailable("already-enabled")
		}
		items = append(items, item)
	}
	overrideByName := map[string]string{}
	for name, value := range overrides {
		if text, ok := value.(string); ok {
			overrideByName[name] = text
		}
	}
	skills, err := scanSkillDirs(ExecutorClaude, filepath.Join(roots.ClaudeDir, "skills"), overrideByName)
	if err != nil {
		return nil, err
	}
	items = append(items, skills...)
	cacheIndex, err := claudeCacheIndex(roots)
	if err != nil {
		return nil, err
	}
	cacheKeys := make([]string, 0, len(cacheIndex))
	for key := range cacheIndex {
		cacheKeys = append(cacheKeys, key)
	}
	sort.Strings(cacheKeys)
	for _, key := range cacheKeys {
		cache := cacheIndex[key]
		parentState := "disabled"
		var parent *Item
		if enabledValue, ok := enabled[key]; ok {
			for i := range items {
				if items[i].Origin == "settings" && items[i].Registration == key {
					parent = &items[i]
					break
				}
			}
			if parent == nil {
				continue
			}
			cachePath := cache.pluginDir
			parent.CachePath = &cachePath
			if cache.versionDir != "" {
				version := filepath.Base(cache.versionDir)
				parent.InstalledVersion = &version
			}
			if value, ok := enabledValue.(bool); ok && value {
				parentState = "enabled"
			}
		} else {
			item := newItem(ExecutorClaude, KindPlugin, key, filepath.Base(key))
			item.Path = cache.pluginDir
			item.Origin = "cache"
			item.State = "unknown"
			items = append(items, item)
		}
		if cache.versionDir != "" {
			bundled, err := scanSkillDirs(ExecutorClaude, filepath.Join(cache.versionDir, "skills"), nil)
			if err != nil {
				return nil, err
			}
			for i := range bundled {
				if bundled[i].Origin != "independent" {
					continue
				}
				parentValue := key
				bundled[i].Parent = &parentValue
				if parentState == "disabled" {
					bundled[i].State = "parent-disabled"
				}
				bundled[i].Capabilities = map[string]Capability{}
			}
			items = append(items, bundled...)
		}
	}
	agents, err := scanAgentDir(ExecutorClaude, filepath.Join(roots.ClaudeDir, "agents"))
	if err != nil {
		return nil, err
	}
	items = append(items, agents...)
	return items, nil
}
