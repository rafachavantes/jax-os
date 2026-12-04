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

func frontmatterDescription(text *string) string {
	if text == nil {
		return ""
	}
	source := *text
	if len(source) > 8192 {
		source = source[:8192]
	}
	re := regexp.MustCompile(`(?s)^---\r?\n(.*?)\r?\n---(?:\r?\n|$)`)
	match := re.FindStringSubmatch(source)
	if match == nil {
		return ""
	}
	for _, line := range strings.Split(match[1], "\n") {
		index := strings.Index(line, ": ")
		if index > 0 && strings.TrimSpace(line[:index]) == "description" {
			value := strings.TrimSpace(line[index+2:])
			if len(value) > descriptionCap {
				value = value[:descriptionCap]
			}
			return value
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

// Snapshot discovers every executor bucket, isolating per-app failures.
func Snapshot(roots Roots) Data {
	data := Data{Executors: map[string]Bucket{}}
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
