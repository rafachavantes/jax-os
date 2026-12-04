package configedit

import "reflect"

func refuseFormat() error { return Refuse("inventory-format-unsupported") }

func cloneDocValue(value any) any {
	switch v := value.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for key, item := range v {
			out[key] = cloneDocValue(item)
		}
		return out
	case []map[string]any:
		out := make([]map[string]any, len(v))
		for i, item := range v {
			out[i] = cloneDocValue(item).(map[string]any)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = cloneDocValue(item)
		}
		return out
	default:
		return value
	}
}

func verifyPluginEdit(before, after map[string]any, pluginID string, enabled bool) error {
	beforePlugins, ok := before["plugins"].(map[string]any)
	if !ok {
		return refuseFormat()
	}
	afterPlugins, ok := after["plugins"].(map[string]any)
	if !ok {
		return refuseFormat()
	}
	beforeEntry, ok := beforePlugins[pluginID].(map[string]any)
	if !ok {
		return refuseFormat()
	}
	afterEntry, ok := afterPlugins[pluginID].(map[string]any)
	if !ok {
		return refuseFormat()
	}
	if value, ok := afterEntry["enabled"].(bool); !ok || value != enabled {
		return refuseFormat()
	}
	clonedPlugins := cloneDocValue(afterPlugins).(map[string]any)
	clonedEntry := clonedPlugins[pluginID].(map[string]any)
	if prior, present := beforeEntry["enabled"]; present {
		clonedEntry["enabled"] = prior
	} else {
		delete(clonedEntry, "enabled")
	}
	clonedAfter := cloneDocValue(after).(map[string]any)
	clonedAfter["plugins"] = clonedPlugins
	if !reflect.DeepEqual(before, clonedAfter) {
		return refuseFormat()
	}
	return nil
}

func skillConfigEntries(doc map[string]any) ([]map[string]any, bool) {
	skills, ok := doc["skills"].(map[string]any)
	if !ok {
		return nil, true
	}
	raw, present := skills["config"]
	if !present {
		return nil, true
	}
	switch list := raw.(type) {
	case []map[string]any:
		return list, true
	case []any:
		entries := make([]map[string]any, 0, len(list))
		for _, item := range list {
			row, ok := item.(map[string]any)
			if !ok {
				return nil, false
			}
			entries = append(entries, row)
		}
		return entries, true
	default:
		return nil, false
	}
}

func setSkillConfigEntries(doc map[string]any, entries []map[string]any) {
	skills, ok := doc["skills"].(map[string]any)
	if !ok {
		skills = map[string]any{}
		doc["skills"] = skills
	}
	skills["config"] = entries
}

func skillEntryIndex(entries []map[string]any, canonical string) int {
	for i, entry := range entries {
		if path, ok := entry["path"].(string); ok && path == canonical {
			return i
		}
	}
	return -1
}

func verifySkillSameEntries(before, after map[string]any, canonical string, normalize func(map[string]any)) error {
	beforeEntries, ok := skillConfigEntries(before)
	if !ok {
		return refuseFormat()
	}
	afterEntries, ok := skillConfigEntries(after)
	if !ok || len(beforeEntries) != len(afterEntries) {
		return refuseFormat()
	}
	beforeIndex := skillEntryIndex(beforeEntries, canonical)
	afterIndex := skillEntryIndex(afterEntries, canonical)
	if beforeIndex < 0 || afterIndex < 0 {
		return refuseFormat()
	}
	clonedAfter := cloneDocValue(after).(map[string]any)
	clonedEntries, _ := skillConfigEntries(clonedAfter)
	normalize(clonedEntries[afterIndex])
	setSkillConfigEntries(clonedAfter, clonedEntries)
	if !reflect.DeepEqual(before, clonedAfter) {
		return refuseFormat()
	}
	return nil
}

func verifySkillCreated(before, after map[string]any, canonical string) error {
	afterEntries, ok := skillConfigEntries(after)
	if !ok || len(afterEntries) == 0 {
		return refuseFormat()
	}
	last := afterEntries[len(afterEntries)-1]
	if path, ok := last["path"].(string); !ok || path != canonical {
		return refuseFormat()
	}
	if value, ok := last["enabled"].(bool); !ok || value {
		return refuseFormat()
	}
	beforeEntries, ok := skillConfigEntries(before)
	if !ok || len(afterEntries) != len(beforeEntries)+1 {
		return refuseFormat()
	}
	if skillEntryIndex(beforeEntries, canonical) >= 0 {
		return refuseFormat()
	}
	clonedAfter := cloneDocValue(after).(map[string]any)
	clonedEntries, _ := skillConfigEntries(clonedAfter)
	clonedEntries = clonedEntries[:len(clonedEntries)-1]
	setSkillConfigEntries(clonedAfter, clonedEntries)
	beforeSkills, beforeHasSkills := before["skills"].(map[string]any)
	_, beforeHasConfig := beforeSkills["config"]
	clonedSkills, _ := clonedAfter["skills"].(map[string]any)
	if !beforeHasConfig {
		delete(clonedSkills, "config")
	}
	if !beforeHasSkills {
		delete(clonedAfter, "skills")
	}
	if !reflect.DeepEqual(before, clonedAfter) {
		return refuseFormat()
	}
	return nil
}

func verifySkillRemoved(before, after map[string]any, canonical string, createdRoot, createdContainer bool) error {
	beforeEntries, ok := skillConfigEntries(before)
	if !ok {
		return refuseFormat()
	}
	beforeIndex := skillEntryIndex(beforeEntries, canonical)
	if beforeIndex < 0 {
		return refuseFormat()
	}
	afterEntries, afterOK := skillConfigEntries(after)
	if afterOK {
		if len(afterEntries) != len(beforeEntries)-1 {
			return refuseFormat()
		}
		if skillEntryIndex(afterEntries, canonical) >= 0 {
			return refuseFormat()
		}
	} else if len(beforeEntries) != 1 {
		return refuseFormat()
	}
	clonedBefore := cloneDocValue(before).(map[string]any)
	clonedEntries, _ := skillConfigEntries(clonedBefore)
	clonedEntries = append(append([]map[string]any{}, clonedEntries[:beforeIndex]...), clonedEntries[beforeIndex+1:]...)
	setSkillConfigEntries(clonedBefore, clonedEntries)
	clonedSkills, _ := clonedBefore["skills"].(map[string]any)
	if len(clonedEntries) == 0 {
		delete(clonedSkills, "config")
	}
	if createdRoot || (createdContainer && len(clonedEntries) == 0 && len(clonedSkills) == 0) {
		delete(clonedBefore, "skills")
	}
	if !reflect.DeepEqual(clonedBefore, after) {
		return refuseFormat()
	}
	return nil
}
