package inventory

import (
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
)

func candidateEdit(roots Roots, item Item, change Change, provenance any) (*string, any, error) {
	return candidateEditWithSet(roots, item, change, provenance, nil)
}

func candidateEditWithSet(roots Roots, item Item, change Change, provenance any, set *agentsettings.SourceSet) (*string, any, error) {
	switch item.Executor {
	case ExecutorClaude:
		rootText, err := readText(filepath.Join(roots.ClaudeDir, "settings.json"))
		if err != nil {
			return nil, nil, err
		}
		doc, err := parseJSONText(rootText)
		if err != nil {
			return nil, nil, err
		}
		if item.Kind == KindSkill && (item.Origin == "independent" || item.Origin == "skill-override") {
			return claudeSkillText(rootText, doc, item, change, provenance)
		}
		return claudeEditText(rootText, doc, item, change)
	case ExecutorCodex:
		raw, err := readBytes(filepath.Join(roots.CodexDir, "config.toml"))
		if err != nil {
			return nil, nil, err
		}
		text := ""
		if raw != nil {
			text = string(raw)
		}
		if item.Kind == KindPlugin {
			edited, prior, err := configedit.EditCodexPluginEnabled(text, item.Registration, change == ChangeEnable)
			if err != nil {
				return nil, nil, err
			}
			return &edited, map[string]any{"prior": prior}, nil
		}
		if item.Kind == KindSkill {
			canonical := codexSkillPath(item)
			edited, prov, err := configedit.EditCodexSkillEnabled(text, canonical, change == ChangeEnable, asMap(provenance))
			if err != nil {
				return nil, nil, err
			}
			if change == ChangeDisable {
				prov["digest"] = ManagedDisableDigestFrom(ExecutorCodex, KindSkill, item.Registration, []byte(edited))
			}
			return &edited, prov, nil
		}
		return nil, nil, configedit.Refuse("inventory-unsupported")
	case ExecutorOpenCode:
		if set == nil {
			loaded, err := agentsettings.LoadSources(pathsFor(roots))
			if err != nil {
				return nil, nil, err
			}
			set = loaded
		}
		targetName := opencodeSourceNameFromSet(item, set)
		value := set.Values[targetName]
		text := set.Texts[targetName]
		if value == nil {
			value = map[string]any{}
		}
		if text == nil {
			empty := "{}\n"
			text = &empty
		}
		if item.Kind == KindSkill {
			newText, prov, err := opencodeSkillEditText(*text, value, item, change, provenance)
			if err != nil {
				return nil, nil, err
			}
			return newText, prov, nil
		}
		if change == ChangeRemoveRegistration && item.Origin == "config-array" {
			plugins, _ := value["plugin"].([]any)
			removed := []any{}
			count := 0
			for _, entry := range plugins {
				if entry == item.Registration {
					count++
					continue
				}
				removed = append(removed, entry)
			}
			if count != 1 {
				return nil, nil, configedit.Refuse("inventory-source-changed")
			}
			edited, _, err := configedit.ApplyJSONEdits(*text, []configedit.JSONEdit{{Path: []string{"plugin"}, Value: removed}}, strings.HasSuffix(targetName, "jsonc"))
			if err != nil {
				return nil, nil, err
			}
			return &edited, nil, nil
		}
	default:
		return nil, nil, configedit.Refuse("inventory-unsupported")
	}
	return nil, nil, configedit.Refuse("inventory-unsupported")
}

func claudeEditText(rootText *string, doc map[string]any, item Item, change Change) (*string, any, error) {
	if rootText == nil || item.Kind != KindPlugin || item.Origin != "settings" {
		return nil, nil, configedit.Refuse("inventory-format-unsupported")
	}
	plugins, _ := doc["enabledPlugins"].(map[string]any)
	prior, ok := plugins[item.Registration].(bool)
	if !ok {
		return nil, nil, configedit.Refuse("inventory-item-unknown")
	}
	desired := change == ChangeEnable
	if prior == desired {
		return nil, nil, configedit.Refuse("inventory-already-settled")
	}
	edited, _, err := configedit.ApplyJSONEdits(*rootText, []configedit.JSONEdit{{Path: []string{"enabledPlugins", item.Registration}, Value: desired}}, false)
	if err != nil {
		return nil, nil, err
	}
	return &edited, map[string]any{"prior": prior}, nil
}

func claudeSkillText(rootText *string, doc map[string]any, item Item, change Change, provenance any) (*string, any, error) {
	if rootText == nil || strings.TrimSpace(*rootText) == "" {
		return nil, nil, configedit.Refuse("inventory-format-unsupported")
	}
	name := item.Name
	overrides, overridesOK := doc["skillOverrides"].(map[string]any)
	if doc["skillOverrides"] != nil && !overridesOK {
		return nil, nil, configedit.Refuse("inventory-format-unsupported")
	}
	if change == ChangeDisable {
		prior := overrides[name]
		edited, _, err := configedit.ApplyJSONEdits(*rootText, []configedit.JSONEdit{{Path: []string{"skillOverrides", name}, Value: "off"}}, false)
		if err != nil {
			return nil, nil, err
		}
		return &edited, map[string]any{
			"selector": name, "prior": prior, "priorPresent": prior != nil,
			"digest": ManagedDisableDigestFrom(ExecutorClaude, KindSkill, item.Registration, []byte(edited)),
		}, nil
	}
	prov := asMap(provenance)
	selector, _ := prov["selector"].(string)
	if selector != name {
		return nil, nil, configedit.Refuse("inventory-no-managed-state")
	}
	if _, hasPrior := prov["prior"]; !hasPrior {
		return nil, nil, configedit.Refuse("inventory-no-managed-state")
	}
	current := overrides[name]
	if current != "off" {
		return nil, nil, configedit.Refuse("inventory-source-changed")
	}
	priorPresent, _ := prov["priorPresent"].(bool)
	prior := prov["prior"]
	var edit configedit.JSONEdit
	if !priorPresent || prior == nil {
		edit = configedit.JSONEdit{Path: []string{"skillOverrides", name}, Remove: true}
	} else {
		text, ok := prior.(string)
		if !ok || !claudeOverride[text] {
			return nil, nil, configedit.Refuse("inventory-no-managed-state")
		}
		edit = configedit.JSONEdit{Path: []string{"skillOverrides", name}, Value: text}
	}
	edited, _, err := configedit.ApplyJSONEdits(*rootText, []configedit.JSONEdit{edit}, false)
	if err != nil {
		return nil, nil, err
	}
	return &edited, map[string]any{"prior": prior, "priorPresent": priorPresent}, nil
}
