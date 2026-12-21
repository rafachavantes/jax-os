package agentsettings

import (
	"github.com/rafachavantes/jax-os/internal/configedit"
)

func checkCollision(p *projectState, target, connection string, settings *AgentSettings) error {
	if settings != nil {
		return nil
	}
	native, _ := p.value(target)["provider"].(map[string]any)
	provider, _ := native[connection].(map[string]any)
	models, _ := provider["models"].(map[string]any)
	for _, name := range []string{"default", "fallback"} {
		if _, exists := models["jaxflow-builder-"+name]; exists {
			return configedit.Refuse("agent-alias-collision")
		}
	}
	return nil
}

func (p *projectState) catalogModel(connection, modelID string) (map[string]any, string, error) {
	npm := ""
	var nativeEntry map[string]any
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		value := p.Values[name]
		if value == nil {
			continue
		}
		providers, _ := value["provider"].(map[string]any)
		native, _ := providers[connection].(map[string]any)
		if native == nil {
			continue
		}
		if text, ok := native["npm"].(string); ok && text != "" {
			npm = text
		}
		models, _ := native["models"].(map[string]any)
		if entry, ok := models[modelID].(map[string]any); ok {
			nativeEntry = entry
		}
	}
	if nativeEntry != nil {
		foundNPM := npm
		if foundNPM == "" {
			foundNPM = modelNPM(nativeEntry)
		}
		if foundNPM == "" {
			discovered := p.catalogFor(connection)
			if entry, ok := discovered[modelID]; ok {
				foundNPM = modelNPM(entry)
			}
			if foundNPM == "" {
				foundNPM = catalogNPM(discovered)
			}
		}
		return nativeEntry, foundNPM, nil
	}
	discovered := p.catalogFor(connection)
	if entry, ok := discovered[modelID]; ok {
		foundNPM := npm
		if foundNPM == "" {
			foundNPM = modelNPM(entry)
		}
		if foundNPM == "" {
			foundNPM = catalogNPM(discovered)
		}
		return entry, foundNPM, nil
	}
	return nil, npm, configedit.Refuse("agent-profile-conflict")
}

func providerEditsSaveConnection(draft *ConnectionDraft) []configedit.JSONEdit {
	base := []string{"provider", draft.ID}
	edits := []configedit.JSONEdit{{Path: append(base, "npm"), Value: adapterNPM[draft.Adapter]}}
	if draft.Label != nil {
		edits = append(edits, configedit.JSONEdit{Path: append(base, "name"), Value: *draft.Label})
	}
	if draft.BaseURL != nil {
		edits = append(edits, configedit.JSONEdit{Path: append(base, "options", "baseURL"), Value: *draft.BaseURL})
	}
	return edits
}

func (p *projectState) projectProvider(intent Intent, settings *AgentSettings, authEntries map[string]authEntry) ([]string, map[string]any, error) {
	kind := intent.Kind
	connection := ""
	if intent.Connection != nil {
		connection = intent.Connection.ID
	}
	if entry, ok := authEntries[connection]; ok && entry.kind == "oauth" {
		return nil, nil, configedit.Refuse("agent-profile-conflict")
	}
	switch kind {
	case "save-connection":
		target, err := p.targetFile(connection)
		if err != nil {
			return nil, nil, err
		}
		affected, err := p.editTarget(target, providerEditsSaveConnection(intent.Connection))
		return affected, nil, err
	case "save-model":
		target, err := p.targetFile(connection)
		if err != nil {
			return nil, nil, err
		}
		native := p.nativeAt(target, connection)
		models, _ := native["models"].(map[string]any)
		existing, _ := models[intent.Model["id"].(string)].(map[string]any)
		npm, _ := native["npm"].(string)
		catalog, foundNPM, catalogErr := p.catalogModel(connection, intent.Model["id"].(string))
		if catalogErr != nil {
			catalog = nil
		}
		if npm == "" {
			npm = foundNPM
		}
		if npm != "" && !supportedNPM[npm] {
			return nil, nil, configedit.Refuse("agent-profile-conflict")
		}
		_, hasLimit := intent.Model["limit"]
		_, hasReasoning := intent.Model["reasoning"]
		_, hasToolCall := intent.Model["tool_call"]
		_, hasTemplate := intent.Model["effort_template"]
		narrow := !hasLimit && !hasReasoning && !hasToolCall && !hasTemplate
		var edits []configedit.JSONEdit
		var finalEfforts []string
		if narrow {
			edits, finalEfforts, err = narrowModelEdits(connection, intent.Model["id"].(string), intent.Model, existing, catalog)
			if err != nil {
				return nil, nil, err
			}
		} else {
			entry := modelEntryFromIntent(intent.Model, catalog)
			edits = []configedit.JSONEdit{{Path: []string{"provider", connection, "models", intent.Model["id"].(string)}, Value: entry}}
			if variants, ok := entry["variants"].(map[string]any); ok {
				for key := range variants {
					finalEfforts = append(finalEfforts, key)
				}
			}
		}
		mid := intent.Model["id"].(string)
		if settings != nil && settings.Builders != nil {
			for _, name := range []string{"default", "fallback"} {
				row := settings.Builders.Default
				if name == "fallback" {
					row = settings.Builders.Fallback
				}
				if row.Connection != connection || row.Model != mid || row.Effort == nil {
					continue
				}
				found := false
				for _, effort := range finalEfforts {
					if effort == *row.Effort {
						found = true
					}
				}
				if !found {
					return nil, nil, configedit.Refuse("agent-profile-conflict")
				}
			}
		}
		if whitelist, ok := native["whitelist"].([]any); ok {
			midSet := stringSet(whitelist)
			if !midSet[mid] {
				values := append([]any{}, whitelist...)
				values = append(values, mid)
				edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "whitelist"}, Value: values})
			}
		}
		if blacklist, ok := native["blacklist"].([]any); ok {
			if stringSet(blacklist)[mid] {
				values := []any{}
				for _, item := range blacklist {
					if item != mid {
						values = append(values, item)
					}
				}
				edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "blacklist"}, Value: values})
			}
		}
		affected, err := p.editTarget(target, edits)
		return affected, nil, err
	case "remove-model":
		mid := intent.ModelID
		target, err := p.targetFile(connection)
		if err != nil {
			return nil, nil, err
		}
		if len(usedBy(settings, connection, mid, true)) > 0 {
			return nil, nil, configedit.Refuse("agent-profile-conflict")
		}
		native := p.nativeAt(target, connection)
		models, _ := native["models"].(map[string]any)
		whitelist, hasWhitelist := native["whitelist"].([]any)
		blacklist, _ := native["blacklist"].([]any)
		if blacklist == nil {
			blacklist = []any{}
		}
		_, inModels := models[mid]
		inWhitelist := false
		if hasWhitelist {
			inWhitelist = stringSet(whitelist)[mid]
		}
		_, inCatalog := p.catalogFor(connection)[mid]
		edits := []configedit.JSONEdit{}
		if inModels {
			edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "models", mid}, Remove: true})
		}
		if inWhitelist {
			values := []any{}
			for _, item := range whitelist {
				if item != mid {
					values = append(values, item)
				}
			}
			edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "whitelist"}, Value: values})
		}
		if inCatalog || inWhitelist || !inModels {
			if !stringSet(blacklist)[mid] {
				values := append([]any{}, blacklist...)
				values = append(values, mid)
				edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "blacklist"}, Value: values})
			}
		}
		affected, err := p.editTarget(target, edits)
		return affected, nil, err
	case "bind-credential":
		target, err := p.targetFile(connection)
		if err != nil {
			return nil, nil, err
		}
		var edits []configedit.JSONEdit
		if intent.Credential.Kind == "native" {
			edits = []configedit.JSONEdit{{Path: []string{"provider", connection, "options", "apiKey"}, Remove: true}}
		} else {
			reference := "{env:" + intent.Credential.Env + "}"
			edits = []configedit.JSONEdit{{Path: []string{"provider", connection, "options", "apiKey"}, Value: reference}}
		}
		affected, err := p.editTarget(target, edits)
		return affected, nil, err
	default: // remove-connection
		target, err := p.targetFile(connection)
		if err != nil {
			return nil, nil, err
		}
		if len(usedBy(settings, connection, "", false)) > 0 {
			return nil, nil, configedit.Refuse("agent-profile-conflict")
		}
		targetValue := p.value(target)
		edits := []configedit.JSONEdit{}
		would := hasConnection(targetValue, connection)
		if hasConnection(targetValue, connection) {
			edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection}, Remove: true})
		}
		if _, ok := authEntries[connection]; ok {
			would = true
		}
		if disabled, ok := targetValue["disabled_providers"].([]any); ok && !stringSet(disabled)[connection] {
			values := append([]any{}, disabled...)
			values = append(values, connection)
			edits = append(edits, configedit.JSONEdit{Path: []string{"disabled_providers"}, Value: values})
		} else if !ok && would {
			edits = append(edits, configedit.JSONEdit{Path: []string{"disabled_providers"}, Value: []any{connection}})
		}
		affected, err := p.editTarget(target, edits)
		return affected, nil, err
	}
}
