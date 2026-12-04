package agentsettings

import (
	"encoding/json"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

type aliasBinding struct {
	Profile    string         `json:"profile"`
	Connection string         `json:"connection"`
	Alias      string         `json:"alias"`
	Model      string         `json:"model"`
	Effort     *string        `json:"effort"`
	Routing    map[string]any `json:"routing"`
}

func cloneAlias(profile BuilderProfile, catalog map[string]any, npm string) (map[string]any, error) {
	id, _ := catalog["id"].(string)
	if id != profile.Model {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	out := map[string]any{"id": profile.Model}
	if name, ok := catalog["name"]; ok {
		out["name"] = cloneValue(name)
	}
	if limit, ok := catalog["limit"]; ok {
		out["limit"] = cloneValue(limit)
	}
	if profile.Effort != nil {
		variants, _ := catalog["variants"].(map[string]any)
		payload, ok := variants[*profile.Effort]
		if !ok || payload == nil {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		if _, ok := payload.(map[string]any); !ok {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		out["variants"] = map[string]any{*profile.Effort: cloneValue(payload)}
	}
	if profile.Routing != nil {
		out["options"] = map[string]any{"provider": routingToMap(profile.Routing)}
	}
	return out, nil
}

func routingToMap(routing *Routing) map[string]any {
	if routing == nil {
		return nil
	}
	encoded, _ := json.Marshal(routing)
	var out map[string]any
	_ = json.Unmarshal(encoded, &out)
	return out
}

func bindingsFromValues(values map[string]map[string]any) []aliasBinding {
	rows := []aliasBinding{}
	for _, profile := range []string{"default", "fallback"} {
		alias := "jaxflow-builder-" + profile
		var found *aliasBinding
		for _, name := range []string{"opencode.json", "opencode.jsonc"} {
			value := values[name]
			if value == nil {
				continue
			}
			providers, _ := value["provider"].(map[string]any)
			for connection, raw := range providers {
				native, _ := raw.(map[string]any)
				models, _ := native["models"].(map[string]any)
				model, ok := models[alias].(map[string]any)
				if !ok {
					continue
				}
				routing, _ := model["options"].(map[string]any)
				var routingMap map[string]any
				if nested, ok := routing["provider"].(map[string]any); ok {
					routingMap = nested
				}
				var effort *string
				if variants, ok := model["variants"].(map[string]any); ok && len(variants) == 1 {
					for key := range variants {
						value := key
						effort = &value
					}
				}
				modelID, _ := model["id"].(string)
				found = &aliasBinding{
					Profile: profile, Connection: connection, Alias: alias,
					Model: modelID, Effort: effort, Routing: routingMap,
				}
			}
		}
		if found != nil {
			rows = append(rows, *found)
		}
	}
	return rows
}

func bindingsFromIntent(builders Builders) []aliasBinding {
	rows := []aliasBinding{}
	for _, name := range []string{"default", "fallback"} {
		profile := builders.Default
		if name == "fallback" {
			profile = builders.Fallback
		}
		rows = append(rows, aliasBinding{
			Profile: name, Connection: profile.Connection,
			Alias: "jaxflow-builder-" + name, Model: profile.Model,
			Effort: profile.Effort, Routing: routingToMap(profile.Routing),
		})
	}
	return rows
}
