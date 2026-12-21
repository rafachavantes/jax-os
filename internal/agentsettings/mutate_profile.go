package agentsettings

import (
	"bytes"
	"encoding/json"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func routingOverride(container map[string]any) (map[string]any, error) {
	if container == nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	var nested, direct map[string]any
	if options, ok := container["options"]; ok {
		optionsMap, ok := options.(map[string]any)
		if !ok {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		if provider, ok := optionsMap["provider"]; ok {
			providerMap, ok := provider.(map[string]any)
			if !ok {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
			nested = providerMap
		}
	}
	if provider, ok := container["provider"]; ok {
		providerMap, ok := provider.(map[string]any)
		if !ok {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		direct = providerMap
	}
	if nested == nil {
		return direct, nil
	}
	if direct == nil {
		return nested, nil
	}
	if equalMaps(direct, nested) {
		return nested, nil
	}
	return nil, configedit.Refuse("agent-profile-conflict")
}

func equalMaps(a, b map[string]any) bool {
	left, _ := json.Marshal(a)
	right, _ := json.Marshal(b)
	return bytes.Equal(left, right)
}

func requireRouting(saved, observed map[string]any, required bool) error {
	if observed == nil {
		if required && saved != nil {
			return configedit.Refuse("agent-profile-conflict")
		}
		return nil
	}
	if saved == nil || !equalMaps(saved, observed) {
		return configedit.Refuse("agent-profile-conflict")
	}
	return nil
}

func resolveProfile(settings *AgentSettings, name ProfileName, effective map[string]any, fallbackNPM func(string) string) error {
	if settings.Builders == nil {
		return nil
	}
	profile := settings.Builders.Default
	if name == ProfileFallback {
		profile = settings.Builders.Fallback
	}
	connection := profile.Connection
	alias := "jaxflow-builder-" + string(name)
	providers, _ := effective["provider"].(map[string]any)
	native, _ := providers[connection].(map[string]any)
	if native == nil {
		return configedit.Refuse("agent-profile-conflict")
	}
	npm, _ := native["npm"].(string)
	if npm == "" && fallbackNPM != nil {
		npm = fallbackNPM(connection)
	}
	routing := routingToMap(profile.Routing)
	if profile.Routing == nil {
		if npm == "@openrouter/ai-sdk-provider" {
			return configedit.Refuse("agent-profile-conflict")
		}
	} else if npm != "@openrouter/ai-sdk-provider" {
		return configedit.Refuse("agent-profile-conflict")
	}
	models, _ := native["models"].(map[string]any)
	model, _ := models[alias].(map[string]any)
	if model == nil {
		return configedit.Refuse("agent-profile-conflict")
	}
	id, _ := model["id"].(string)
	if id != profile.Model {
		return configedit.Refuse("agent-profile-conflict")
	}
	observed, err := routingOverride(model)
	if err != nil {
		return err
	}
	if err := requireRouting(routing, observed, true); err != nil {
		return err
	}
	if profile.Effort != nil {
		variants, _ := model["variants"].(map[string]any)
		variant, _ := variants[*profile.Effort].(map[string]any)
		if variant == nil {
			return configedit.Refuse("agent-profile-conflict")
		}
		if npm == "@openrouter/ai-sdk-provider" {
			reasoning, _ := variant["reasoning"].(map[string]any)
			if effort, _ := reasoning["effort"].(string); effort != *profile.Effort {
				return configedit.Refuse("agent-profile-conflict")
			}
		}
		variantRouting, err := routingOverride(variant)
		if err != nil {
			return err
		}
		if err := requireRouting(routing, variantRouting, false); err != nil {
			return err
		}
	}
	agent, _ := effective["agent"].(map[string]any)
	if buildAgent, ok := agent["build"].(map[string]any); ok {
		buildRouting, err := routingOverride(buildAgent)
		if err != nil {
			return err
		}
		if err := requireRouting(routing, buildRouting, false); err != nil {
			return err
		}
		inherited := buildAgent["variant"]
		if profile.Effort == nil {
			if inherited != nil {
				return configedit.Refuse("agent-profile-conflict")
			}
		} else if inherited != nil {
			if text, ok := inherited.(string); !ok || text != *profile.Effort {
				return configedit.Refuse("agent-profile-conflict")
			}
		}
	}
	return nil
}
