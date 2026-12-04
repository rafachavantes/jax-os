package agentsettings

import (
	"encoding/json"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func cloneValue(value any) any {
	encoded, err := json.Marshal(value)
	if err != nil {
		return value
	}
	var out any
	if err := json.Unmarshal(encoded, &out); err != nil {
		return value
	}
	return out
}

func modelEntryFromIntent(model map[string]any, catalog map[string]any) map[string]any {
	_, hasTemplate := model["effort_template"]
	catalogCopy := catalog != nil && !hasTemplate
	if catalogCopy {
		out := map[string]any{}
		if id, ok := catalog["id"].(string); ok {
			out["id"] = id
		} else {
			out["id"] = model["id"]
		}
		for _, key := range []string{"name", "limit"} {
			if value, ok := catalog[key]; ok {
				out[key] = cloneValue(value)
			}
		}
		if value, ok := catalog["variants"]; ok {
			out["variants"] = cloneValue(value)
		}
		if value, ok := catalog["reasoning"].(bool); ok {
			out["reasoning"] = value
		}
		if value, ok := catalog["tool_call"].(bool); ok {
			out["tool_call"] = value
		}
		for _, key := range []string{"id", "name", "limit", "reasoning", "tool_call"} {
			if value, ok := model[key]; ok {
				if key == "limit" {
					out[key] = cloneValue(value)
				} else {
					out[key] = value
				}
			}
		}
		return out
	}
	out := map[string]any{"id": model["id"]}
	if label, ok := model["label"].(string); ok {
		out["name"] = label
	}
	if limit, ok := model["limit"]; ok {
		out["limit"] = cloneValue(limit)
	}
	if value, ok := model["reasoning"].(bool); ok {
		out["reasoning"] = value
	}
	if value, ok := model["tool_call"].(bool); ok {
		out["tool_call"] = value
	}
	template, _ := model["effort_template"].(string)
	if template == "reasoning" || template == "reasoning_effort" {
		variants := map[string]any{}
		if efforts, ok := model["efforts"].([]any); ok {
			for _, raw := range efforts {
				effort, _ := raw.(string)
				if template == "reasoning" {
					variants[effort] = map[string]any{"reasoning": map[string]any{"effort": effort}}
				} else {
					variants[effort] = map[string]any{"reasoningEffort": effort}
				}
			}
		}
		out["variants"] = variants
	}
	return out
}

func variantPayload(template, effort string) map[string]any {
	if template == "reasoning" {
		return map[string]any{"reasoning": map[string]any{"effort": effort}}
	}
	return map[string]any{"reasoningEffort": effort}
}

func effortTemplateOf(src map[string]any) string {
	variants, _ := src["variants"].(map[string]any)
	if len(variants) == 0 {
		return ""
	}
	seen := map[string]bool{}
	for _, payload := range variants {
		row, _ := payload.(map[string]any)
		if row == nil {
			return ""
		}
		nested, _ := row["reasoning"].(map[string]any)
		hasNested := false
		if nested != nil {
			_, hasNested = nested["effort"].(string)
		}
		_, hasFlat := row["reasoningEffort"].(string)
		if hasNested && !hasFlat {
			seen["reasoning"] = true
		} else if hasFlat && !hasNested {
			seen["reasoning_effort"] = true
		} else {
			return ""
		}
	}
	if len(seen) != 1 {
		return ""
	}
	for key := range seen {
		return key
	}
	return ""
}

func narrowModelEdits(cid, mid string, model, existing, catalog map[string]any) ([]configedit.JSONEdit, []string, error) {
	base := []string{"provider", cid, "models", mid}
	source := existing
	if source == nil {
		source = catalog
	}
	edits := []configedit.JSONEdit{}
	if existing == nil {
		entry := map[string]any{"id": mid}
		if catalog != nil {
			if id, ok := catalog["id"].(string); ok {
				entry["id"] = id
			}
			for _, key := range []string{"name", "limit", "variants", "reasoning", "tool_call", "options"} {
				if value, ok := catalog[key]; ok {
					entry[key] = cloneValue(value)
				}
			}
		}
		edits = append(edits, configedit.JSONEdit{Path: base, Value: entry})
	}
	if label, ok := model["label"].(string); ok {
		edits = append(edits, configedit.JSONEdit{Path: append(base, "name"), Value: label})
	}
	if context, ok := NumericInt(model["context"]); ok {
		edits = append(edits, configedit.JSONEdit{Path: append(base, "limit", "context"), Value: context})
		sourceLimit, _ := source["limit"].(map[string]any)
		output := sourceLimit["output"]
		if _, ok := NumericInt(output); !ok {
			edits = append(edits, configedit.JSONEdit{Path: append(base, "limit", "output"), Value: int64(0)})
		}
	}
	sourceVariants, _ := source["variants"].(map[string]any)
	template := effortTemplateOf(source)
	finalEfforts := make([]string, 0, len(sourceVariants))
	for key := range sourceVariants {
		finalEfforts = append(finalEfforts, key)
	}
	if raw, hasEfforts := model["efforts"]; hasEfforts {
		wanted := []string{}
		if items, ok := raw.([]any); ok {
			for _, item := range items {
				wanted = append(wanted, item.(string))
			}
		}
		if template == "" {
			if !sameStringSet(wanted, finalEfforts) {
				return nil, nil, configedit.Refuse("agent-profile-conflict")
			}
		} else {
			wantedSet := stringSet(wanted)
			sourceSet := stringSet(finalEfforts)
			for _, effort := range wanted {
				if !sourceSet[effort] {
					edits = append(edits, configedit.JSONEdit{Path: append(base, "variants", effort), Value: variantPayload(template, effort)})
				}
			}
			for _, effort := range finalEfforts {
				if !wantedSet[effort] {
					edits = append(edits, configedit.JSONEdit{Path: append(base, "variants", effort), Remove: true})
				}
			}
			finalEfforts = wanted
		}
	}
	return edits, finalEfforts, nil
}

func sameStringSet(a, b []string) bool {
	setA, setB := stringSet(a), stringSet(b)
	if len(setA) != len(setB) {
		return false
	}
	for key := range setA {
		if !setB[key] {
			return false
		}
	}
	return true
}
