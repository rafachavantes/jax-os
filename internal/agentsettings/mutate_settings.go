package agentsettings

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func (p *projectState) projectSettings(intent Intent, settings *AgentSettings) ([]string, error) {
	groupOrder := []string{}
	groups := map[string][]string{}
	for _, name := range []string{"default", "fallback"} {
		profile := intent.Builders.Default
		if name == "fallback" {
			profile = intent.Builders.Fallback
		}
		if _, ok := groups[profile.Connection]; !ok {
			groupOrder = append(groupOrder, profile.Connection)
		}
		groups[profile.Connection] = append(groups[profile.Connection], name)
	}
	affected := []string{}
	for _, connection := range groupOrder {
		target, err := p.targetFile(connection)
		if err != nil {
			return nil, err
		}
		if err := checkCollision(p, target, connection, settings); err != nil {
			return nil, err
		}
		native := p.nativeAt(target, connection)
		nativeNPM, hasNativeNPM := native["npm"].(string)
		if hasNativeNPM && !supportedNPM[nativeNPM] {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		edits := []configedit.JSONEdit{}
		aliases := []string{}
		for _, name := range groups[connection] {
			profile := intent.Builders.Default
			if name == "fallback" {
				profile = intent.Builders.Fallback
			}
			catalog, foundNPM, err := catalogModel(p.Values, connection, profile.Model)
			if err != nil {
				return nil, err
			}
			if foundNPM != "" && !supportedNPM[foundNPM] {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
			alias := "jaxflow-builder-" + name
			aliases = append(aliases, alias)
			cloned, err := cloneAlias(profile, catalog, foundNPM)
			if err != nil {
				return nil, err
			}
			edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "models", alias}, Value: cloned})
		}
		if whitelist, ok := native["whitelist"].([]any); ok {
			extra := []any{}
			present := stringSet(whitelist)
			for _, alias := range aliases {
				if !present[alias] {
					extra = append(extra, alias)
				}
			}
			if len(extra) > 0 {
				values := append([]any{}, whitelist...)
				values = append(values, extra...)
				edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "whitelist"}, Value: values})
			}
		}
		edited, err := p.editTarget(target, edits)
		if err != nil {
			return nil, err
		}
		affected = append(affected, edited...)
	}
	return affected, nil
}

func settingsDocument(reviewers Reviewers, builders Builders, operationID string, texts map[string]*string) ([]byte, string, error) {
	revision := strings.ReplaceAll(operationID, "-", "")
	sources := SourceRevisions{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		text := texts[name]
		if text == nil {
			if name == "opencode.json" {
				sources.OpenCodeJSON = "absent"
			} else {
				sources.OpenCodeJSONC = "absent"
			}
			continue
		}
		sum := sha256.Sum256([]byte(*text))
		token := hex.EncodeToString(sum[:])
		if name == "opencode.json" {
			sources.OpenCodeJSON = token
		} else {
			sources.OpenCodeJSONC = token
		}
	}
	doc := AgentSettings{SchemaVersion: 1, Revision: revision, Reviewers: reviewers, Builders: builders, SourceRevisions: sources}
	encoded, err := MarshalSettingsEnvelope(&doc)
	if err != nil {
		return nil, "", malformed()
	}
	encoded = append(encoded, '\n')
	if _, err := DecodeAgentSettings(encoded); err != nil {
		return nil, "", malformed()
	}
	return encoded, revision, nil
}

func effectiveValues(values map[string]map[string]any) map[string]any {
	if values["opencode.jsonc"] != nil {
		return values["opencode.jsonc"]
	}
	if values["opencode.json"] != nil {
		return values["opencode.json"]
	}
	return map[string]any{}
}
