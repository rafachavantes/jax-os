package agentsettings

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func (p *projectState) projectSettings(intent Intent, settings *AgentSettings, authEntries map[string]authEntry) ([]string, error) {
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
		if !hasNativeNPM {
			options := objectMap(native["options"])
			if _, hasKey := options["apiKey"]; !hasKey {
				if entry, ok := authEntries[connection]; ok && entry.kind == "oauth" {
					return nil, configedit.Refuse("agent-profile-conflict")
				}
			}
		}
		edits := []configedit.JSONEdit{}
		aliases := []string{}
		resolvedNPM := nativeNPM
		for _, name := range groups[connection] {
			profile := intent.Builders.Default
			if name == "fallback" {
				profile = intent.Builders.Fallback
			}
			catalog, foundNPM, err := p.catalogModel(connection, profile.Model)
			if err != nil {
				return nil, err
			}
			effectiveNPM := nativeNPM
			if effectiveNPM == "" {
				effectiveNPM = foundNPM
			}
			if !supportedNPM[effectiveNPM] {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
			if resolvedNPM == "" {
				resolvedNPM = effectiveNPM
			}
			alias := "jaxflow-builder-" + name
			aliases = append(aliases, alias)
			cloned, err := cloneAlias(profile, catalog, effectiveNPM)
			if err != nil {
				return nil, err
			}
			edits = append(edits, configedit.JSONEdit{Path: []string{"provider", connection, "models", alias}, Value: cloned})
		}
		if !hasNativeNPM && resolvedNPM != "" && supportedNPM[resolvedNPM] {
			edits = append([]configedit.JSONEdit{{Path: []string{"provider", connection, "npm"}, Value: resolvedNPM}}, edits...)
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

func candidateSources(texts map[string]*string) SourceRevisions {
	sources := SourceRevisions{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		text := texts[name]
		token := "absent"
		if text != nil {
			token = configedit.SHA256Hex([]byte(*text))
		}
		if name == "opencode.json" {
			sources.OpenCodeJSON = token
		} else {
			sources.OpenCodeJSONC = token
		}
	}
	return sources
}

func settingsDocument(reviewers Reviewers, routing ReviewerRouting, builders *Builders, operationID string, sources SourceRevisions) ([]byte, string, error) {
	revision := strings.ReplaceAll(operationID, "-", "")
	doc := AgentSettings{SchemaVersion: 2, Revision: revision, Reviewers: reviewers, ReviewerRouting: routing, Builders: builders, SourceRevisions: sources}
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

type agentSettingsV1 struct {
	SchemaVersion int    `json:"schema_version"`
	Revision      string `json:"revision"`
	Reviewers     struct {
		Claude ReviewerSpec `json:"claude"`
		Codex  ReviewerSpec `json:"codex"`
	} `json:"reviewers"`
	Builders        Builders        `json:"builders"`
	SourceRevisions SourceRevisions `json:"source_revisions"`
}

func settingsDocumentV1(reviewers Reviewers, builders Builders, operationID string, sources SourceRevisions) ([]byte, string, error) {
	revision := strings.ReplaceAll(operationID, "-", "")
	doc := agentSettingsV1{
		SchemaVersion:   1,
		Revision:        revision,
		Builders:        builders,
		SourceRevisions: sources,
	}
	doc.Reviewers.Claude = reviewers.Claude
	doc.Reviewers.Codex = reviewers.Codex
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(doc); err != nil {
		return nil, "", malformed()
	}
	encoded := bytes.TrimRight(buf.Bytes(), "\n")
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
