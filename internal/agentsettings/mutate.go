package agentsettings

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

// Intent is one validated mutation request.
type Intent struct {
	Kind       string
	Reviewers  *Reviewers
	Builders   *Builders
	Connection *ConnectionDraft
	Model      map[string]any
	ModelID    string
	Credential *CredentialRef
}

// ApplyResult is the publisher's response body.
type ApplyResult struct {
	Effect         string          `json:"effect"`
	EditorRevision *EditorRevision `json:"editor_revision,omitempty"`
	Settings       *AgentSettings  `json:"settings,omitempty"`
	Error          string          `json:"error,omitempty"`
}

type aliasBinding struct {
	Profile    string         `json:"profile"`
	Connection string         `json:"connection"`
	Alias      string         `json:"alias"`
	Model      string         `json:"model"`
	Effort     *string        `json:"effort"`
	Routing    map[string]any `json:"routing"`
}

type projectState struct {
	Texts  map[string]*string
	Values map[string]map[string]any
}

func loadProject(paths Paths) (*projectState, error) {
	set, err := LoadSources(paths)
	if err != nil {
		return nil, err
	}
	return &projectState{Texts: set.Texts, Values: set.Values}, nil
}

func (p *projectState) value(name string) map[string]any {
	if p.Values[name] == nil {
		return map[string]any{}
	}
	return p.Values[name]
}

func hasConnection(value map[string]any, connection string) bool {
	providers, ok := value["provider"].(map[string]any)
	if !ok {
		return false
	}
	_, ok = providers[connection]
	return ok
}

func (p *projectState) targetFile(connection string) (string, error) {
	present := []string{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		if hasConnection(p.Values[name], connection) {
			present = append(present, name)
		}
	}
	if len(present) > 1 {
		return "", configedit.Refuse("native-config-ambiguous")
	}
	if len(present) == 1 {
		return present[0], nil
	}
	if p.Texts["opencode.jsonc"] != nil {
		return "opencode.jsonc", nil
	}
	return "opencode.json", nil
}

func (p *projectState) nativeAt(target, connection string) map[string]any {
	providers, _ := p.value(target)["provider"].(map[string]any)
	native, _ := providers[connection].(map[string]any)
	if native == nil {
		return map[string]any{}
	}
	return native
}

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

func (p *projectState) editTarget(target string, edits []configedit.JSONEdit) ([]string, error) {
	if len(edits) == 0 {
		return nil, nil
	}
	base := "{}\n"
	if p.Texts[target] != nil {
		base = *p.Texts[target]
	}
	text, value, err := configedit.ApplyJSONEdits(base, edits, strings.HasSuffix(target, "jsonc"))
	if err != nil {
		return nil, err
	}
	p.Texts[target] = &text
	p.Values[target] = value
	return []string{target}, nil
}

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

func catalogModel(values map[string]map[string]any, connection, modelID string) (map[string]any, string, error) {
	npm := ""
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		value := values[name]
		if value == nil {
			continue
		}
		providers, _ := value["provider"].(map[string]any)
		native, _ := providers[connection].(map[string]any)
		if native == nil {
			continue
		}
		if npm == "" {
			if text, ok := native["npm"].(string); ok {
				npm = text
			}
		}
		models, _ := native["models"].(map[string]any)
		if entry, ok := models[modelID].(map[string]any); ok {
			if entryNPM, ok := entry["npm"].(string); ok && npm == "" {
				npm = entryNPM
			}
			return entry, npm, nil
		}
	}
	return nil, npm, configedit.Refuse("agent-profile-conflict")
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

func stringSetFromAny(value any) map[string]bool { return stringSet(value) }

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
		catalog, foundNPM, catalogErr := catalogModel(p.Values, connection, intent.Model["id"].(string))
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
		if settings != nil {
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
		inCatalog := false
		if _, _, err := catalogModel(p.Values, connection, mid); err == nil {
			inCatalog = true
		}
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

func orderedAffected(affected []string) []string {
	out := []string{}
	seen := map[string]bool{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		for _, candidate := range affected {
			if candidate == name && !seen[name] {
				seen[name] = true
				out = append(out, name)
			}
		}
	}
	return out
}

func currentState(paths Paths) (*AgentSettings, EditorRevision, error) {
	settings, err := ReadSettings(paths.Settings)
	if err != nil {
		return nil, EditorRevision{}, err
	}
	tokens, err := SourceTokens(paths)
	if err != nil {
		return nil, EditorRevision{}, err
	}
	revision := "absent"
	if settings != nil {
		revision = settings.Revision
	}
	return settings, EditorRevision{Settings: revision, Sources: tokens}, nil
}

func sameRevision(current, expected EditorRevision) bool {
	return current.Settings == expected.Settings && current.Sources == expected.Sources
}

func extraOverride(paths Paths) bool {
	extra := os.Getenv("OPENCODE_CONFIG")
	if strings.TrimSpace(extra) == "" {
		return false
	}
	extraReal, err := filepath.EvalSymlinks(extra)
	if err != nil {
		return true
	}
	for _, name := range []string{paths.OpenCodeJSON, paths.OpenCodeJSONC} {
		known, err := filepath.EvalSymlinks(name)
		if err == nil && known == extraReal {
			return false
		}
	}
	return true
}

func validateIntent(intent Intent) error {
	switch intent.Kind {
	case "save-settings":
		if intent.Reviewers == nil || intent.Builders == nil {
			return malformed()
		}
		fake := map[string]any{
			"schema_version": int64(1),
			"revision":       strings.Repeat("0", 32),
			"reviewers":      intent.Reviewers,
			"builders":       intent.Builders,
			"source_revisions": map[string]any{
				"opencode.json": "absent", "opencode.jsonc": "absent",
			},
		}
		encoded, err := json.Marshal(fake)
		if err != nil {
			return malformed()
		}
		if _, err := DecodeAgentSettings(encoded); err != nil {
			return malformed()
		}
		return nil
	case "save-connection":
		if intent.Connection == nil || !ValidConnectionID(intent.Connection.ID) || !connectionAdapters[intent.Connection.Adapter] {
			return malformed()
		}
		if intent.Connection.BaseURL != nil && !ValidateBaseURL(*intent.Connection.BaseURL) {
			return malformed()
		}
		return nil
	case "save-model":
		if intent.Connection == nil || !ValidConnectionID(intent.Connection.ID) || !ValidateModelInput(intent.Model) {
			return malformed()
		}
		return nil
	case "remove-model":
		if intent.Connection == nil || !ValidConnectionID(intent.Connection.ID) || !ValidModelIDForRemoval(intent.ModelID) {
			return malformed()
		}
		return nil
	case "remove-connection":
		if intent.Connection == nil || !ValidConnectionID(intent.Connection.ID) {
			return malformed()
		}
		return nil
	case "bind-credential":
		if intent.Connection == nil || !ValidConnectionID(intent.Connection.ID) || intent.Credential == nil {
			return malformed()
		}
		binding := map[string]any{"kind": intent.Credential.Kind}
		if intent.Credential.Kind == "env" {
			binding["env"] = intent.Credential.Env
		}
		if !ValidateCredential(binding) {
			return malformed()
		}
		return nil
	}
	return malformed()
}

// Preview computes the affected native files and alias diff without writing.
func Preview(paths Paths, intent Intent, expected EditorRevision) (map[string]any, error) {
	if err := validateIntent(intent); err != nil {
		return nil, err
	}
	settings, current, err := currentState(paths)
	if err != nil {
		return nil, err
	}
	if !sameRevision(current, expected) {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	if extraOverride(paths) {
		return nil, configedit.Refuse("native-config-ambiguous")
	}
	p, err := loadProject(paths)
	if err != nil {
		return nil, err
	}
	before := bindingsFromValues(p.Values)
	var affected []string
	var after []aliasBinding
	authStatus, authEntries := readAuthFile(paths.Auth)
	_ = authStatus
	if intent.Kind == "save-settings" {
		affected, err = p.projectSettings(intent, settings)
		if err == nil {
			after = bindingsFromIntent(*intent.Builders)
		}
	} else {
		var aliasAfter map[string]any
		affected, aliasAfter, err = p.projectProvider(intent, settings, authEntries)
		_ = aliasAfter
		if err == nil {
			after = bindingsFromValues(p.Values)
		}
	}
	if err != nil {
		return nil, err
	}
	affected = orderedAffected(affected)
	return map[string]any{
		"affected": affected,
		"aliases":  map[string]any{"before": before, "after": after},
	}, nil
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

func resolveProfile(settings *AgentSettings, name ProfileName, effective map[string]any) error {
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

// Apply publishes an intent under the configuration lock.
func Apply(paths Paths, intent Intent, expected EditorRevision, operationID string) (*ApplyResult, error) {
	if !ValidUUID(operationID) {
		return nil, malformed()
	}
	claim, err := configedit.ClaimLock(paths.Lock)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	settings, current, err := currentState(paths)
	if err != nil {
		return nil, err
	}
	if !sameRevision(current, expected) {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	if err := validateIntent(intent); err != nil {
		return nil, err
	}
	if extraOverride(paths) {
		return nil, configedit.Refuse("native-config-ambiguous")
	}
	p, err := loadProject(paths)
	if err != nil {
		return nil, err
	}
	var affected []string
	authStatus, authEntries := readAuthFile(paths.Auth)
	_ = authStatus
	if intent.Kind == "save-settings" {
		affected, err = p.projectSettings(intent, settings)
	} else {
		affected, _, err = p.projectProvider(intent, settings, authEntries)
	}
	if err != nil {
		return nil, err
	}
	affected = orderedAffected(affected)
	publishSettings := intent.Kind == "save-settings" || settings != nil
	var settingsRaw []byte
	var revision string
	documentReviewers := Reviewers{}
	documentBuilders := Builders{}
	if publishSettings {
		if intent.Kind == "save-settings" {
			documentReviewers = *intent.Reviewers
			documentBuilders = *intent.Builders
		} else {
			documentReviewers = settings.Reviewers
			documentBuilders = settings.Builders
			if intent.Kind == "bind-credential" && settings != nil {
				for _, name := range []string{"default", "fallback"} {
					row := documentBuilders.Default
					if name == "fallback" {
						row = documentBuilders.Fallback
					}
					if row.Connection == intent.Connection.ID {
						row.Credential = *intent.Credential
					}
					if name == "default" {
						documentBuilders.Default = row
					} else {
						documentBuilders.Fallback = row
					}
				}
			}
		}
		settingsRaw, revision, err = settingsDocument(documentReviewers, documentBuilders, operationID, p.Texts)
		if err != nil {
			return nil, err
		}
	}
	nativeCandidates := []configedit.FileCandidate{}
	for _, name := range affected {
		text := p.Texts[name]
		if text == nil {
			continue
		}
		path := paths.OpenCodeJSON
		if name == "opencode.jsonc" {
			path = paths.OpenCodeJSONC
		}
		nativeCandidates = append(nativeCandidates, configedit.FileCandidate{Path: path, Content: []byte(*text), Cap: SourceCap})
	}
	var settingsCandidate *configedit.FileCandidate
	if publishSettings {
		settingsCandidate = &configedit.FileCandidate{Path: paths.Settings, Content: settingsRaw, Cap: SettingsCap}
	}
	verify := func() error {
		for _, name := range []string{"opencode.json", "opencode.jsonc"} {
			path := paths.OpenCodeJSON
			if name == "opencode.jsonc" {
				path = paths.OpenCodeJSONC
			}
			expectedToken := expected.Sources.OpenCodeJSON
			if name == "opencode.jsonc" {
				expectedToken = expected.Sources.OpenCodeJSONC
			}
			token, err := configedit.SourceToken(path, SourceCap, "agent-settings")
			if err != nil {
				return err
			}
			if token != expectedToken {
				return configedit.Refuse("agent-settings-source-changed")
			}
		}
		now, err := ReadSettings(paths.Settings)
		if err != nil {
			return err
		}
		nowRevision := "absent"
		if now != nil {
			nowRevision = now.Revision
		}
		if nowRevision != expected.Settings {
			return configedit.Refuse("agent-settings-source-changed")
		}
		return nil
	}
	pending, err := configedit.PublishTwoPhase(operationID, nativeCandidates, settingsCandidate, verify)
	if err != nil {
		return nil, err
	}
	if pending {
		return &ApplyResult{Effect: "activation-pending"}, nil
	}
	if !publishSettings {
		sources := SourceRevisions{}
		for _, name := range []string{"opencode.json", "opencode.jsonc"} {
			text := p.Texts[name]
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
		return &ApplyResult{Effect: "published", EditorRevision: &EditorRevision{Settings: "absent", Sources: sources}}, nil
	}
	published, err := ReadSettings(paths.Settings)
	if err != nil {
		return nil, err
	}
	if published == nil || published.Revision != revision {
		return nil, configedit.Refuse("activation-pending")
	}
	effective := effectiveValues(p.Values)
	if err := resolveProfile(published, ProfileDefault, effective); err != nil {
		return nil, err
	}
	if err := resolveProfile(published, ProfileFallback, effective); err != nil {
		return nil, err
	}
	tokens, err := SourceTokens(paths)
	if err != nil {
		return nil, err
	}
	return &ApplyResult{
		Effect:         "published",
		EditorRevision: &EditorRevision{Settings: published.Revision, Sources: tokens},
		Settings:       published,
	}, nil
}

// RepublishSettings rewrites only agent-settings.json with a fresh artifact id
// for an inventory OpenCode reconciliation.
func RepublishSettings(paths Paths, expected EditorRevision, artifactID string) (*ApplyResult, error) {
	if !ValidUUID(artifactID) {
		return nil, malformed()
	}
	claim, err := configedit.ClaimLock(paths.Lock)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	settings, current, err := currentState(paths)
	if err != nil {
		return nil, err
	}
	if !sameRevision(current, expected) {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	if settings == nil {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	p, err := loadProject(paths)
	if err != nil {
		return nil, err
	}
	settingsRaw, revision, err := settingsDocument(settings.Reviewers, settings.Builders, artifactID, p.Texts)
	if err != nil {
		return nil, err
	}
	candidate := &configedit.FileCandidate{Path: paths.Settings, Content: settingsRaw, Cap: SettingsCap}
	verify := func() error {
		now := ""
		for _, name := range []string{"opencode.json", "opencode.jsonc"} {
			path := paths.OpenCodeJSON
			if name == "opencode.jsonc" {
				path = paths.OpenCodeJSONC
			}
			token, err := configedit.SourceToken(path, SourceCap, "agent-settings")
			if err != nil {
				return err
			}
			expectedToken := expected.Sources.OpenCodeJSON
			if name == "opencode.jsonc" {
				expectedToken = expected.Sources.OpenCodeJSONC
			}
			if token != expectedToken {
				return configedit.Refuse("agent-settings-source-changed")
			}
		}
		settingsNow, err := ReadSettings(paths.Settings)
		if err != nil {
			return err
		}
		if settingsNow != nil {
			now = settingsNow.Revision
		} else {
			now = "absent"
		}
		if now != expected.Settings {
			return configedit.Refuse("agent-settings-source-changed")
		}
		return nil
	}
	pending, err := configedit.PublishTwoPhase(artifactID, nil, candidate, verify)
	if err != nil {
		return nil, err
	}
	if pending {
		return &ApplyResult{Effect: "activation-pending"}, nil
	}
	published, err := ReadSettings(paths.Settings)
	if err != nil {
		return nil, err
	}
	if published == nil || published.Revision != revision {
		return nil, configedit.Refuse("activation-pending")
	}
	tokens, err := SourceTokens(paths)
	if err != nil {
		return nil, err
	}
	return &ApplyResult{
		Effect:         "published",
		EditorRevision: &EditorRevision{Settings: published.Revision, Sources: tokens},
		Settings:       published,
	}, nil
}

// SortStringSet is a small helper used by tests.
func SortStringSet(set map[string]bool) []string {
	out := make([]string, 0, len(set))
	for key := range set {
		out = append(out, key)
	}
	sort.Strings(out)
	return out
}
