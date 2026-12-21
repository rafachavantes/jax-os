package agentsettings

import (
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

// Snapshot is one sanitized editor snapshot.
type Snapshot struct {
	EditorRevision EditorRevision
	Settings       *AgentSettings
	Connections    []ConnectionChoice
}

func objectMap(value any) map[string]any {
	obj, _ := value.(map[string]any)
	return obj
}

func orderedEntries(value any) configedit.Object {
	obj, _ := value.(configedit.Object)
	return obj
}

func stringValue(obj map[string]any, key string) (string, bool) {
	value, ok := obj[key].(string)
	return value, ok
}

func loadAuthOrdered(path string) (string, []string, map[string]authEntry) {
	raw, err := configedit.ReadFileCapped(path, SourceCap, "agent-settings")
	if err != nil {
		return "unreadable", nil, nil
	}
	if raw == nil {
		return "missing", nil, nil
	}
	ordered, err := configedit.ParseJSONObjectOrdered(string(raw), false)
	if err != nil {
		return "unreadable", nil, nil
	}
	order := make([]string, 0, len(ordered))
	entries := map[string]authEntry{}
	for _, entry := range ordered {
		order = append(order, entry.Key)
		row := objectMap(configedit.OrderedToMap(entry.Value))
		kind, _ := row["type"].(string)
		switch kind {
		case "oauth":
			entries[entry.Key] = authEntry{kind: "oauth"}
		case "api":
			if key, ok := row["key"].(string); ok && key != "" {
				entries[entry.Key] = authEntry{kind: "api-key", key: key}
			}
		}
	}
	return "ok", order, entries
}

func providerVisibility(set *SourceSet) (map[string]bool, map[string]bool) {
	disabled := map[string]bool{}
	var enabled map[string]bool
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		value := set.Values[name]
		if value == nil {
			continue
		}
		if list, ok := value["disabled_providers"].([]any); ok {
			for _, item := range list {
				if text, ok := item.(string); ok {
					disabled[text] = true
				}
			}
		}
		if list, ok := value["enabled_providers"].([]any); ok {
			if enabled == nil {
				enabled = map[string]bool{}
			}
			for _, item := range list {
				if text, ok := item.(string); ok {
					enabled[text] = true
				}
			}
		}
	}
	return disabled, enabled
}

func modelEffortTemplate(src map[string]any) *string {
	variants := objectMap(src["variants"])
	if len(variants) == 0 {
		return nil
	}
	seen := map[string]bool{}
	for _, payload := range variants {
		row := objectMap(payload)
		reasoning := objectMap(row["reasoning"])
		hasNested := false
		if reasoning != nil {
			_, hasNested = reasoning["effort"].(string)
		}
		_, hasFlat := row["reasoningEffort"].(string)
		switch {
		case hasNested && !hasFlat:
			seen["reasoning"] = true
		case hasFlat && !hasNested:
			seen["reasoning_effort"] = true
		default:
			return nil
		}
	}
	if len(seen) != 1 {
		return nil
	}
	for key := range seen {
		text := key
		return &text
	}
	return nil
}

func modelChoice(modelID string, override, catalog any, npm string) *ModelChoice {
	src, ok := override.(map[string]any)
	origin := "override"
	if !ok {
		src, ok = catalog.(map[string]any)
		origin = "catalog"
	}
	if !ok {
		return nil
	}
	efforts := []string{}
	if variants, ok := src["variants"].(map[string]any); ok {
		for key := range variants {
			efforts = append(efforts, key)
		}
		sortEfforts(efforts)
	}
	effectiveNPM := npm
	if effectiveNPM == "" {
		if catalogObj, ok := catalog.(map[string]any); ok {
			effectiveNPM = modelNPM(catalogObj)
		}
	}
	compatible := supportedNPM[effectiveNPM]
	choice := &ModelChoice{
		ID:             modelID,
		Label:          modelID,
		Origin:         origin,
		Efforts:        efforts,
		NoEffort:       len(efforts) == 0,
		Compatible:     compatible,
		EffortTemplate: modelEffortTemplate(src),
	}
	if label, ok := src["name"].(string); ok {
		choice.Label = label
	}
	if !compatible {
		reason := "unsupported-transport"
		choice.Reason = &reason
	}
	if limit, ok := src["limit"].(map[string]any); ok {
		if context, ok := NumericInt(limit["context"]); ok {
			choice.Context = &context
		}
	}
	return choice
}

func credentialRecord(native map[string]any, env map[string]string, authStatus string, entry *authEntry) (string, string) {
	options := objectMap(native["options"])
	key := options["apiKey"]
	if apiKeyPresent(key, env) {
		return "api-key", "present"
	}
	if _, ok := envRefName(key); ok {
		return "api-key", "missing"
	}
	if authStatus == "unreadable" {
		return "unknown", "unreadable"
	}
	if entry != nil {
		if entry.kind == "oauth" {
			return "oauth", "present"
		}
		if entry.kind == "api-key" && entry.key != "" {
			return "api-key", "present"
		}
	}
	return "none", "missing"
}

func apiKeyPresent(key any, env map[string]string) bool {
	if name, ok := envRefName(key); ok {
		return env[name] != ""
	}
	text, ok := key.(string)
	return ok && text != ""
}

func connectionHealth(native map[string]any, auth string, status string, entry *authEntry, env map[string]string) (string, string, *CredentialRef) {
	options := objectMap(native["options"])
	key := options["apiKey"]
	envName, hasEnv := envRefName(key)
	if status == "unreadable" {
		return "unknown", "unavailable", nil
	}
	if auth == "oauth" {
		return "oauth", "oauth-managed", &CredentialRef{Kind: "native"}
	}
	if status == "missing" || auth == "none" {
		if auth == "api-key" && hasEnv {
			return "api-key", "missing", &CredentialRef{Kind: "env", Env: envName}
		}
		if auth == "unknown" {
			return "none", "missing", nil
		}
		return auth, "missing", nil
	}
	if status == "present" && auth == "api-key" {
		if hasEnv {
			return "api-key", "registered", &CredentialRef{Kind: "env", Env: envName}
		}
		return "api-key", "registered", &CredentialRef{Kind: "native"}
	}
	if apiKeyPresent(key, env) {
		if hasEnv {
			return "api-key", "registered", &CredentialRef{Kind: "env", Env: envName}
		}
		return "api-key", "registered", &CredentialRef{Kind: "native"}
	}
	if hasEnv {
		return "api-key", "missing", &CredentialRef{Kind: "env", Env: envName}
	}
	_ = entry
	return "none", "missing", nil
}

func usedBy(settings *AgentSettings, connection, model string, matchModel bool) []ProfileName {
	out := []ProfileName{}
	if settings == nil || settings.Builders == nil {
		return out
	}
	for _, name := range []ProfileName{ProfileDefault, ProfileFallback} {
		row := settings.Builders.Default
		if name == ProfileFallback {
			row = settings.Builders.Fallback
		}
		if row.Connection != connection {
			continue
		}
		if matchModel && row.Model != model {
			continue
		}
		out = append(out, name)
	}
	return out
}

type foundConnection struct {
	native map[string]any
	files  []string
}

// SnapshotOf builds the sanitized editor snapshot natively.
func SnapshotOf(paths Paths, lookupEnv func(string) (string, bool)) (*Snapshot, error) {
	return SnapshotOfWithOptions(paths, SnapshotOptions{LookupEnv: lookupEnv})
}

// SnapshotOfWithOptions builds the snapshot with optional built-in model
// catalog discovery.
func SnapshotOfWithOptions(paths Paths, options SnapshotOptions) (*Snapshot, error) {
	lookupEnv := options.LookupEnv
	settings, err := ReadSettings(paths.Settings)
	if err != nil {
		return nil, err
	}
	tokens, err := SourceTokens(paths) // re-reads, but keeps one token implementation
	if err != nil {
		return nil, err
	}
	set, err := LoadSources(paths)
	if err != nil {
		return nil, err
	}
	authStatus, authOrder, authEntries := loadAuthOrdered(paths.Auth)
	env := map[string]string{}
	fileEnv, err := ReadEnvFile(paths.Env, false)
	if err != nil {
		return nil, err
	}
	for name, value := range fileEnv {
		env[name] = value
	}
	disabled, enabled := providerVisibility(set)
	found := map[string]*foundConnection{}
	order := []string{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		ordered := set.Ordered[name]
		if ordered == nil {
			continue
		}
		providers, ok := configedit.ObjectGet(ordered, "provider")
		if !ok {
			continue
		}
		providersObj := orderedEntries(providers)
		for _, entry := range providersObj {
			native := objectMap(configedit.OrderedToMap(entry.Value))
			if native == nil {
				continue
			}
			row, exists := found[entry.Key]
			if !exists {
				row = &foundConnection{native: native}
				found[entry.Key] = row
				order = append(order, entry.Key)
			}
			row.files = append(row.files, name)
			if name == "opencode.jsonc" {
				row.native = native
			}
		}
	}
	for _, cid := range authOrder {
		if _, exists := found[cid]; exists || !ValidConnectionID(cid) {
			continue
		}
		if _, ok := authEntries[cid]; !ok {
			continue
		}
		found[cid] = &foundConnection{native: map[string]any{}}
		order = append(order, cid)
	}

	// Resolve the env-ref credential table from the protected env file first,
	// then let the injected process lookup override it.
	for _, cid := range order {
		native := found[cid].native
		options := objectMap(native["options"])
		if name, ok := envRefName(options["apiKey"]); ok && lookupEnv != nil {
			if value, ok := lookupEnv(name); ok {
				env[name] = value
			}
		}
	}

	type resolvedAuth struct {
		auth       string
		health     string
		credential *CredentialRef
		explicit   string
	}
	authInfo := map[string]resolvedAuth{}
	catalogConnections := []string{}
	for _, cid := range order {
		if disabled[cid] || (enabled != nil && !enabled[cid]) {
			continue
		}
		native := found[cid].native
		explicitNPM, _ := stringValue(native, "npm")
		var entry *authEntry
		if authEntries != nil {
			if value, ok := authEntries[cid]; ok {
				entry = &value
			}
		}
		auth, status := credentialRecord(native, env, authStatus, entry)
		auth, health, credential := connectionHealth(native, auth, status, entry, env)
		authInfo[cid] = resolvedAuth{auth: auth, health: health, credential: credential, explicit: explicitNPM}
		if auth == "oauth" && explicitNPM == "" {
			continue
		}
		catalogConnections = append(catalogConnections, cid)
	}
	catalogs := discoverCatalogs(options.Context, options.ModelLister, paths.OpenCodeDir, catalogConnections)
	connections := []ConnectionChoice{}
	for _, cid := range order {
		if disabled[cid] || (enabled != nil && !enabled[cid]) {
			continue
		}
		row := found[cid]
		native := row.native
		info := authInfo[cid]
		catalog := catalogs[cid]
		npm := info.explicit
		if npm == "" {
			if candidate := catalogNPM(catalog); supportedNPM[candidate] {
				npm = candidate
			}
		}
		baseURL, unsafe := dtoURL(native)
		ambiguous := len(row.files) > 1
		auth, health, credential := info.auth, info.health, info.credential
		label := cid
		if text, ok := stringValue(native, "name"); ok {
			label = text
		}
		var adapter *string
		if npm != "" {
			for name, candidate := range adapterNPM {
				if candidate == npm {
					adapter = &name
				}
			}
			if adapter == nil {
				value := npm
				adapter = &value
			}
		}
		models := []ModelChoice{}
		blacklist := stringSet(native["blacklist"])
		var whitelist map[string]bool
		if list, ok := native["blacklist"].([]any); ok {
			blacklist = stringSet(list)
		}
		if list, ok := native["whitelist"].([]any); ok {
			whitelist = stringSet(list)
		}
		nativeModels := objectMap(native["models"])
		modelOrder := []string{}
		if orderedModels, ok := native["models"].(map[string]any); ok {
			_ = orderedModels
		}
		// Preserve source model order through the ordered document.
		if orderedProvider := orderedProviderEntry(set, cid); orderedProvider != nil {
			if modelsValue, ok := configedit.ObjectGet(orderedProvider, "models"); ok {
				for _, entry := range orderedEntries(modelsValue) {
					modelOrder = append(modelOrder, entry.Key)
				}
			}
		}
		if len(modelOrder) == 0 {
			for id := range nativeModels {
				modelOrder = append(modelOrder, id)
			}
			sort.Strings(modelOrder)
		}
		seenModels := map[string]bool{}
		inSourceOrder := map[string]bool{}
		for _, mid := range modelOrder {
			inSourceOrder[mid] = true
		}
		for _, mid := range catalogModelIDs(catalog) {
			if !inSourceOrder[mid] {
				modelOrder = append(modelOrder, mid)
			}
		}
		for _, mid := range modelOrder {
			if seenModels[mid] || strings.HasPrefix(mid, "jaxflow-builder-") || blacklist[mid] {
				continue
			}
			if whitelist != nil && !whitelist[mid] {
				continue
			}
			seenModels[mid] = true
			if choice := modelChoice(mid, nativeModels[mid], catalog[mid], npm); choice != nil {
				models = append(models, *choice)
			}
		}
		var reason *string
		if ambiguous {
			text := "native-config-ambiguous"
			reason = &text
		} else if unsafe {
			text := "unsupported-address"
			reason = &text
		} else if auth == "oauth" {
			text := "oauth-managed"
			reason = &text
		}
		connections = append(connections, ConnectionChoice{
			ID:         cid,
			Label:      label,
			Adapter:    adapter,
			BaseURL:    baseURL,
			Auth:       auth,
			Health:     health,
			Credential: credential,
			Editable:   !ambiguous && !unsafe && auth != "oauth",
			Reason:     reason,
			UsedBy:     usedBy(settings, cid, "", false),
			Models:     models,
		})
	}
	revision := "absent"
	if settings != nil {
		revision = settings.Revision
	}
	return &Snapshot{
		EditorRevision: EditorRevision{Settings: revision, Sources: tokens},
		Settings:       settings,
		Connections:    connections,
	}, nil
}

func orderedProviderEntry(set *SourceSet, cid string) configedit.Object {
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		ordered := set.Ordered[name]
		if ordered == nil {
			continue
		}
		providers, ok := configedit.ObjectGet(ordered, "provider")
		if !ok {
			continue
		}
		for _, entry := range orderedEntries(providers) {
			if entry.Key == cid {
				return orderedEntries(entry.Value)
			}
		}
	}
	return nil
}

func stringSet(value any) map[string]bool {
	out := map[string]bool{}
	switch list := value.(type) {
	case []any:
		for _, item := range list {
			if text, ok := item.(string); ok {
				out[text] = true
			}
		}
	case []string:
		for _, text := range list {
			out[text] = true
		}
	}
	return out
}

func dtoURL(native map[string]any) (*string, bool) {
	options := objectMap(native["options"])
	raw, ok := options["baseURL"].(string)
	if !ok {
		return nil, false
	}
	if !ValidateBaseURL(raw) {
		return nil, true
	}
	value := raw
	return &value, false
}

// SanitizeConnections strips internal builder aliases from a connection list.
func SanitizeConnections(rows []ConnectionChoice) []ConnectionChoice {
	out := make([]ConnectionChoice, 0, len(rows))
	for _, row := range rows {
		models := make([]ModelChoice, 0, len(row.Models))
		for _, model := range row.Models {
			if strings.HasPrefix(model.ID, "jaxflow-builder-") {
				continue
			}
			models = append(models, model)
		}
		row.Models = models
		out = append(out, row)
	}
	return out
}
