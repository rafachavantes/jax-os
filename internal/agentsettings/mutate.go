package agentsettings

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

// Intent is one validated mutation request.
type Intent struct {
	Kind            string
	Reviewers       *Reviewers
	ReviewerRouting *ReviewerRouting
	Builders        *Builders
	PreserveV1      bool
	Connection      *ConnectionDraft
	Model           map[string]any
	ModelID         string
	Credential      *CredentialRef
}

// ApplyResult is the publisher's response body.
type ApplyResult struct {
	Effect         string          `json:"effect"`
	EditorRevision *EditorRevision `json:"editor_revision,omitempty"`
	Settings       *AgentSettings  `json:"settings,omitempty"`
	Error          string          `json:"error,omitempty"`
}

type projectState struct {
	Paths    Paths
	Options  MutationOptions
	Texts    map[string]*string
	Values   map[string]map[string]any
	catalogs map[string]map[string]map[string]any
}

func loadProject(paths Paths, options MutationOptions) (*projectState, error) {
	set, err := LoadSources(paths)
	if err != nil {
		return nil, err
	}
	return &projectState{
		Paths:    paths,
		Options:  options,
		Texts:    set.Texts,
		Values:   set.Values,
		catalogs: map[string]map[string]map[string]any{},
	}, nil
}

func (p *projectState) catalogFor(connection string) map[string]map[string]any {
	if p.Options.ModelLister == nil {
		return nil
	}
	if cached, ok := p.catalogs[connection]; ok {
		return cached
	}
	discovered := discoverCatalogs(p.Options.Context, p.Options.ModelLister, p.Paths.OpenCodeDir, []string{connection})
	models := discovered[connection]
	p.catalogs[connection] = models
	return models
}

func (p *projectState) discoveredNPM(connection string) string {
	if candidate := catalogNPM(p.catalogFor(connection)); supportedNPM[candidate] {
		return candidate
	}
	return ""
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
		if intent.Reviewers == nil || intent.ReviewerRouting == nil {
			return malformed()
		}
		fake := map[string]any{
			"schema_version":   int64(2),
			"revision":         strings.Repeat("0", 32),
			"reviewers":        intent.Reviewers,
			"reviewer_routing": intent.ReviewerRouting,
			"builders":         intent.Builders,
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
	return PreviewWithOptions(paths, intent, expected, MutationOptions{})
}

// PreviewWithOptions computes the affected native files and alias diff without
// writing, using optional built-in model catalog discovery.
func PreviewWithOptions(paths Paths, intent Intent, expected EditorRevision, options MutationOptions) (map[string]any, error) {
	if err := validateIntent(intent); err != nil {
		return nil, err
	}
	if intent.Kind == "save-settings" && intent.Builders == nil {
		settings, err := ReadSettings(paths.Settings)
		if err != nil {
			return nil, err
		}
		currentSettingsRev := "absent"
		if settings != nil {
			currentSettingsRev = settings.Revision
		}
		if currentSettingsRev != expected.Settings {
			return nil, configedit.Refuse("agent-settings-source-changed")
		}
		return map[string]any{
			"affected": []string{},
			"aliases":  map[string]any{"before": []aliasBinding{}, "after": []aliasBinding{}},
		}, nil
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
	p, err := loadProject(paths, options)
	if err != nil {
		return nil, err
	}
	before := bindingsFromValues(p.Values)
	var affected []string
	var after []aliasBinding
	authStatus, authEntries := readAuthFile(paths.Auth)
	_ = authStatus
	if intent.Kind == "save-settings" {
		affected, err = p.projectSettings(intent, settings, authEntries)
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

// SortStringSet is a small helper used by tests.
func SortStringSet(set map[string]bool) []string {
	out := make([]string, 0, len(set))
	for key := range set {
		out = append(out, key)
	}
	sort.Strings(out)
	return out
}
