package agentsettings

import (
	"crypto/sha256"
	"encoding/hex"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

// Apply publishes an intent under the configuration lock.
func Apply(paths Paths, intent Intent, expected EditorRevision, operationID string) (*ApplyResult, error) {
	return ApplyWithOptions(paths, intent, expected, operationID, MutationOptions{})
}

// ApplyWithOptions publishes an intent under the configuration lock with
// optional built-in model catalog discovery.
func ApplyWithOptions(paths Paths, intent Intent, expected EditorRevision, operationID string, options MutationOptions) (*ApplyResult, error) {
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
	p, err := loadProject(paths, options)
	if err != nil {
		return nil, err
	}
	var affected []string
	authStatus, authEntries := readAuthFile(paths.Auth)
	_ = authStatus
	if intent.Kind == "save-settings" {
		affected, err = p.projectSettings(intent, settings, authEntries)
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
	var documentReviewers Reviewers
	var documentBuilders Builders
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
		candidateSettings := &AgentSettings{Builders: documentBuilders}
		effective := effectiveValues(p.Values)
		if err := resolveProfile(candidateSettings, ProfileDefault, effective, p.discoveredNPM); err != nil {
			return nil, err
		}
		if err := resolveProfile(candidateSettings, ProfileFallback, effective, p.discoveredNPM); err != nil {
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
	invalidateModelCatalog()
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
	p, err := loadProject(paths, MutationOptions{})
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
	invalidateModelCatalog()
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
