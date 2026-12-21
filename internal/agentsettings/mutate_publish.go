package agentsettings

import (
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
	if intent.Kind == "save-settings" && intent.Builders == nil {
		return applyReviewersOnly(paths, intent, expected, operationID)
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
	var settingsRaw []byte
	var revision string
	var documentReviewers Reviewers
	var documentRouting ReviewerRouting
	var documentBuilders *Builders
	if intent.Kind == "save-settings" || settings != nil {
		if intent.Kind == "save-settings" {
			documentReviewers = *intent.Reviewers
			documentRouting = *intent.ReviewerRouting
			if intent.Builders != nil {
				copied := *intent.Builders
				documentBuilders = &copied
			}
		} else {
			documentReviewers = settings.Reviewers
			documentRouting = settings.ReviewerRouting
			if settings.Builders != nil {
				copied := *settings.Builders
				documentBuilders = &copied
			}
			if intent.Kind == "bind-credential" && documentBuilders != nil {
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
		preserveV1 := false
		if intent.Kind == "save-settings" {
			preserveV1 = intent.PreserveV1 && settings != nil && settings.SchemaVersion == 1
		} else if settings != nil && settings.SchemaVersion == 1 {
			preserveV1 = true
		}
		if preserveV1 {
			if documentBuilders == nil {
				return nil, malformed()
			}
			settingsRaw, revision, err = settingsDocumentV1(documentReviewers, *documentBuilders, operationID, candidateSources(p.Texts))
		} else {
			settingsRaw, revision, err = settingsDocument(documentReviewers, documentRouting, documentBuilders, operationID, candidateSources(p.Texts))
		}
		if err != nil {
			return nil, err
		}
		if documentBuilders != nil {
			candidateSettings := &AgentSettings{Builders: documentBuilders}
			effective := effectiveValues(p.Values)
			if err := resolveProfile(candidateSettings, ProfileDefault, effective, p.discoveredNPM); err != nil {
				return nil, err
			}
			if err := resolveProfile(candidateSettings, ProfileFallback, effective, p.discoveredNPM); err != nil {
				return nil, err
			}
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
	result, err := publishUnderLock(paths, expected, operationID, nativeCandidates, settingsRaw, revision)
	if err != nil {
		return nil, err
	}
	if settingsRaw == nil && result.Effect == "published" {
		result.EditorRevision = &EditorRevision{Settings: "absent", Sources: candidateSources(p.Texts)}
	}
	return result, nil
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
	var settingsRaw []byte
	var revision string
	if settings.SchemaVersion == 1 {
		if settings.Builders == nil {
			return nil, malformed()
		}
		settingsRaw, revision, err = settingsDocumentV1(settings.Reviewers, *settings.Builders, artifactID, candidateSources(p.Texts))
	} else {
		settingsRaw, revision, err = settingsDocument(settings.Reviewers, settings.ReviewerRouting, settings.Builders, artifactID, candidateSources(p.Texts))
	}
	if err != nil {
		return nil, err
	}
	return publishUnderLock(paths, expected, artifactID, nil, settingsRaw, revision)
}

func applyReviewersOnly(paths Paths, intent Intent, expected EditorRevision, operationID string) (*ApplyResult, error) {
	if err := validateIntent(intent); err != nil {
		return nil, err
	}
	claim, err := configedit.ClaimLock(paths.Lock)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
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
	var documentBuilders *Builders
	sources := SourceRevisions{OpenCodeJSON: "absent", OpenCodeJSONC: "absent"}
	if settings != nil {
		documentBuilders = settings.Builders
		sources = settings.SourceRevisions
	}
	settingsRaw, revision, err := settingsDocument(*intent.Reviewers, *intent.ReviewerRouting, documentBuilders, operationID, sources)
	if err != nil {
		return nil, err
	}
	return publishReviewersOnlyUnderLock(paths, expected, operationID, settingsRaw, revision)
}

func publishReviewersOnlyUnderLock(paths Paths, expected EditorRevision, artifactID string, settingsRaw []byte, revision string) (*ApplyResult, error) {
	candidate := &configedit.FileCandidate{Path: paths.Settings, Content: settingsRaw, Cap: SettingsCap}
	verify := func() error {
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
	return &ApplyResult{
		Effect:         "published",
		EditorRevision: &EditorRevision{Settings: published.Revision, Sources: published.SourceRevisions},
		Settings:       published,
	}, nil
}

func checkNativeSources(paths Paths, expected SourceRevisions) error {
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		path := paths.OpenCodeJSON
		expectedToken := expected.OpenCodeJSON
		if name == "opencode.jsonc" {
			path = paths.OpenCodeJSONC
			expectedToken = expected.OpenCodeJSONC
		}
		token, err := configedit.SourceToken(path, SourceCap, "agent-settings")
		if err != nil {
			return err
		}
		if token != expectedToken {
			return configedit.Refuse("agent-settings-source-changed")
		}
	}
	return nil
}

func readPublishedSettings(paths Paths, revision string) (*ApplyResult, error) {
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

func publishUnderLock(paths Paths, expected EditorRevision, artifactID string, native []configedit.FileCandidate, settingsRaw []byte, revision string) (*ApplyResult, error) {
	var settingsCandidate *configedit.FileCandidate
	if settingsRaw != nil {
		settingsCandidate = &configedit.FileCandidate{Path: paths.Settings, Content: settingsRaw, Cap: SettingsCap}
	}
	verify := func() error {
		if err := checkNativeSources(paths, expected.Sources); err != nil {
			return err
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
	pending, err := configedit.PublishTwoPhase(artifactID, native, settingsCandidate, verify)
	invalidateModelCatalog()
	if err != nil {
		return nil, err
	}
	if pending {
		return &ApplyResult{Effect: "activation-pending"}, nil
	}
	if settingsRaw == nil {
		return &ApplyResult{Effect: "published"}, nil
	}
	return readPublishedSettings(paths, revision)
}
