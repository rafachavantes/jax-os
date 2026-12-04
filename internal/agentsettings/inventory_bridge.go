package agentsettings

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

// RevisionPair mirrors the inventory settings/sources revision pair.
type RevisionPair struct {
	Settings string            `json:"settings"`
	Sources  map[string]string `json:"sources"`
}

// CurrentRevisionPair reads the current settings/sources revision pair.
func CurrentRevisionPair(paths Paths) (RevisionPair, error) {
	settings, err := ReadSettings(paths.Settings)
	if err != nil {
		return RevisionPair{}, err
	}
	sources, err := SourceTokens(paths)
	if err != nil {
		return RevisionPair{}, err
	}
	revision := "absent"
	if settings != nil {
		revision = settings.Revision
	}
	return RevisionPair{
		Settings: revision,
		Sources: map[string]string{
			"opencode.json": sources.OpenCodeJSON, "opencode.jsonc": sources.OpenCodeJSONC,
		},
	}, nil
}

// CandidateRevisionPair computes the post-publication settings pair for a
// candidate OpenCode source text.
func CandidateRevisionPair(paths Paths, targetName, newText, operationID string) (RevisionPair, error) {
	set, err := LoadSources(paths)
	if err != nil {
		return RevisionPair{}, err
	}
	texts := map[string]*string{}
	for name, text := range set.Texts {
		texts[name] = text
	}
	texts[targetName] = &newText
	sources := map[string]string{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		text := texts[name]
		if text == nil {
			sources[name] = "absent"
			continue
		}
		sum := sha256.Sum256([]byte(*text))
		sources[name] = hex.EncodeToString(sum[:])
	}
	revision := strings.ReplaceAll(operationID, "-", "")
	if !ValidUUID(operationID) {
		pair, err := CurrentRevisionPair(paths)
		if err != nil {
			return RevisionPair{}, err
		}
		revision = pair.Settings
	}
	return RevisionPair{Settings: revision, Sources: sources}, nil
}

// PublishOpenCodeCandidate writes one native OpenCode source and republishes
// agent-settings.json, under the shared configuration lock.
func PublishOpenCodeCandidate(paths Paths, targetName, newText, operationID string, expectedSources map[string]string, expectedSettings string) (*ApplyResult, error) {
	claim, err := configedit.ClaimLock(paths.Lock)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	return PublishOpenCodeCandidateUnderLock(paths, targetName, newText, operationID, expectedSources, expectedSettings)
}

// PublishOpenCodeCandidateUnderLock is PublishOpenCodeCandidate for callers
// that already hold the configuration lock.
func PublishOpenCodeCandidateUnderLock(paths Paths, targetName, newText, operationID string, expectedSources map[string]string, expectedSettings string) (*ApplyResult, error) {
	if !ValidUUID(operationID) || (targetName != "opencode.json" && targetName != "opencode.jsonc") {
		return nil, malformed()
	}
	settings, err := ReadSettings(paths.Settings)
	if err != nil {
		return nil, err
	}
	if settings == nil {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	set, err := LoadSources(paths)
	if err != nil {
		return nil, err
	}
	texts := map[string]*string{}
	for name, text := range set.Texts {
		texts[name] = text
	}
	texts[targetName] = &newText
	// pre-check the recorded revision under the claim
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		path := paths.OpenCodeJSON
		if name == "opencode.jsonc" {
			path = paths.OpenCodeJSONC
		}
		token, err := configedit.SourceToken(path, SourceCap, "agent-settings")
		if err != nil {
			return nil, err
		}
		if token != expectedSources[name] {
			return nil, configedit.Refuse("agent-settings-source-changed")
		}
	}
	if settings.Revision != expectedSettings {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	settingsRaw, revision, err := settingsDocument(settings.Reviewers, settings.Builders, operationID, texts)
	if err != nil {
		return nil, err
	}
	nativePath := paths.OpenCodeJSON
	if targetName == "opencode.jsonc" {
		nativePath = paths.OpenCodeJSONC
	}
	verify := func() error {
		for _, name := range []string{"opencode.json", "opencode.jsonc"} {
			path := paths.OpenCodeJSON
			if name == "opencode.jsonc" {
				path = paths.OpenCodeJSONC
			}
			token, err := configedit.SourceToken(path, SourceCap, "agent-settings")
			if err != nil {
				return err
			}
			if token != expectedSources[name] {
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
		if nowRevision != expectedSettings {
			return configedit.Refuse("agent-settings-source-changed")
		}
		return nil
	}
	pending, err := configedit.PublishTwoPhase(operationID,
		[]configedit.FileCandidate{{Path: nativePath, Content: []byte(newText), Cap: SourceCap}},
		&configedit.FileCandidate{Path: paths.Settings, Content: settingsRaw, Cap: SettingsCap},
		verify)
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
