package inventory

import (
	"os"
	"path/filepath"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
)

func pathsFor(roots Roots) agentsettings.Paths {
	userHome := filepath.Dir(roots.ClaudeDir)
	paths := agentsettings.DefaultPaths(roots.JaxOS, userHome)
	paths.OpenCodeDir = roots.OpenCodeDir
	paths.OpenCodeJSON = filepath.Join(roots.OpenCodeDir, "opencode.json")
	paths.OpenCodeJSONC = filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
	return paths
}

func toInventoryPair(pair agentsettings.RevisionPair) *RevisionPair {
	return &RevisionPair{Settings: pair.Settings, Sources: pair.Sources}
}

// Preview describes the effect of one finite change.
func Preview(roots Roots, itemID string, change Change, provenance any) (*PreviewData, error) {
	valid := false
	for _, candidate := range Changes {
		if candidate == change {
			valid = true
		}
	}
	if !valid {
		return nil, configedit.Refuse("inventory-unsupported")
	}
	item, _, err := findItem(roots, itemID)
	if err != nil {
		return nil, err
	}
	if item.Executor == ExecutorAgy {
		return nil, configedit.Refuse("inventory-unsupported")
	}
	revision := RevisionFor(roots, item)
	if revision == "" {
		return nil, configedit.Refuse("inventory-permissions")
	}
	preview := &PreviewData{ItemID: itemID, Change: change, Revision: revision, RequiresNewSession: true}
	if item.Path != "" {
		preview.Targets = []string{item.Path}
	} else {
		preview.Targets = []string{}
	}
	switch change {
	case ChangeDisable, ChangeEnable:
		if change == ChangeDisable {
			if err := requireCapability(item, ChangeDisable); err != nil {
				return nil, err
			}
		} else if err := requireEnable(roots, item, provenance); err != nil {
			return nil, err
		}
		verb := "disable"
		if change == ChangeEnable {
			verb = "enable"
		}
		if item.Kind == KindPlugin {
			effect := verb + " plugin " + item.Name
			preview.Effect = &effect
			if change == ChangeDisable {
				preview.Restoration = map[string]any{
					"selector": item.Registration, "prior": item.State != "disabled", "priorPresent": true,
				}
			}
		} else {
			effect := verb + " skill " + item.Name
			preview.Effect = &effect
			if change == ChangeDisable {
				preview.Restoration = disableRestoration(roots, item)
			}
		}
	case ChangeRemoveRegistration:
		allowedOrigin := item.Origin == "registration-link" || (item.Executor == ExecutorOpenCode && item.Origin == "config-array")
		if !allowedOrigin {
			return nil, configedit.Refuse("inventory-unsupported")
		}
		if err := requireCapability(item, ChangeRemoveRegistration); err != nil {
			return nil, err
		}
		effect := "remove registration " + item.Name + " (files remain)"
		preview.Effect = &effect
		preview.RequiresNewSession = false
	case ChangeRemoveInstallation:
		if item.Origin != "independent" && item.Origin != "local-file" {
			return nil, configedit.Refuse("inventory-unsupported")
		}
		if err := ownershipProof(roots, item.Path); err != nil {
			return nil, err
		}
		effect := "quarantine installation " + item.Name + " (recoverable)"
		preview.Effect = &effect
		recovery := filepath.Join(roots.JaxOS, "removed-tools", "<operation>", filepath.Base(item.Path))
		preview.Recovery = &recovery
		preview.RequiresNewSession = false
	}
	return preview, nil
}

// Prepare computes the checked pre-effect facts without writing.
func Prepare(roots Roots, itemID string, change Change, expectedRevision string, provenance any, operationID string) (*Preparation, error) {
	valid := false
	for _, candidate := range Changes {
		if candidate == change {
			valid = true
		}
	}
	if !valid {
		return nil, configedit.Refuse("inventory-unsupported")
	}
	if !hex64RE.MatchString(expectedRevision) {
		return nil, configedit.Refuse("inventory-malformed")
	}
	item, executor, err := findItem(roots, itemID)
	if err != nil {
		return nil, err
	}
	if executor == ExecutorAgy {
		return nil, configedit.Refuse("inventory-unsupported")
	}
	before := RevisionFor(roots, item)
	if before != expectedRevision {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	persists := change == ChangeDisable || change == ChangeEnable
	provOut := asMap(provenance)
	switch change {
	case ChangeDisable:
		if err := requireCapability(item, ChangeDisable); err != nil {
			return nil, err
		}
	case ChangeEnable:
		if err := requireEnable(roots, item, provenance); err != nil {
			return nil, err
		}
	case ChangeRemoveRegistration:
		allowedOrigin := item.Origin == "registration-link" || (executor == ExecutorOpenCode && item.Origin == "config-array")
		if !allowedOrigin {
			return nil, configedit.Refuse("inventory-unsupported")
		}
		if err := requireCapability(item, ChangeRemoveRegistration); err != nil {
			return nil, err
		}
	case ChangeRemoveInstallation:
		if item.Origin != "independent" && item.Origin != "local-file" {
			return nil, configedit.Refuse("inventory-unsupported")
		}
		if err := ownershipProof(roots, item.Path); err != nil {
			return nil, err
		}
	}
	candidateText := (*string)(nil)
	needsCandidate := persists || (executor == ExecutorOpenCode && change == ChangeRemoveRegistration)
	if needsCandidate {
		text, prov, err := candidateEdit(roots, item, change, provenance)
		if err != nil {
			return nil, err
		}
		candidateText = text
		if change == ChangeDisable {
			provOut = asMap(prov)
		}
	}
	candidateDigest := "absent"
	if persists && candidateText != nil {
		candidateDigest = revisionWithSource(roots, item, []byte(*candidateText))
	}
	var settingsExpected *RevisionPair
	var settingsCandidate *RevisionPair
	if executor == ExecutorOpenCode {
		pair, err := agentsettings.CurrentRevisionPair(pathsFor(roots))
		if err == nil {
			settingsExpected = toInventoryPair(pair)
		}
		if candidateText != nil {
			candidatePair, err := agentsettings.CandidateRevisionPair(pathsFor(roots), opencodeSourceName(roots, item), *candidateText, operationID)
			if err == nil {
				settingsCandidate = toInventoryPair(candidatePair)
			}
		}
	}
	return &Preparation{
		ItemID: itemID, Change: change, BeforeDigest: before, CandidateDigest: candidateDigest,
		Provenance: provOut, SettingsExpected: settingsExpected, SettingsCandidate: settingsCandidate,
		Executor: executor, Selector: item.Registration, Target: item.Path,
	}, nil
}

func opencodeSourceName(roots Roots, item Item) string {
	name := filepath.Base(item.Path)
	if name == "opencode.json" || name == "opencode.jsonc" {
		return name
	}
	if _, err := os.Stat(filepath.Join(roots.OpenCodeDir, "opencode.jsonc")); err == nil {
		return "opencode.jsonc"
	}
	return "opencode.json"
}
