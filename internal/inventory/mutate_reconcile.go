package inventory

import (
	"path/filepath"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
)

// Revision reads the current revision without eligibility checks.
func Revision(roots Roots, itemID string, executor *Executor) (*Readback, error) {
	if !hex64RE.MatchString(itemID) {
		return nil, configedit.Refuse("inventory-malformed")
	}
	if executor != nil {
		name := string(*executor)
		if name != "claude" && name != "codex" && name != "opencode" && name != "agy" {
			return nil, configedit.Refuse("inventory-malformed")
		}
		snapshot := Snapshot(roots)
		bucket := snapshot.Executors[name]
		if !bucket.OK {
			return nil, configedit.Refuse("inventory-source-unavailable")
		}
		readback := &Readback{}
		if *executor == ExecutorOpenCode {
			readback.Settings = publishedSettingsRevision(roots)
		}
		for _, item := range bucket.Items {
			if item.ID == itemID {
				readback.Revision = RevisionFor(roots, item)
				return readback, nil
			}
		}
		readback.Revision = "absent"
		return readback, nil
	}
	item, _, err := findItem(roots, itemID)
	if err != nil {
		if code, _ := configedit.CodeOf(err); code == "inventory-item-unknown" {
			return &Readback{Revision: "absent"}, nil
		}
		return nil, err
	}
	return &Readback{Revision: RevisionFor(roots, item)}, nil
}

func publishedSettingsRevision(roots Roots) *RevisionPair {
	settings, err := agentsettings.ReadSettings(filepath.Join(roots.JaxOS, "agent-settings.json"))
	if err != nil || settings == nil {
		return &RevisionPair{Settings: "absent", Sources: map[string]string{}}
	}
	return &RevisionPair{
		Settings: settings.Revision,
		Sources: map[string]string{
			"opencode.json": settings.SourceRevisions.OpenCodeJSON, "opencode.jsonc": settings.SourceRevisions.OpenCodeJSONC,
		},
	}
}

// Reconcile republishes agent-settings.json only for a recorded candidate,
// with a fresh artifact UUID so an existing operation backup never collides.
func Reconcile(roots Roots, expected RevisionPair, operationID string) (map[string]any, error) {
	paths := pathsFor(roots)
	editorExpected := agentsettings.EditorRevision{
		Settings: expected.Settings,
		Sources: agentsettings.SourceRevisions{
			OpenCodeJSON:  expected.Sources["opencode.json"],
			OpenCodeJSONC: expected.Sources["opencode.jsonc"],
		},
	}
	artifactID := configedit.NewUUID()
	result, err := agentsettings.RepublishSettings(paths, editorExpected, artifactID)
	if err != nil {
		return nil, err
	}
	return applyResultMap(result), nil
}

// ReconcileConfirmation computes the client confirmation digest.
func ReconcileConfirmation(candidateDigest string, sources map[string]string) string {
	return configedit.SHA256Hex(configedit.MarshalValue(map[string]any{
		"candidateDigest": candidateDigest,
		"sources":         sources,
	}))
}

// CheckUUID reports whether value is a canonical UUID.
func CheckUUID(value string) bool { return uuidRE.MatchString(value) }
