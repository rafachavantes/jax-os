package inventory

import (
	"os"
	"path/filepath"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
	"golang.org/x/sys/unix"
)

// Apply executes one change under the appropriate lock.
func Apply(roots Roots, itemID string, change Change, expectedRevision, operationID string, provenance any) (map[string]any, error) {
	valid := false
	for _, candidate := range Changes {
		if candidate == change {
			valid = true
		}
	}
	if !valid {
		return nil, configedit.Refuse("inventory-unsupported")
	}
	if !uuidRE.MatchString(operationID) || !hex64RE.MatchString(expectedRevision) {
		return nil, configedit.Refuse("inventory-malformed")
	}
	item, _, err := findItem(roots, itemID)
	if err != nil {
		return nil, err
	}
	before := RevisionFor(roots, item)
	result, err := applyEffect(roots, item, change, expectedRevision, operationID, provenance)
	if err != nil {
		return nil, err
	}
	if result == nil {
		result = map[string]any{}
	}
	if _, ok := result["beforeDigest"]; !ok {
		result["beforeDigest"] = before
	}
	if candidate, ok := currentRevision(roots, itemID); ok {
		result["candidateDigest"] = candidate
	}
	return result, nil
}

func currentRevision(roots Roots, itemID string) (string, bool) {
	item, _, err := findItem(roots, itemID)
	if err != nil {
		if code, _ := configedit.CodeOf(err); code == "inventory-item-unknown" {
			return "absent", true
		}
		return "", false
	}
	revision := RevisionFor(roots, item)
	if revision == "" {
		return "", false
	}
	return revision, true
}

func applyEffect(roots Roots, item Item, change Change, expectedRevision, operationID string, provenance any) (map[string]any, error) {
	if item.Executor == ExecutorAgy {
		return nil, configedit.Refuse("inventory-unsupported")
	}
	if change == ChangeEnable && item.Kind == KindSkill {
		if err := requireEnable(roots, item, provenance); err != nil {
			return nil, err
		}
	}
	switch change {
	case ChangeRemoveRegistration:
		if item.Origin == "registration-link" {
			return removeRegistrationLink(roots, item, expectedRevision)
		}
		if item.Executor == ExecutorOpenCode && item.Origin == "config-array" {
			return opencodeRemovePlugin(roots, item, operationID, expectedRevision)
		}
		return nil, configedit.Refuse("inventory-unsupported")
	case ChangeRemoveInstallation:
		if item.Origin != "independent" && item.Origin != "local-file" {
			return nil, configedit.Refuse("inventory-unsupported")
		}
		destination, err := quarantine(roots, item, operationID, expectedRevision)
		if err != nil {
			return nil, err
		}
		return map[string]any{"effect": "applied", "recovery": destination, "requiresNewSession": false}, nil
	}
	switch item.Executor {
	case ExecutorClaude:
		return claudeChange(roots, item, change, expectedRevision, operationID, provenance)
	case ExecutorCodex:
		return codexChange(roots, item, change, expectedRevision, operationID, provenance)
	case ExecutorOpenCode:
		if item.Kind == KindSkill {
			return opencodeSkillChange(roots, item, change, operationID, provenance, expectedRevision)
		}
	}
	return nil, configedit.Refuse("inventory-unsupported")
}

func inventoryClaim(roots Roots) (*configedit.LockClaim, error) {
	return configedit.ClaimLock(filepath.Join(roots.JaxOS, "inventory.lock"))
}

func claudeChange(roots Roots, item Item, change Change, expectedRevision, operationID string, provenance any) (map[string]any, error) {
	claim, err := inventoryClaim(roots)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	path := filepath.Join(roots.ClaudeDir, "settings.json")
	rootText, err := readText(path)
	if err != nil {
		return nil, err
	}
	doc, err := parseJSONText(rootText)
	if err != nil {
		return nil, err
	}
	if RevisionFor(roots, item) != expectedRevision {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	var edited *string
	var prov any
	if item.Kind == KindSkill && (item.Origin == "independent" || item.Origin == "skill-override") {
		edited, prov, err = claudeSkillText(rootText, doc, item, change, provenance)
	} else {
		edited, prov, err = claudeEditText(rootText, doc, item, change)
	}
	if err != nil {
		return nil, err
	}
	expected := []byte{}
	if rootText != nil {
		expected = []byte(*rootText)
	}
	if err := configedit.PublishFileAtomic(path, expected, []byte(*edited), operationID); err != nil {
		return nil, err
	}
	return map[string]any{"effect": "applied", "provenance": prov, "requiresNewSession": true}, nil
}

func codexChange(roots Roots, item Item, change Change, expectedRevision, operationID string, provenance any) (map[string]any, error) {
	claim, err := inventoryClaim(roots)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	path := filepath.Join(roots.CodexDir, "config.toml")
	raw, err := readBytes(path)
	if err != nil {
		return nil, err
	}
	text := ""
	if raw != nil {
		text = string(raw)
	}
	if RevisionFor(roots, item) != expectedRevision {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	var edited string
	var prov map[string]any
	if item.Kind == KindPlugin {
		edited, prior, err := configedit.EditCodexPluginEnabled(text, item.Registration, change == ChangeEnable)
		if err != nil {
			return nil, err
		}
		prov = map[string]any{"prior": prior}
		if err := configedit.PublishFileAtomic(path, raw, []byte(edited), operationID); err != nil {
			return nil, err
		}
		return map[string]any{"effect": "applied", "provenance": prov, "requiresNewSession": true}, nil
	}
	edited, prov, err = configedit.EditCodexSkillEnabled(text, codexSkillPath(item), change == ChangeEnable, asMap(provenance))
	if err != nil {
		return nil, err
	}
	if change == ChangeDisable {
		prov["digest"] = ManagedDisableDigestFrom(ExecutorCodex, KindSkill, item.Registration, []byte(edited))
	}
	if err := configedit.PublishFileAtomic(path, raw, []byte(edited), operationID); err != nil {
		return nil, err
	}
	return map[string]any{"effect": "applied", "provenance": prov, "requiresNewSession": true}, nil
}

func sourceTokensFrom(set *agentsettings.SourceSet) map[string]string {
	out := map[string]string{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		if text := set.Texts[name]; text != nil {
			out[name] = configedit.SHA256Hex([]byte(*text))
		} else {
			out[name] = "absent"
		}
	}
	return out
}

// openCodeBeforeLoadSources is an internal test hook invoked under
// agent-settings.lock immediately before loading OpenCode sources.
var openCodeBeforeLoadSources func()

func loadOpenCodeSourcesLocked(paths agentsettings.Paths) (*agentsettings.SourceSet, error) {
	if openCodeBeforeLoadSources != nil {
		openCodeBeforeLoadSources()
	}
	return agentsettings.LoadSources(paths)
}

func opencodeSourceNameFromSet(item Item, set *agentsettings.SourceSet) string {
	name := filepath.Base(item.Path)
	if name == "opencode.json" || name == "opencode.jsonc" {
		return name
	}
	if set != nil && set.Texts["opencode.jsonc"] != nil {
		return "opencode.jsonc"
	}
	return "opencode.json"
}

func opencodeRemovePlugin(roots Roots, item Item, operationID, expectedRevision string) (map[string]any, error) {
	paths := pathsFor(roots)
	claim, err := configedit.ClaimLock(paths.Lock)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	set, err := loadOpenCodeSourcesLocked(paths)
	if err != nil {
		return nil, err
	}
	if revisionFromOpenCodeSet(roots, item, set) != expectedRevision {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	settings, err := agentsettings.ReadSettings(paths.Settings)
	if err != nil {
		return nil, err
	}
	if settings == nil {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	text, _, err := candidateEditWithSet(roots, item, ChangeRemoveRegistration, nil, set)
	if err != nil {
		return nil, err
	}
	result, err := agentsettings.PublishOpenCodeCandidateUnderLock(paths, filepath.Base(item.Path), *text, operationID, sourceTokensFrom(set), settings.Revision)
	if err != nil {
		return nil, err
	}
	return applyResultMap(result), nil
}

func opencodeSkillChange(roots Roots, item Item, change Change, operationID string, provenance any, expectedRevision string) (map[string]any, error) {
	paths := pathsFor(roots)
	claim, err := configedit.ClaimLock(paths.Lock)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	set, err := loadOpenCodeSourcesLocked(paths)
	if err != nil {
		return nil, err
	}
	if revisionFromOpenCodeSet(roots, item, set) != expectedRevision {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	settings, err := agentsettings.ReadSettings(paths.Settings)
	if err != nil {
		return nil, err
	}
	if settings == nil {
		return nil, configedit.Refuse("agent-settings-source-changed")
	}
	text, prov, err := candidateEditWithSet(roots, item, change, provenance, set)
	if err != nil {
		return nil, err
	}
	result, err := agentsettings.PublishOpenCodeCandidateUnderLock(paths, opencodeSourceNameFromSet(item, set), *text, operationID, sourceTokensFrom(set), settings.Revision)
	if err != nil {
		return nil, err
	}
	out := applyResultMap(result)
	if change == ChangeDisable {
		out["provenance"] = prov
	}
	return out, nil
}

func applyResultMap(result *agentsettings.ApplyResult) map[string]any {
	if result == nil {
		return map[string]any{}
	}
	out := map[string]any{"effect": result.Effect}
	if result.EditorRevision != nil {
		out["editor_revision"] = result.EditorRevision
	}
	if result.Settings != nil {
		out["settings"] = result.Settings
	}
	return out
}

func removeRegistrationLink(roots Roots, item Item, expectedRevision string) (map[string]any, error) {
	link := item.Path
	if RevisionFor(roots, item) != expectedRevision {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	var info unix.Stat_t
	if err := unix.Lstat(link, &info); err != nil {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	if info.Mode&unix.S_IFMT != unix.S_IFLNK {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	if item.CanonicalTarget != nil {
		target, err := os.Readlink(link)
		if err != nil || target != *item.CanonicalTarget {
			return nil, configedit.Refuse("inventory-source-changed")
		}
	}
	claim, err := inventoryClaim(roots)
	if err != nil {
		return nil, err
	}
	defer func() { _ = claim.Close() }()
	var current unix.Stat_t
	if err := unix.Lstat(link, &current); err != nil || current.Ino != info.Ino || current.Dev != info.Dev {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	parent := filepath.Dir(link)
	parentFD, err := configedit.OpenDirNoFollow(parent, false)
	if err != nil {
		return nil, err
	}
	defer func() { _ = unix.Close(parentFD) }()
	if err := configedit.RequireSameDirectory(parentFD, parent); err != nil {
		return nil, err
	}
	if err := unix.Unlinkat(parentFD, filepath.Base(link), 0); err != nil {
		return nil, configedit.Refuse("inventory-permissions")
	}
	_ = unix.Fsync(parentFD)
	return map[string]any{"effect": "applied", "recovery": nil, "requiresNewSession": false}, nil
}
