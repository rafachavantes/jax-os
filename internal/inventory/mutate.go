package inventory

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
	"golang.org/x/sys/unix"
)

var (
	hex64RE = regexp.MustCompile(`^[0-9a-f]{64}$`)
	uuidRE  = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
)

var capabilityRefusals = map[string]string{
	"already-disabled":       "inventory-already-settled",
	"already-enabled":        "inventory-already-settled",
	"no-managed-state":       "inventory-no-managed-state",
	"unsupported":            "inventory-unsupported",
	"duplicate-registration": "inventory-unsupported",
}

func asMap(value any) map[string]any {
	obj, _ := value.(map[string]any)
	return obj
}

func findItem(roots Roots, itemID string) (Item, Executor, error) {
	if !hex64RE.MatchString(itemID) {
		return Item{}, "", configedit.Refuse("inventory-malformed")
	}
	snapshot := Snapshot(roots)
	unavailable := ""
	for _, name := range []string{"claude", "codex", "opencode", "agy"} {
		bucket := snapshot.Executors[name]
		if !bucket.OK {
			if bucket.Error != nil {
				unavailable = *bucket.Error
			}
			continue
		}
		for _, item := range bucket.Items {
			if item.ID == itemID {
				return item, Executor(name), nil
			}
		}
	}
	if unavailable != "" {
		return Item{}, "", configedit.Refuse("inventory-source-unavailable")
	}
	return Item{}, "", configedit.Refuse("inventory-item-unknown")
}

func requireCapability(item Item, change Change) error {
	capability, ok := item.Capabilities[string(change)]
	if ok && capability.Available {
		return nil
	}
	reason := ""
	if capability.Reason != nil {
		reason = *capability.Reason
	}
	if code, exists := capabilityRefusals[reason]; exists {
		return configedit.Refuse(code)
	}
	return configedit.Refuse("inventory-unsupported")
}

func requireEnable(roots Roots, item Item, provenance any) error {
	if capability, ok := item.Capabilities["enable"]; ok && capability.Available {
		return nil
	}
	prov := asMap(provenance)
	reason := ""
	if capability, ok := item.Capabilities["enable"]; ok && capability.Reason != nil {
		reason = *capability.Reason
	}
	if item.Kind != KindSkill {
		if code, exists := capabilityRefusals[reason]; exists {
			return configedit.Refuse(code)
		}
		return configedit.Refuse("inventory-unsupported")
	}
	selector, _ := prov["selector"].(string)
	_, hasContainer := prov["container"]
	if selector == "" && !hasContainer {
		if code, exists := capabilityRefusals[reason]; exists {
			return configedit.Refuse(code)
		}
		return configedit.Refuse("inventory-no-managed-state")
	}
	if digest, ok := prov["digest"].(string); ok && digest != "" {
		if ManagedDisableDigest(roots, item.Executor, KindSkill, item.Registration) != digest {
			return configedit.Refuse("inventory-source-changed")
		}
	}
	return nil
}

func codexSkillPath(item Item) string {
	if strings.HasSuffix(item.Registration, "/SKILL.md") {
		return item.Registration
	}
	return item.Registration + "/SKILL.md"
}

func codexSkillEntries(doc map[string]any) []map[string]any {
	skills, _ := doc["skills"].(map[string]any)
	if skills == nil {
		return nil
	}
	switch list := skills["config"].(type) {
	case []map[string]any:
		return list
	case []any:
		out := []map[string]any{}
		for _, item := range list {
			if row, ok := item.(map[string]any); ok {
				out = append(out, row)
			}
		}
		return out
	}
	return nil
}

func disableRestoration(roots Roots, item Item) any {
	switch item.Executor {
	case ExecutorClaude:
		doc, err := parseJSONFile(filepath.Join(roots.ClaudeDir, "settings.json"))
		if err != nil {
			return nil
		}
		overrides, _ := doc["skillOverrides"].(map[string]any)
		if item.Origin == "skill-override" {
			prior := overrides[item.Registration]
			selector := item.Registration
			return map[string]any{"selector": selector, "prior": prior, "priorPresent": prior != nil}
		}
		if item.Origin == "independent" {
			prior := overrides[item.Name]
			return map[string]any{"selector": item.Name, "prior": prior, "priorPresent": prior != nil}
		}
		return nil
	case ExecutorCodex:
		if item.Origin != "config-path" && item.Origin != "independent" {
			return nil
		}
		doc, err := parseTOMLFile(filepath.Join(roots.CodexDir, "config.toml"))
		if err != nil {
			doc = map[string]any{}
		}
		canonical := codexSkillPath(item)
		for _, entry := range codexSkillEntries(doc) {
			if path, _ := entry["path"].(string); path != canonical {
				continue
			}
			prior, present := entry["enabled"]
			return map[string]any{"selector": canonical, "prior": prior, "priorPresent": present}
		}
		skills, _ := doc["skills"].(map[string]any)
		_, hasConfig := skills["config"]
		return map[string]any{
			"selector": canonical, "prior": nil, "priorPresent": false,
			"createdEntry": true, "createdContainer": !hasConfig, "createdRoot": skills == nil,
		}
	case ExecutorOpenCode:
		items, _, err := snapshotOpenCode(roots)
		if err != nil {
			return nil
		}
		for _, candidate := range items {
			if candidate.Kind == KindSkill && candidate.Name == item.Name {
				doc, err := loadOpenCodeDoc(roots)
				if err != nil {
					return nil
				}
				return disableRestorationFrom(doc, item.Name)
			}
		}
		_ = items
		return nil
	}
	return nil
}

func loadOpenCodeDoc(roots Roots) (map[string]any, error) {
	overlayPath := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
	overlay, err := readText(overlayPath)
	if err != nil {
		return nil, err
	}
	if overlay != nil {
		return parseJSONText(overlay)
	}
	base, err := readText(filepath.Join(roots.OpenCodeDir, "opencode.json"))
	if err != nil {
		return nil, err
	}
	return parseJSONText(base)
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
		if persists {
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

func candidateEdit(roots Roots, item Item, change Change, provenance any) (*string, any, error) {
	switch item.Executor {
	case ExecutorClaude:
		rootText, err := readText(filepath.Join(roots.ClaudeDir, "settings.json"))
		if err != nil {
			return nil, nil, err
		}
		doc, err := parseJSONText(rootText)
		if err != nil {
			return nil, nil, err
		}
		if item.Kind == KindSkill && (item.Origin == "independent" || item.Origin == "skill-override") {
			return claudeSkillText(rootText, doc, item, change, provenance)
		}
		return claudeEditText(rootText, doc, item, change)
	case ExecutorCodex:
		raw, err := readBytes(filepath.Join(roots.CodexDir, "config.toml"))
		if err != nil {
			return nil, nil, err
		}
		text := ""
		if raw != nil {
			text = string(raw)
		}
		if item.Kind == KindPlugin {
			edited, prior, err := configedit.EditCodexPluginEnabled(text, item.Registration, change == ChangeEnable)
			if err != nil {
				return nil, nil, err
			}
			return &edited, map[string]any{"prior": prior}, nil
		}
		if item.Kind == KindSkill {
			canonical := codexSkillPath(item)
			edited, prov, err := configedit.EditCodexSkillEnabled(text, canonical, change == ChangeEnable, asMap(provenance))
			if err != nil {
				return nil, nil, err
			}
			if change == ChangeDisable {
				prov["digest"] = ManagedDisableDigestFrom(ExecutorCodex, KindSkill, item.Registration, []byte(edited))
			}
			return &edited, prov, nil
		}
		return nil, nil, configedit.Refuse("inventory-unsupported")
	case ExecutorOpenCode:
		paths := pathsFor(roots)
		set, err := agentsettings.LoadSources(paths)
		if err != nil {
			return nil, nil, err
		}
		targetName := opencodeSourceName(roots, item)
		value := set.Values[targetName]
		if value == nil {
			return nil, nil, configedit.Refuse("inventory-source-changed")
		}
		text := set.Texts[targetName]
		if item.Kind == KindSkill {
			newText, prov, err := opencodeSkillEditText(*text, value, item, change, provenance)
			if err != nil {
				return nil, nil, err
			}
			return newText, prov, nil
		}
		if change == ChangeRemoveRegistration && item.Origin == "config-array" {
			plugins, _ := value["plugin"].([]any)
			removed := []any{}
			count := 0
			for _, entry := range plugins {
				if entry == item.Registration {
					count++
					continue
				}
				removed = append(removed, entry)
			}
			if count != 1 {
				return nil, nil, configedit.Refuse("inventory-source-changed")
			}
			edited, _, err := configedit.ApplyJSONEdits(*text, []configedit.JSONEdit{{Path: []string{"plugin"}, Value: removed}}, strings.HasSuffix(targetName, "jsonc"))
			if err != nil {
				return nil, nil, err
			}
			return &edited, nil, nil
		}
	default:
		return nil, nil, configedit.Refuse("inventory-unsupported")
	}
	return nil, nil, configedit.Refuse("inventory-unsupported")
}

func claudeEditText(rootText *string, doc map[string]any, item Item, change Change) (*string, any, error) {
	if rootText == nil || item.Kind != KindPlugin || item.Origin != "settings" {
		return nil, nil, configedit.Refuse("inventory-format-unsupported")
	}
	plugins, _ := doc["enabledPlugins"].(map[string]any)
	prior, ok := plugins[item.Registration].(bool)
	if !ok {
		return nil, nil, configedit.Refuse("inventory-item-unknown")
	}
	desired := change == ChangeEnable
	if prior == desired {
		return nil, nil, configedit.Refuse("inventory-already-settled")
	}
	edited, _, err := configedit.ApplyJSONEdits(*rootText, []configedit.JSONEdit{{Path: []string{"enabledPlugins", item.Registration}, Value: desired}}, false)
	if err != nil {
		return nil, nil, err
	}
	return &edited, map[string]any{"prior": prior}, nil
}

func claudeSkillText(rootText *string, doc map[string]any, item Item, change Change, provenance any) (*string, any, error) {
	if rootText == nil || strings.TrimSpace(*rootText) == "" {
		return nil, nil, configedit.Refuse("inventory-format-unsupported")
	}
	name := item.Name
	overrides, overridesOK := doc["skillOverrides"].(map[string]any)
	if doc["skillOverrides"] != nil && !overridesOK {
		return nil, nil, configedit.Refuse("inventory-format-unsupported")
	}
	if change == ChangeDisable {
		prior := overrides[name]
		edited, _, err := configedit.ApplyJSONEdits(*rootText, []configedit.JSONEdit{{Path: []string{"skillOverrides", name}, Value: "off"}}, false)
		if err != nil {
			return nil, nil, err
		}
		return &edited, map[string]any{
			"selector": name, "prior": prior, "priorPresent": prior != nil,
			"digest": ManagedDisableDigestFrom(ExecutorClaude, KindSkill, item.Registration, []byte(edited)),
		}, nil
	}
	prov := asMap(provenance)
	selector, _ := prov["selector"].(string)
	if selector != name {
		return nil, nil, configedit.Refuse("inventory-no-managed-state")
	}
	if _, hasPrior := prov["prior"]; !hasPrior {
		return nil, nil, configedit.Refuse("inventory-no-managed-state")
	}
	current := overrides[name]
	if current != "off" {
		return nil, nil, configedit.Refuse("inventory-source-changed")
	}
	priorPresent, _ := prov["priorPresent"].(bool)
	prior := prov["prior"]
	var edit configedit.JSONEdit
	if !priorPresent || prior == nil {
		edit = configedit.JSONEdit{Path: []string{"skillOverrides", name}, Remove: true}
	} else {
		text, ok := prior.(string)
		if !ok || !claudeOverride[text] {
			return nil, nil, configedit.Refuse("inventory-no-managed-state")
		}
		edit = configedit.JSONEdit{Path: []string{"skillOverrides", name}, Value: text}
	}
	edited, _, err := configedit.ApplyJSONEdits(*rootText, []configedit.JSONEdit{edit}, false)
	if err != nil {
		return nil, nil, err
	}
	return &edited, map[string]any{"prior": prior, "priorPresent": priorPresent}, nil
}

func disableRestorationFrom(value map[string]any, name string) any {
	permission, ok := value["permission"]
	if text, ok := permission.(string); ok {
		return map[string]any{"container": "root-scalar", "prior": text}
	}
	permissionMap, ok := permission.(map[string]any)
	if !ok {
		return map[string]any{"selector": name, "prior": nil, "priorPresent": false}
	}
	policy, ok := permissionMap["skill"]
	if text, ok := policy.(string); ok {
		return map[string]any{"container": "skill-scalar", "prior": text}
	}
	if policyMap, ok := policy.(map[string]any); ok {
		prior, present := policyMap[name]
		position := -1
		index := 0
		for key := range policyMap {
			if key == name {
				position = index
			}
			index++
		}
		return map[string]any{"selector": name, "prior": prior, "priorPresent": present && prior != nil, "position": positionIf(present, position)}
	}
	return map[string]any{"selector": name, "prior": nil, "priorPresent": false}
}

func positionIf(present bool, position int) any {
	if !present {
		return nil
	}
	return position
}

func orderedPermissionMap(value map[string]any) []string {
	keys := []string{}
	for key := range value {
		keys = append(keys, key)
	}
	return keys
}

func opencodeDenyEdits(value map[string]any, name string) ([]configedit.JSONEdit, error) {
	permission, ok := value["permission"]
	if text, ok := permission.(string); ok {
		return []configedit.JSONEdit{{Path: []string{"permission"}, Value: configedit.Object{
			{Key: "*", Value: text}, {Key: "skill", Value: configedit.Object{{Key: name, Value: "deny"}}},
		}}}, nil
	}
	permissionMap, ok := permission.(map[string]any)
	if !ok {
		return nil, configedit.Refuse("inventory-format-unsupported")
	}
	policy, present := permissionMap["skill"]
	if text, ok := policy.(string); ok {
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: configedit.Object{
			{Key: "*", Value: text}, {Key: name, Value: "deny"},
		}}}, nil
	}
	if !present || policy == nil {
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: configedit.Object{{Key: name, Value: "deny"}}}}, nil
	}
	if policyMap, ok := policy.(map[string]any); ok {
		ordered := configedit.Object{}
		for _, key := range orderedPermissionMap(policyMap) {
			if key == name {
				continue
			}
			ordered = append(ordered, configedit.ObjectEntry{Key: key, Value: policyMap[key]})
		}
		ordered = append(ordered, configedit.ObjectEntry{Key: name, Value: "deny"})
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: ordered}}, nil
	}
	return nil, configedit.Refuse("inventory-format-unsupported")
}

func opencodeRestoreEdits(value map[string]any, name string, prov map[string]any) ([]configedit.JSONEdit, error) {
	container, _ := prov["container"].(string)
	prior := prov["prior"]
	permission, _ := value["permission"].(map[string]any)
	switch container {
	case "root-scalar":
		skillMap, _ := permission["skill"].(map[string]any)
		if skillMap == nil || len(permission) != 2 || permission["*"] != prior || len(skillMap) != 1 || skillMap[name] != "deny" {
			return nil, configedit.Refuse("inventory-source-changed")
		}
		if text, ok := prior.(string); ok {
			return []configedit.JSONEdit{{Path: []string{"permission"}, Value: text}}, nil
		}
		return []configedit.JSONEdit{{Path: []string{"permission"}, Value: "allow"}}, nil
	case "skill-scalar":
		skillMap, _ := permission["skill"].(map[string]any)
		if skillMap == nil || len(skillMap) != 2 || skillMap["*"] != prior || skillMap[name] != "deny" {
			return nil, configedit.Refuse("inventory-source-changed")
		}
		return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: prior}}, nil
	}
	skillMap, _ := permission["skill"].(map[string]any)
	if skillMap == nil || skillMap[name] != "deny" {
		return nil, configedit.Refuse("inventory-source-changed")
	}
	ordered := configedit.Object{}
	inserted := false
	priorPresent, _ := prov["priorPresent"].(bool)
	position, hasPosition := prov["position"].(float64)
	for index, key := range orderedPermissionMap(skillMap) {
		if key == name {
			continue
		}
		if !inserted && priorPresent && (hasPosition && int(position) == index || !hasPosition && index == 0) {
			ordered = append(ordered, configedit.ObjectEntry{Key: name, Value: prior})
			inserted = true
		}
		ordered = append(ordered, configedit.ObjectEntry{Key: key, Value: skillMap[key]})
	}
	if !inserted && priorPresent && prior != nil {
		if hasPosition && int(position) >= len(ordered) {
			ordered = append(ordered, configedit.ObjectEntry{Key: name, Value: prior})
		} else if !hasPosition {
			ordered = append(configedit.Object{{Key: name, Value: prior}}, ordered...)
		} else {
			ordered = append(ordered, configedit.ObjectEntry{Key: name, Value: prior})
		}
	}
	return []configedit.JSONEdit{{Path: []string{"permission", "skill"}, Value: ordered}}, nil
}

func opencodeSkillEditText(sourceText string, value map[string]any, item Item, change Change, provenance any) (*string, any, error) {
	name := item.Name
	if change == ChangeDisable {
		edits, err := opencodeDenyEdits(value, name)
		if err != nil {
			return nil, nil, err
		}
		edited, _, err := configedit.ApplyJSONEdits(sourceText, edits, true)
		if err != nil {
			return nil, nil, err
		}
		return &edited, disableRestorationFrom(value, name), nil
	}
	prov := asMap(provenance)
	selector, _ := prov["selector"].(string)
	_, hasContainer := prov["container"]
	if selector != name && !hasContainer {
		return nil, nil, configedit.Refuse("inventory-no-managed-state")
	}
	edits, err := opencodeRestoreEdits(value, name, prov)
	if err != nil {
		return nil, nil, err
	}
	edited, _, err := configedit.ApplyJSONEdits(sourceText, edits, true)
	if err != nil {
		return nil, nil, err
	}
	return &edited, map[string]any{"prior": prov["prior"]}, nil
}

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

func opencodeRemovePlugin(roots Roots, item Item, operationID, expectedRevision string) (map[string]any, error) {
	paths := pathsFor(roots)
	text, _, err := candidateEdit(roots, item, ChangeRemoveRegistration, nil)
	if err != nil {
		return nil, err
	}
	pair, err := agentsettings.CurrentRevisionPair(paths)
	if err != nil {
		return nil, err
	}
	result, err := agentsettings.PublishOpenCodeCandidate(paths, filepath.Base(item.Path), *text, operationID, pair.Sources, pair.Settings)
	if err != nil {
		return nil, err
	}
	return applyResultMap(result), nil
}

func opencodeSkillChange(roots Roots, item Item, change Change, operationID string, provenance any, expectedRevision string) (map[string]any, error) {
	paths := pathsFor(roots)
	text, prov, err := candidateEdit(roots, item, change, provenance)
	if err != nil {
		return nil, err
	}
	pair, err := agentsettings.CurrentRevisionPair(paths)
	if err != nil {
		return nil, err
	}
	result, err := agentsettings.PublishOpenCodeCandidate(paths, opencodeSourceName(roots, item), *text, operationID, pair.Sources, pair.Settings)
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

func isHex(value string) bool {
	decoded, err := hex.DecodeString(value)
	return err == nil && len(decoded) == 32
}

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
	artifactID := newUUID()
	result, err := agentsettings.RepublishSettings(paths, editorExpected, artifactID)
	if err != nil {
		return nil, err
	}
	return applyResultMap(result), nil
}

func newUUID() string {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err != nil {
		return ""
	}
	buf[6] = (buf[6] & 0x0f) | 0x40
	buf[8] = (buf[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", buf[0:4], buf[4:6], buf[6:8], buf[8:10], buf[10:16])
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
