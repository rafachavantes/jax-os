package setup

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	workflowhooks "github.com/rafachavantes/jax-os/workflow/hooks"
)

type hookFile struct {
	harness string
	path    string
	example string
}

func hookFiles(opts Options) []hookFile {
	return []hookFile{
		{harness: "claude", path: filepath.Join(opts.UserHome, ".claude", "settings.json"), example: "claude-hooks.example.json"},
		{harness: "codex", path: filepath.Join(opts.UserHome, ".codex", "hooks.json"), example: "codex-hooks.example.json"},
		{harness: "agy", path: filepath.Join(opts.UserHome, ".gemini", "config", "hooks.json"), example: "agy-hooks.example.json"},
	}
}

func pathEnvContains(pathEnv, dir string) bool {
	clean := filepath.Clean(dir)
	for _, candidate := range filepath.SplitList(pathEnv) {
		if candidate != "" && filepath.Clean(candidate) == clean {
			return true
		}
	}
	return false
}

// hookPrefix resolves the command prefix for generated hooks.
func hookPrefix(opts Options, cfg Config, jaxosBin string) (string, error) {
	if ResolveTool("jaxflow-hook", opts.PathEnv, opts.UserHome) != "" {
		return "jaxflow-hook", nil
	}
	shimDir := filepath.Join(opts.UserHome, ".local", "bin")
	if cfg.InstallShims && pathEnvContains(opts.PathEnv, shimDir) {
		return "jaxflow-hook", nil
	}
	if cfg.InstallShims {
		shim := filepath.Join(shimDir, "jaxflow-hook")
		if err := shellSafePath(shim); err != nil {
			return "", err
		}
		return shim, nil
	}
	if err := shellSafePath(jaxosBin); err != nil {
		return "", err
	}
	return jaxosBin + " hook", nil
}

// InstallHooks merges the canonical hook definitions into the harness files,
// backing up and rewriting only when something actually changed.
func InstallHooks(plan *Plan, opts Options, cfg Config) error {
	guard := newGuard(opts)
	jaxosBin, err := guard.jaxosBinary(opts)
	if err != nil {
		return err
	}
	prefix, err := hookPrefix(opts, cfg, jaxosBin)
	if err != nil {
		return err
	}
	for _, target := range hookFiles(opts) {
		if err := installHookFile(guard, plan, target, prefix); err != nil {
			return err
		}
	}
	return nil
}

// UninstallHooks surgically removes Jax OS hook entries from each harness
// config file, preserving all unrelated keys and user hooks. Files are backed
// up and rewritten only when at least one Jax OS hook entry was removed.
func UninstallHooks(plan *Plan, opts Options) error {
	guard := newGuard(opts)
	prefix := ""
	if bin, err := guard.jaxosBinary(opts); err == nil && bin != "" {
		prefix = bin + " hook"
	}
	for _, target := range hookFiles(opts) {
		if err := uninstallHookFile(guard, plan, target, prefix); err != nil {
			return err
		}
	}
	return nil
}

func uninstallHookFile(guard *guard, plan *Plan, target hookFile, prefix string) error {
	existingRaw, readErr := guard.readNoSymlink(target.path)
	if errors.Is(readErr, os.ErrNotExist) {
		return nil
	}
	if readErr != nil {
		return readErr
	}

	var (
		payload []byte
		changed bool
		err     error
	)
	if target.harness == "agy" {
		payload, changed, err = removeAgyHooksWithPrefix(existingRaw, prefix)
	} else {
		payload, changed, err = removeStandardHooks(existingRaw, target.path, prefix)
	}
	if err != nil {
		return err
	}
	if !changed {
		plan.Add("hooks", target.path, target.harness+" keep")
		return nil
	}
	if plan.DryRun {
		plan.Add("hooks", target.path, target.harness+" remove")
		return nil
	}
	if backup, err := guard.backupFile(target.path); err != nil {
		return err
	} else if backup != "" {
		plan.Add("backup", backup, target.harness)
	}
	if err := guard.atomicReplace(target.path, payload, 0o600); err != nil {
		return err
	}
	plan.Add("hooks", target.path, target.harness+" remove")
	return nil
}

func removeStandardHooks(raw []byte, path, prefix string) ([]byte, bool, error) {
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, false, fmt.Errorf("setup-refused: %s is not a JSON object: %w", path, err)
	}
	if root == nil {
		return nil, false, fmt.Errorf("setup-refused: %s is not a JSON object", path)
	}
	rawHooks, exists := root["hooks"]
	if !exists || rawHooks == nil {
		return raw, false, nil
	}
	hooks, ok := rawHooks.(map[string]any)
	if !ok {
		return nil, false, fmt.Errorf("setup-refused: %q is not a JSON object", "hooks")
	}
	changed := false
	for event, rawGroups := range hooks {
		groups, ok := rawGroups.([]any)
		if !ok {
			continue
		}
		kept, eventChanged := filterHookEntries(groups, prefix)
		if !eventChanged {
			continue
		}
		changed = true
		if len(kept) == 0 {
			delete(hooks, event)
		} else {
			hooks[event] = kept
		}
	}
	if !changed {
		return raw, false, nil
	}
	if len(hooks) == 0 {
		delete(root, "hooks")
	} else {
		root["hooks"] = hooks
	}
	payload, err := json.MarshalIndent(root, "", "  ")
	if err != nil {
		return nil, false, err
	}
	return append(payload, '\n'), true, nil
}

func filterHookEntries(entries []any, prefix string) ([]any, bool) {
	kept := make([]any, 0, len(entries))
	changed := false
	for _, entry := range entries {
		object, ok := entry.(map[string]any)
		if !ok {
			kept = append(kept, entry)
			continue
		}
		if isJaxflowHookEntry(object, prefix) {
			changed = true
			continue
		}
		if inner, hasInner := object["hooks"].([]any); hasInner {
			filteredInner, innerChanged := filterHookEntries(inner, prefix)
			if innerChanged {
				changed = true
				if len(filteredInner) == 0 {
					continue
				}
				object["hooks"] = filteredInner
			}
		}
		kept = append(kept, object)
	}
	return kept, changed
}

func isJaxflowHookEntry(object map[string]any, prefix string) bool {
	command, ok := object["command"].(string)
	if !ok {
		return false
	}
	mode, matched := jaxflowHookMode(command, prefix)
	return matched && mode != ""
}

func installHookFile(guard *guard, plan *Plan, target hookFile, prefix string) error {
	exampleRaw, err := workflowhooks.FS.ReadFile(target.example)
	if err != nil {
		return err
	}
	var example map[string]any
	if err := json.Unmarshal(exampleRaw, &example); err != nil {
		return err
	}

	var original map[string]any
	existed := true
	existingRaw, readErr := guard.readNoSymlink(target.path)
	switch {
	case readErr == nil:
		if err := json.Unmarshal(existingRaw, &original); err != nil {
			return fmt.Errorf("setup-refused: %s is not a JSON object: %w", target.path, err)
		}
	case errors.Is(readErr, os.ErrNotExist):
		existed = false
		original = map[string]any{}
	default:
		return readErr
	}

	unchangedRaw, _ := json.Marshal(original)
	merged, err := mergeHookObject(target.harness, example, original, prefix)
	if err != nil {
		return err
	}
	mergedRaw, _ := json.Marshal(merged)
	if bytes.Equal(unchangedRaw, mergedRaw) {
		plan.Add("hooks", target.path, target.harness+" keep")
		return nil
	}

	kind := "update"
	if !existed {
		kind = "create"
	}
	if plan.DryRun {
		plan.Add("hooks", target.path, target.harness+" "+kind)
		return nil
	}
	payload, err := json.MarshalIndent(merged, "", "  ")
	if err != nil {
		return err
	}
	payload = append(payload, '\n')
	if err := guard.ensureDir(filepath.Dir(target.path), 0o755); err != nil {
		return err
	}
	if backup, err := guard.backupFile(target.path); err != nil {
		return err
	} else if backup != "" {
		plan.Add("backup", backup, target.harness)
	}
	if err := guard.atomicReplace(target.path, payload, 0o600); err != nil {
		return err
	}
	plan.Add("hooks", target.path, target.harness+" "+kind)
	return nil
}

func mergeHookObject(harness string, example, original map[string]any, prefix string) (map[string]any, error) {
	if harness == "agy" {
		if err := mergeAgy(example, original, prefix); err != nil {
			return nil, err
		}
		return original, nil
	}
	exampleHooks, ok := example["hooks"].(map[string]any)
	if !ok {
		return nil, errors.New("setup: embedded hook template is malformed")
	}
	hooks, err := objectField(original, "hooks")
	if err != nil {
		return nil, err
	}
	for event, rawGroups := range exampleHooks {
		groups, _ := rawGroups.([]any)
		current, _ := hooks[event].([]any)
		migrateGroups(current, prefix)
		present := map[string]bool{}
		for _, group := range current {
			for _, mode := range groupModes(group, prefix) {
				present[mode] = true
			}
		}
		for _, group := range groups {
			modes := groupModes(group, prefix)
			missing := false
			for _, mode := range modes {
				if !present[mode] {
					missing = true
				}
			}
			if missing {
				current = append(current, rewriteGroup(group, prefix))
				for _, mode := range modes {
					present[mode] = true
				}
			}
		}
		hooks[event] = current
	}
	original["hooks"] = hooks
	return original, nil
}

func objectField(parent map[string]any, key string) (map[string]any, error) {
	value, ok := parent[key]
	if !ok || value == nil {
		object := map[string]any{}
		parent[key] = object
		return object, nil
	}
	object, ok := value.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("setup-refused: %q is not a JSON object", key)
	}
	return object, nil
}

func migrateGroups(groups []any, prefix string) {
	for _, group := range groups {
		object, ok := group.(map[string]any)
		if !ok {
			continue
		}
		if inner, ok := object["hooks"].([]any); ok {
			migrateEntries(inner, prefix)
		}
	}
}

func migrateEntries(entries []any, prefix string) {
	for _, entry := range entries {
		object, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		if command, ok := object["command"].(string); ok {
			if mode, legacy := legacyHookMode(command); legacy {
				object["command"] = prefix + " " + mode
			}
		}
		if inner, ok := object["hooks"].([]any); ok {
			migrateEntries(inner, prefix)
		}
	}
}

func groupModes(group any, prefix string) []string {
	object, ok := group.(map[string]any)
	if !ok {
		return nil
	}
	inner, _ := object["hooks"].([]any)
	return entryModes(prefix, inner...)
}

func entryModes(prefix string, entries ...any) []string {
	modes := []string{}
	for _, entry := range entries {
		object, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		if command, ok := object["command"].(string); ok {
			if mode, matched := jaxflowHookMode(command, prefix); matched {
				modes = append(modes, mode)
			}
		}
		if inner, ok := object["hooks"].([]any); ok {
			modes = append(modes, entryModes(prefix, inner...)...)
		}
	}
	return modes
}

func legacyHookMode(command string) (string, bool) {
	fields := strings.Fields(command)
	if len(fields) < 2 {
		return "", false
	}
	script := filepath.ToSlash(fields[len(fields)-2])
	if script == "scripts/jaxflow_hook.py" || strings.HasSuffix(script, "/scripts/jaxflow_hook.py") {
		return fields[len(fields)-1], true
	}
	return "", false
}

// jaxflowHookMode extracts the hook mode for all supported Jax OS hook
// commands: the active generated prefix (`<prefix> <mode>`), `jaxflow-hook
// <mode>`, `[<path>/]jaxos hook <mode>`, and legacy `scripts/jaxflow_hook.py
// <mode>`.
func jaxflowHookMode(command, prefix string) (string, bool) {
	fields := strings.Fields(command)
	if prefixFields := strings.Fields(prefix); len(prefixFields) > 0 && len(fields) == len(prefixFields)+1 {
		matched := true
		for i, want := range prefixFields {
			if fields[i] != want {
				matched = false
				break
			}
		}
		if matched {
			return fields[len(prefixFields)], true
		}
	}
	if len(fields) == 2 && filepath.Base(fields[0]) == "jaxflow-hook" {
		return fields[1], true
	}
	if len(fields) == 3 && filepath.Base(fields[0]) == "jaxos" && fields[1] == "hook" {
		return fields[2], true
	}
	return legacyHookMode(command)
}

func lastField(command string) string {
	fields := strings.Fields(command)
	if len(fields) == 0 {
		return ""
	}
	return fields[len(fields)-1]
}

func rewriteGroup(group any, prefix string) any {
	copied := deepCopy(group)
	object, _ := copied.(map[string]any)
	if inner, ok := object["hooks"].([]any); ok {
		rewriteEntries(inner, prefix)
	}
	return copied
}

func rewriteEntry(entry any, prefix string) any {
	copied := deepCopy(entry)
	object, _ := copied.(map[string]any)
	if command, ok := object["command"].(string); ok {
		if mode := lastField(command); mode != "" {
			object["command"] = prefix + " " + mode
		}
	}
	if inner, ok := object["hooks"].([]any); ok {
		rewriteEntries(inner, prefix)
	}
	return copied
}

func rewriteEntries(entries []any, prefix string) {
	for index, entry := range entries {
		object, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		if command, ok := object["command"].(string); ok {
			if mode := lastField(command); mode != "" {
				object["command"] = prefix + " " + mode
			}
		}
		entries[index] = object
	}
}

func deepCopy(value any) any {
	raw, err := json.Marshal(value)
	if err != nil {
		return value
	}
	var copied any
	if err := json.Unmarshal(raw, &copied); err != nil {
		return value
	}
	return copied
}
