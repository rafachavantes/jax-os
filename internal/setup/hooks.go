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
	existingRaw, readErr := readNoSymlink(target.path)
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
	kind := "update"
	if !existed {
		kind = "create"
	}
	plan.Add("hooks", target.path, target.harness+" "+kind)
	return nil
}

func readNoSymlink(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, os.ErrNotExist
	}
	if err != nil {
		return nil, err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%w: symlinked hook file %s", ErrUnsafePath, path)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: not a regular hook file %s", ErrUnsafePath, path)
	}
	return os.ReadFile(path)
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
			for _, mode := range groupModes(group) {
				present[mode] = true
			}
		}
		for _, group := range groups {
			modes := groupModes(group)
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

func mergeAgy(example, original map[string]any, prefix string) error {
	exampleGroup, ok := example["jaxflow"].(map[string]any)
	if !ok {
		return errors.New("setup: embedded agy hook template is malformed")
	}
	group, err := objectField(original, "jaxflow")
	if err != nil {
		return err
	}
	for event, rawEntries := range exampleGroup {
		entries, _ := rawEntries.([]any)
		current, _ := group[event].([]any)
		migrateEntries(current, prefix)
		present := map[string]bool{}
		for _, entry := range current {
			for _, mode := range entryModes(entry) {
				present[mode] = true
			}
		}
		for _, entry := range entries {
			missing := false
			for _, mode := range entryModes(entry) {
				if !present[mode] {
					missing = true
				}
			}
			if missing {
				current = append(current, rewriteEntry(entry, prefix))
				for _, mode := range entryModes(entry) {
					present[mode] = true
				}
			}
		}
		group[event] = current
	}
	original["jaxflow"] = group
	return nil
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
		if command, ok := object["command"].(string); ok && strings.Contains(command, "scripts/jaxflow_hook.py") {
			if mode := lastField(command); mode != "" {
				object["command"] = prefix + " " + mode
			}
		}
		if inner, ok := object["hooks"].([]any); ok {
			migrateEntries(inner, prefix)
		}
	}
}

func groupModes(group any) []string {
	object, ok := group.(map[string]any)
	if !ok {
		return nil
	}
	inner, _ := object["hooks"].([]any)
	return entryModes(inner...)
}

func entryModes(entries ...any) []string {
	modes := []string{}
	for _, entry := range entries {
		object, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		if command, ok := object["command"].(string); ok && strings.Contains(command, "jaxflow") {
			if mode := lastField(command); mode != "" {
				modes = append(modes, mode)
			}
		}
		if inner, ok := object["hooks"].([]any); ok {
			modes = append(modes, entryModes(inner...)...)
		}
	}
	return modes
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
