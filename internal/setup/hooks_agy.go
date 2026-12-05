package setup

import (
	"encoding/json"
	"errors"
	"fmt"
)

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
			for _, mode := range entryModes(prefix, entry) {
				present[mode] = true
			}
		}
		for _, entry := range entries {
			missing := false
			for _, mode := range entryModes(prefix, entry) {
				if !present[mode] {
					missing = true
				}
			}
			if missing {
				current = append(current, rewriteEntry(entry, prefix))
				for _, mode := range entryModes(prefix, entry) {
					present[mode] = true
				}
			}
		}
		group[event] = current
	}
	original["jaxflow"] = group
	return nil
}

// removeAgyHooks strips Jax OS hook entries from an Antigravity hooks.json
// payload while preserving unrelated top-level keys and non-Jax hooks.
func removeAgyHooks(raw []byte) ([]byte, bool, error) {
	return removeAgyHooksWithPrefix(raw, "")
}

func removeAgyHooksWithPrefix(raw []byte, prefix string) ([]byte, bool, error) {
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, false, fmt.Errorf("setup-refused: agy hooks file is not a JSON object: %w", err)
	}
	if root == nil {
		return nil, false, errors.New("setup-refused: agy hooks file is not a JSON object")
	}
	rawGroup, exists := root["jaxflow"]
	if !exists || rawGroup == nil {
		return raw, false, nil
	}
	group, ok := rawGroup.(map[string]any)
	if !ok {
		return nil, false, fmt.Errorf("setup-refused: %q is not a JSON object", "jaxflow")
	}
	changed := false
	for event, rawEntries := range group {
		entries, ok := rawEntries.([]any)
		if !ok {
			continue
		}
		kept, eventChanged := filterHookEntries(entries, prefix)
		if !eventChanged {
			continue
		}
		changed = true
		if len(kept) == 0 {
			delete(group, event)
		} else {
			group[event] = kept
		}
	}
	if !changed {
		return raw, false, nil
	}
	if len(group) == 0 {
		delete(root, "jaxflow")
	} else {
		root["jaxflow"] = group
	}
	payload, err := json.MarshalIndent(root, "", "  ")
	if err != nil {
		return nil, false, err
	}
	return append(payload, '\n'), true, nil
}
