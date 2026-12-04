package setup

import "errors"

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
