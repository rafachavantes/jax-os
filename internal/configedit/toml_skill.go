package configedit

import "strings"

type skillBlockRef struct {
	block    tomlBlock
	pathLine *tomlLine
	canon    string
}

func skillBlocks(source string) []skillBlockRef {
	out := []skillBlockRef{}
	scan := scanTOML(source)
	for _, block := range tomlBlocks(source) {
		if !block.array || !equalSegments(block.segments, []string{"skills", "config"}) {
			continue
		}
		ref := skillBlockRef{block: block}
		for index, line := range scan.lines {
			if scan.inString[index] {
				continue
			}
			if line.start < block.header.end || line.end > block.end || line.start <= block.header.start {
				continue
			}
			key, valueStart, valueEnd, ok := assignment(source, line)
			if !ok || key != "path" {
				continue
			}
			if value, ok := parseTOMLString(source[valueStart:valueEnd]); ok {
				l := line
				ref.pathLine = &l
				ref.canon = value
			}
			break
		}
		out = append(out, ref)
	}
	return out
}

func hasTable(source string, segments ...string) bool {
	for _, block := range tomlBlocks(source) {
		if !block.array && equalSegments(block.segments, segments) {
			return true
		}
	}
	return false
}

func insertEnabledLine(source string, ref skillBlockRef, enabled bool) string {
	insertAt := ref.pathLine.end
	eol := detectEOL(source)
	text := eol + "enabled = " + boolText(enabled)
	return source[:insertAt] + text + source[insertAt:]
}

func appendSkillBlock(source, canonical string) string {
	eol := detectEOL(source)
	prefix := ""
	if len(source) > 0 {
		prefix = eol
	}
	return source + prefix + "[[skills.config]]" + eol + "path = " + tomlQuote(canonical) + eol + "enabled = false" + eol
}

func removeSkillBlock(source string, ref skillBlockRef) string {
	return source[:ref.block.header.start] + source[ref.block.end:]
}

func removeEnabledLine(source string, line tomlLine) string {
	start := line.start
	end := line.end
	if end < len(source) && source[end] == '\r' {
		end++
	}
	if end < len(source) && source[end] == '\n' {
		end++
	}
	return source[:start] + source[end:]
}

// EditCodexSkillEnabled applies a managed [[skills.config]] disable/enable.
// The returned map is the restoration provenance the caller persists.
func EditCodexSkillEnabled(source, canonical string, enabled bool, provenance map[string]any) (string, map[string]any, error) {
	beforeDoc, err := ParseCodexTOML(source)
	if err != nil {
		return "", nil, err
	}
	refs := skillBlocks(source)
	var target *skillBlockRef
	for i := range refs {
		if refs[i].canon == canonical {
			if target != nil {
				return "", nil, Refuse("inventory-format-unsupported")
			}
			target = &refs[i]
		}
	}
	verifySame := func(text string, normalize func(map[string]any)) error {
		afterDoc, err := ParseCodexTOML(text)
		if err != nil {
			return refuseFormat()
		}
		return verifySkillSameEntries(beforeDoc, afterDoc, canonical, normalize)
	}
	if !enabled {
		if target != nil {
			line := findEnabledLineInBlock(source, target)
			if line != nil {
				_, valueStart, valueEnd, _ := assignment(source, *line)
				prior, ok := parseBoolToken(source[valueStart:valueEnd])
				if !ok {
					return "", nil, Refuse("inventory-format-unsupported")
				}
				text, _ := replaceEnabledValue(source, *line, false)
				if err := verifySame(text, func(entry map[string]any) { entry["enabled"] = prior }); err != nil {
					return "", nil, err
				}
				return text, map[string]any{
					"selector": canonical, "prior": prior, "priorPresent": true, "createdEntry": false,
				}, nil
			}
			text := insertEnabledLine(source, *target, false)
			if err := verifySame(text, func(entry map[string]any) { delete(entry, "enabled") }); err != nil {
				return "", nil, err
			}
			return text, map[string]any{
				"selector": canonical, "prior": nil, "priorPresent": false, "createdEntry": false,
			}, nil
		}
		// Initial disable of an independent skill: derive the canonical
		// selector server-side and create the managed entry.
		createdRoot := !hasTable(source, "skills")
		createdContainer := len(refs) == 0
		text := appendSkillBlock(source, canonical)
		afterDoc, err := ParseCodexTOML(text)
		if err != nil {
			return "", nil, Refuse("inventory-format-unsupported")
		}
		if err := verifySkillCreated(beforeDoc, afterDoc, canonical); err != nil {
			return "", nil, err
		}
		return text, map[string]any{
			"selector": canonical, "prior": nil, "priorPresent": false,
			"createdEntry": true, "createdContainer": createdContainer, "createdRoot": createdRoot,
		}, nil
	}
	// enable
	selector, _ := provenance["selector"].(string)
	if selector != canonical {
		return "", nil, Refuse("inventory-no-managed-state")
	}
	if _, hasPrior := provenance["prior"]; !hasPrior {
		return "", nil, Refuse("inventory-no-managed-state")
	}
	if target == nil {
		return "", nil, Refuse("inventory-item-unknown")
	}
	line := findEnabledLineInBlock(source, target)
	if line == nil {
		return "", nil, Refuse("inventory-source-changed")
	}
	_, valueStart, valueEnd, _ := assignment(source, *line)
	current, ok := parseBoolToken(source[valueStart:valueEnd])
	if !ok || current {
		return "", nil, Refuse("inventory-source-changed")
	}
	priorPresent, _ := provenance["priorPresent"].(bool)
	prior := provenance["prior"]
	if !priorPresent || prior == nil {
		createdEntry, _ := provenance["createdEntry"].(bool)
		var text string
		if createdEntry {
			text = removeSkillBlock(source, *target)
			createdContainer, _ := provenance["createdContainer"].(bool)
			createdRoot, _ := provenance["createdRoot"].(bool)
			if createdRoot || (createdContainer && len(skillBlocks(text)) == 0) {
				text = removeEmptySkillsTable(text)
			}
			afterDoc, err := ParseCodexTOML(text)
			if err != nil {
				return "", nil, Refuse("inventory-format-unsupported")
			}
			if err := verifySkillRemoved(beforeDoc, afterDoc, canonical, createdRoot, createdContainer); err != nil {
				return "", nil, err
			}
		} else {
			text = removeEnabledLine(source, *line)
			if err := verifySame(text, func(entry map[string]any) { entry["enabled"] = false }); err != nil {
				return "", nil, err
			}
		}
		return text, map[string]any{"prior": nil, "priorPresent": false}, nil
	}
	priorBool, ok := prior.(bool)
	if !ok {
		return "", nil, Refuse("inventory-no-managed-state")
	}
	text, _ := replaceEnabledValue(source, *line, priorBool)
	if err := verifySame(text, func(entry map[string]any) { entry["enabled"] = false }); err != nil {
		return "", nil, err
	}
	return text, map[string]any{"prior": priorBool, "priorPresent": true}, nil
}

func findEnabledLineInBlock(source string, ref *skillBlockRef) *tomlLine {
	scan := scanTOML(source)
	for index, line := range scan.lines {
		if scan.inString[index] {
			continue
		}
		if line.start < ref.block.header.end || line.end > ref.block.end || line.start <= ref.block.header.start {
			continue
		}
		key, _, _, ok := assignment(source, line)
		if ok && key == "enabled" {
			l := line
			return &l
		}
	}
	return nil
}

func removeEmptySkillsTable(source string) string {
	scan := scanTOML(source)
	for _, block := range tomlBlocks(source) {
		if block.array || !equalSegments(block.segments, []string{"skills"}) {
			continue
		}
		empty := true
		for index, line := range scan.lines {
			if scan.inString[index] {
				continue
			}
			if line.start < block.header.end || line.end > block.end || line.start <= block.header.start {
				continue
			}
			trimmed := strings.TrimSpace(lineText(source, line))
			if trimmed != "" && !strings.HasPrefix(trimmed, "#") {
				empty = false
				break
			}
		}
		if empty {
			return source[:block.header.start] + source[block.end:]
		}
	}
	return source
}
