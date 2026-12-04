package configedit

import (
	"strings"
	"unicode/utf8"

	"github.com/BurntSushi/toml"
)

// ParseCodexTOML validates a Codex config.toml with the full TOML v1.0 parser.
func ParseCodexTOML(source string) (map[string]any, error) {
	if len(source) > SourceCap {
		return nil, Refuse("inventory-too-large")
	}
	if !utf8.ValidString(source) {
		return nil, Refuse("inventory-format-unsupported")
	}
	var doc map[string]any
	if err := toml.Unmarshal([]byte(source), &doc); err != nil {
		return nil, Refuse("inventory-format-unsupported")
	}
	return doc, nil
}

type tomlLine struct {
	start int
	end   int // exclusive of EOL
}

func tomlLines(source string) []tomlLine {
	lines := make([]tomlLine, 0, strings.Count(source, "\n")+1)
	start := 0
	for i := 0; i < len(source); i++ {
		if source[i] == '\n' {
			end := i
			if end > start && source[end-1] == '\r' {
				end--
			}
			lines = append(lines, tomlLine{start: start, end: end})
			start = i + 1
		}
	}
	if start <= len(source) {
		lines = append(lines, tomlLine{start: start, end: len(source)})
	}
	return lines
}

type tomlScan struct {
	lines    []tomlLine
	inString []bool
}

// scanTOML splits the source into lines and marks every line that begins
// inside a TOML multiline string, so header-like text inside strings is never
// mistaken for real table headers or key assignments.
func scanTOML(source string) tomlScan {
	const (
		stateNormal = iota
		stateBasic
		stateLiteral
		stateMultilineBasic
		stateMultilineLiteral
		stateComment
	)
	inside := make([]bool, len(source))
	state := stateNormal
	for i := 0; i < len(source); i++ {
		inside[i] = state == stateMultilineBasic || state == stateMultilineLiteral
		c := source[i]
		switch state {
		case stateNormal:
			switch c {
			case '#':
				state = stateComment
			case '"':
				if i+2 < len(source) && source[i+1] == '"' && source[i+2] == '"' {
					state = stateMultilineBasic
					i += 2
				} else {
					state = stateBasic
				}
			case '\'':
				if i+2 < len(source) && source[i+1] == '\'' && source[i+2] == '\'' {
					state = stateMultilineLiteral
					i += 2
				} else {
					state = stateLiteral
				}
			}
		case stateBasic:
			if c == '\\' && i+1 < len(source) {
				i++
			} else if c == '"' {
				state = stateNormal
			}
		case stateLiteral:
			if c == '\'' {
				state = stateNormal
			}
		case stateMultilineBasic:
			if c == '\\' && i+1 < len(source) {
				i++
				inside[i] = true
			} else if c == '"' && i+2 < len(source) && source[i+1] == '"' && source[i+2] == '"' {
				inside[i+1] = true
				inside[i+2] = true
				state = stateNormal
				i += 2
			}
		case stateMultilineLiteral:
			if c == '\'' && i+2 < len(source) && source[i+1] == '\'' && source[i+2] == '\'' {
				inside[i+1] = true
				inside[i+2] = true
				state = stateNormal
				i += 2
			}
		case stateComment:
			if c == '\n' {
				state = stateNormal
			}
		}
		if c == '\n' && (state == stateBasic || state == stateLiteral) {
			state = stateNormal
		}
	}
	lines := tomlLines(source)
	inString := make([]bool, len(lines))
	for i, line := range lines {
		if line.start < len(inside) {
			inString[i] = inside[line.start]
		}
	}
	return tomlScan{lines: lines, inString: inString}
}

func lineText(source string, line tomlLine) string { return source[line.start:line.end] }

func isTableHeader(source string, line tomlLine) (segments []string, array bool, ok bool) {
	text := strings.TrimSpace(lineText(source, line))
	if !strings.HasPrefix(text, "[") {
		return nil, false, false
	}
	array = strings.HasPrefix(text, "[[")
	if array {
		if !strings.HasSuffix(text, "]]") {
			return nil, false, false
		}
		inner := text[2 : len(text)-2]
		parsed, err := parseDottedKeys(inner)
		return parsed, true, err == nil
	}
	if !strings.HasSuffix(text, "]") {
		return nil, false, false
	}
	inner := text[1 : len(text)-1]
	parsed, err := parseDottedKeys(inner)
	return parsed, false, err == nil
}

func parseDottedKeys(raw string) ([]string, error) {
	parts := []string{}
	i := 0
	for i < len(raw) {
		for i < len(raw) && (raw[i] == ' ' || raw[i] == '\t') {
			i++
		}
		if i >= len(raw) {
			return nil, Refuse("inventory-format-unsupported")
		}
		switch raw[i] {
		case '"', '\'':
			quote := raw[i]
			start := i + 1
			i++
			for i < len(raw) && raw[i] != quote {
				if quote == '"' && raw[i] == '\\' {
					i++
				}
				i++
			}
			if i >= len(raw) {
				return nil, Refuse("inventory-format-unsupported")
			}
			parts = append(parts, raw[start:i])
			i++
		default:
			start := i
			for i < len(raw) && raw[i] != '.' && raw[i] != ' ' && raw[i] != '\t' {
				i++
			}
			parts = append(parts, raw[start:i])
		}
		for i < len(raw) && (raw[i] == ' ' || raw[i] == '\t') {
			i++
		}
		if i >= len(raw) {
			break
		}
		if raw[i] != '.' {
			return nil, Refuse("inventory-format-unsupported")
		}
		i++
	}
	return parts, nil
}

func equalSegments(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

type tomlBlock struct {
	header   tomlLine
	end      int // exclusive offset of the block body
	segments []string
	array    bool
}

func tomlBlocks(source string) []tomlBlock {
	scan := scanTOML(source)
	blocks := []tomlBlock{}
	for index, line := range scan.lines {
		if scan.inString[index] {
			continue
		}
		segments, array, ok := isTableHeader(source, line)
		if !ok {
			continue
		}
		blocks = append(blocks, tomlBlock{header: line, end: len(source), segments: segments, array: array})
		if n := len(blocks); n > 1 {
			blocks[n-2].end = line.start
		}
	}
	return blocks
}

func assignment(source string, line tomlLine) (key string, valueStart, valueEnd int, ok bool) {
	text := source[line.start:line.end]
	eq := strings.IndexByte(text, '=')
	if eq < 0 {
		return "", 0, 0, false
	}
	key = strings.TrimSpace(text[:eq])
	if key == "" || strings.ContainsAny(key, " \t\"'[]") {
		return "", 0, 0, false
	}
	valueStart = line.start + eq + 1
	for valueStart < line.end && (source[valueStart] == ' ' || source[valueStart] == '\t') {
		valueStart++
	}
	valueEnd = valueEndOfValue(source, valueStart, line.end)
	return key, valueStart, valueEnd, true
}

func valueEndOfValue(source string, start, lineEnd int) int {
	i := start
	if i < lineEnd && (source[i] == '"' || source[i] == '\'') {
		quote := source[i]
		i++
		for i < lineEnd {
			if quote == '"' && source[i] == '\\' {
				i += 2
				continue
			}
			if source[i] == quote {
				return i + 1
			}
			i++
		}
		return lineEnd
	}
	for i < lineEnd {
		if source[i] == ' ' || source[i] == '\t' || source[i] == '#' {
			break
		}
		i++
	}
	return i
}

func parseBoolToken(raw string) (bool, bool) {
	switch strings.TrimSpace(raw) {
	case "true":
		return true, true
	case "false":
		return false, true
	}
	return false, false
}

func parseTOMLString(raw string) (string, bool) {
	raw = strings.TrimSpace(raw)
	if len(raw) < 2 {
		return "", false
	}
	if raw[0] == '\'' {
		if !strings.HasSuffix(raw, "'") {
			return "", false
		}
		return raw[1 : len(raw)-1], true
	}
	if raw[0] != '"' || !strings.HasSuffix(raw, `"`) {
		return "", false
	}
	inner := raw[1 : len(raw)-1]
	var out strings.Builder
	for i := 0; i < len(inner); i++ {
		if inner[i] != '\\' {
			out.WriteByte(inner[i])
			continue
		}
		i++
		if i >= len(inner) {
			return "", false
		}
		switch inner[i] {
		case 'n':
			out.WriteByte('\n')
		case 'r':
			out.WriteByte('\r')
		case 't':
			out.WriteByte('\t')
		case '"':
			out.WriteByte('"')
		case '\\':
			out.WriteByte('\\')
		case 'b':
			out.WriteByte('\b')
		case 'f':
			out.WriteByte('\f')
		default:
			out.WriteByte(inner[i])
		}
	}
	return out.String(), true
}

func tomlQuote(value string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range value {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}

func detectEOL(source string) string {
	if strings.Contains(source, "\r\n") {
		return "\r\n"
	}
	return "\n"
}

func replaceSpan(source string, start, end int, replacement string) string {
	return source[:start] + replacement + source[end:]
}

func replaceEnabledValue(source string, line tomlLine, enabled bool) (string, bool) {
	_, valueStart, valueEnd, ok := assignment(source, line)
	if !ok {
		return source, false
	}
	if _, ok := parseBoolToken(source[valueStart:valueEnd]); !ok {
		return source, false
	}
	return replaceSpan(source, valueStart, valueEnd, boolText(enabled)), true
}

func boolText(v bool) string {
	if v {
		return "true"
	}
	return "false"
}

func findPluginBlock(source string, pluginID string) *tomlBlock {
	for _, block := range tomlBlocks(source) {
		if !block.array && len(block.segments) == 2 && block.segments[0] == "plugins" && block.segments[1] == pluginID {
			b := block
			return &b
		}
	}
	return nil
}

func findEnabledLine(source string, block *tomlBlock) *tomlLine {
	scan := scanTOML(source)
	for index, line := range scan.lines {
		if scan.inString[index] {
			continue
		}
		if line.start < block.header.end || line.end > block.end || line.start <= block.header.start {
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

// EditCodexPluginEnabled toggles `enabled` inside [plugins.<id>] while
// preserving every unrelated byte.
func EditCodexPluginEnabled(source, pluginID string, enabled bool) (string, bool, error) {
	beforeDoc, err := ParseCodexTOML(source)
	if err != nil {
		return "", false, err
	}
	block := findPluginBlock(source, pluginID)
	if block == nil {
		return "", false, Refuse("inventory-item-unknown")
	}
	line := findEnabledLine(source, block)
	if line == nil {
		return "", false, Refuse("inventory-item-unknown")
	}
	_, valueStart, valueEnd, _ := assignment(source, *line)
	prior, ok := parseBoolToken(source[valueStart:valueEnd])
	if !ok {
		return "", false, Refuse("inventory-item-unknown")
	}
	text, _ := replaceEnabledValue(source, *line, enabled)
	afterDoc, err := ParseCodexTOML(text)
	if err != nil {
		return "", false, Refuse("inventory-format-unsupported")
	}
	if err := verifyPluginEdit(beforeDoc, afterDoc, pluginID, enabled); err != nil {
		return "", false, err
	}
	return text, prior, nil
}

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

// CodexPluginIDs returns plugin ids in source table order.
func CodexPluginIDs(source string) []string {
	ids := []string{}
	for _, block := range tomlBlocks(source) {
		if !block.array && len(block.segments) == 2 && block.segments[0] == "plugins" {
			ids = append(ids, block.segments[1])
		}
	}
	return ids
}
