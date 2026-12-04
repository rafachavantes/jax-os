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
