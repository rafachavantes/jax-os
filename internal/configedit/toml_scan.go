package configedit

import "strings"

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
