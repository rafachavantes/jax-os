package executions

import (
	"bytes"
	"strings"
)

func skipGitLineContinuation(raw []byte, i int) (int, bool) {
	if i+1 < len(raw) && raw[i] == '\\' {
		if raw[i+1] == '\n' {
			return i + 2, true
		}
		if raw[i+1] == '\r' && i+2 < len(raw) && raw[i+2] == '\n' {
			return i + 3, true
		}
	}
	return i, false
}

func isGitSectionNameByte(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.'
}

func isGitKeyStartByte(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isGitKeyByte(c byte) bool {
	return isGitKeyStartByte(c) || (c >= '0' && c <= '9') || c == '-'
}

func parseGitConfigSectionHeader(raw []byte, i int) (string, int, error) {
	n := len(raw)
	i++ // skip '['
	var secBuf []byte
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		if isGitSectionNameByte(raw[i]) {
			secBuf = append(secBuf, raw[i])
			i++
			continue
		}
		break
	}
	baseSec, _, _ := strings.Cut(strings.ToLower(string(secBuf)), ".")
	if len(secBuf) == 0 || baseSec == "" {
		return "", 0, errGitStorageOutside
	}
	hasSpace := false
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		if raw[i] == ' ' || raw[i] == '\t' {
			hasSpace = true
			i++
			continue
		}
		break
	}
	if i >= n {
		return "", 0, errGitStorageOutside
	}
	switch {
	case !hasSpace && raw[i] == ']':
		return baseSec, i + 1, nil
	case hasSpace && raw[i] == '"':
		i++ // skip opening '"'
		closedQuote := false
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			if raw[i] == '\\' {
				if i+1 >= n || raw[i+1] == '\n' || raw[i+1] == '\r' {
					return "", 0, errGitStorageOutside
				}
				i += 2
				continue
			}
			if raw[i] == '\n' || raw[i] == '\r' {
				return "", 0, errGitStorageOutside
			}
			if raw[i] == '"' {
				i++
				closedQuote = true
				break
			}
			i++
		}
		if !closedQuote {
			return "", 0, errGitStorageOutside
		}
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			break
		}
		if i >= n || raw[i] != ']' {
			return "", 0, errGitStorageOutside
		}
		return baseSec, i + 1, nil
	default:
		return "", 0, errGitStorageOutside
	}
}

func isGitConfigValueEscape(c byte) bool {
	switch c {
	case '\\', '"', 'n', 't', 'b':
		return true
	default:
		return false
	}
}

func scanGitConfigValue(raw []byte, i int) (int, error) {
	n := len(raw)
	inQuotes := false
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		ch := raw[i]
		if inQuotes {
			if ch == '\\' {
				if i+1 >= n || !isGitConfigValueEscape(raw[i+1]) {
					return 0, errGitStorageOutside
				}
				i += 2
				continue
			}
			if ch == '\n' || ch == '\r' {
				return 0, errGitStorageOutside
			}
			if ch == '"' {
				inQuotes = false
			}
			i++
			continue
		}
		switch ch {
		case '"':
			inQuotes = true
			i++
		case '\\':
			if i+1 >= n || !isGitConfigValueEscape(raw[i+1]) {
				return 0, errGitStorageOutside
			}
			i += 2
		case '#', ';':
			for i < n && raw[i] != '\n' {
				i++
			}
			return i, nil
		case '\n':
			return i + 1, nil
		default:
			i++
		}
	}
	if inQuotes {
		return 0, errGitStorageOutside
	}
	return i, nil
}

// validateGitConfigFile scans raw Git config bytes fail-closed: rejects NUL
// bytes, malformed syntax, [include]/[includeIf] sections, and core.worktree
// entries after handling optional UTF-8 BOM, line continuations, and comments.
func validateGitConfigFile(raw []byte) error {
	if bytes.IndexByte(raw, 0) >= 0 {
		return errGitStorageOutside
	}
	raw = bytes.TrimPrefix(raw, []byte{0xef, 0xbb, 0xbf})

	currentSection := ""
	i := 0
	n := len(raw)
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		c := raw[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '#' || c == ';' {
			for i < n && raw[i] != '\n' {
				i++
			}
			continue
		}
		if c == '[' {
			sec, next, err := parseGitConfigSectionHeader(raw, i)
			if err != nil {
				return err
			}
			if sec == "include" || sec == "includeif" {
				return errGitStorageOutside
			}
			currentSection = sec
			i = next
			continue
		}
		if currentSection == "" || !isGitKeyStartByte(c) {
			return errGitStorageOutside
		}
		var keyBuf []byte
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			if isGitKeyByte(raw[i]) {
				keyBuf = append(keyBuf, raw[i])
				i++
				continue
			}
			break
		}
		if currentSection == "core" && strings.ToLower(string(keyBuf)) == "worktree" {
			return errGitStorageOutside
		}
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			if raw[i] == ' ' || raw[i] == '\t' {
				i++
				continue
			}
			break
		}
		if i >= n || raw[i] == '\n' || raw[i] == '\r' {
			continue
		}
		if raw[i] == '#' || raw[i] == ';' {
			for i < n && raw[i] != '\n' {
				i++
			}
			continue
		}
		if raw[i] != '=' {
			return errGitStorageOutside
		}
		next, err := scanGitConfigValue(raw, i+1)
		if err != nil {
			return err
		}
		i = next
	}
	return nil
}
