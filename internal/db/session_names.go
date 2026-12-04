package db

import (
	"database/sql"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

const sessionNameMax = 80

var sessionControlChars = []string{"\x00", "\x01", "\x02", "\x03", "\x04", "\x05", "\x06", "\x07",
	"\x08", "\x09", "\x0b", "\x0c", "\x0e", "\x0f", "\x10", "\x11", "\x12", "\x13", "\x14",
	"\x15", "\x16", "\x17", "\x18", "\x19", "\x1a", "\x1b", "\x1c", "\x1d", "\x1e", "\x1f", "\x7f"}

// SanitizeSessionName strips control characters, trims, and caps at 80 code points.
func SanitizeSessionName(raw string) (string, bool) {
	clean := raw
	for _, ch := range sessionControlChars {
		clean = strings.ReplaceAll(clean, ch, "")
	}
	clean = strings.TrimSpace(clean)
	if clean == "" {
		return "", false
	}
	runes := []rune(clean)
	if len(runes) > sessionNameMax {
		runes = runes[:sessionNameMax]
	}
	return string(runes), true
}

// ParseClaudeSessionRecord parses one ~/.claude/sessions/<pid>.json file.
func ParseClaudeSessionRecord(text string) (sessionID, name string, ok bool) {
	var value any
	if err := json.Unmarshal([]byte(text), &value); err != nil {
		return "", "", false
	}
	obj, isObject := value.(map[string]any)
	if !isObject {
		return "", "", false
	}
	id, _ := obj["sessionId"].(string)
	if id == "" {
		return "", "", false
	}
	rawName, _ := obj["name"].(string)
	clean, ok := SanitizeSessionName(rawName)
	if !ok {
		return "", "", false
	}
	return id, clean, true
}

// ParseCodexSessionIndex reads ~/.codex/session_index.jsonl; the last line per
// id wins and a line with an unusable name removes the id.
func ParseCodexSessionIndex(text string) map[string]string {
	names := make(map[string]string)
	for _, line := range strings.Split(text, "\n") {
		var value any
		if err := json.Unmarshal([]byte(line), &value); err != nil {
			continue
		}
		obj, isObject := value.(map[string]any)
		if !isObject {
			continue
		}
		id, _ := obj["id"].(string)
		if id == "" {
			continue
		}
		rawName, _ := obj["thread_name"].(string)
		if clean, ok := SanitizeSessionName(rawName); ok {
			names[id] = clean
		} else {
			delete(names, id)
		}
	}
	return names
}

// ReadSessionNames reads the three local agent registries. Every read is
// best-effort and silent: a missing or unreadable source yields no names.
func ReadSessionNames(userHome string) map[string]string {
	names := make(map[string]string)
	claudeDirs := []string{filepath.Join(userHome, ".claude", "sessions")}
	if accounts, err := os.ReadDir(filepath.Join(userHome, ".claude-switch", "accounts")); err == nil {
		for _, account := range accounts {
			if account.IsDir() {
				claudeDirs = append(claudeDirs, filepath.Join(userHome, ".claude-switch", "accounts", account.Name(), "sessions"))
			}
		}
	}
	for _, dir := range claudeDirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
				continue
			}
			raw, err := os.ReadFile(filepath.Join(dir, entry.Name()))
			if err != nil {
				continue
			}
			if id, name, ok := ParseClaudeSessionRecord(string(raw)); ok {
				names[id] = name
			}
		}
	}
	if raw, err := os.ReadFile(filepath.Join(userHome, ".codex", "session_index.jsonl")); err == nil {
		for id, name := range ParseCodexSessionIndex(string(raw)) {
			names[id] = name
		}
	}
	readAgySessionNames(userHome, names)
	return names
}

func readAgySessionNames(userHome string, names map[string]string) {
	path := filepath.Join(userHome, ".gemini", "antigravity-cli", "conversation_summaries.db")
	if _, err := os.Stat(path); err != nil {
		return
	}
	handle, err := sql.Open("sqlite", "file:"+path+"?mode=ro&_pragma=busy_timeout(200)")
	if err != nil {
		return
	}
	defer func() { _ = handle.Close() }()
	rows, err := handle.Query("SELECT conversation_id, title FROM conversation_summaries WHERE title != ''")
	if err != nil {
		return
	}
	defer func() { _ = rows.Close() }()
	for rows.Next() {
		var conversationID, title any
		if err := rows.Scan(&conversationID, &title); err != nil {
			continue
		}
		id, ok := conversationID.(string)
		if !ok || id == "" {
			continue
		}
		titleString, ok := title.(string)
		if !ok {
			continue
		}
		if clean, ok := SanitizeSessionName(titleString); ok {
			names[id] = clean
		}
	}
}
