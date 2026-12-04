package hook

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

const agyTranscriptMaxBytes = 524288

func transcriptTurnText(path string) (string, bool) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", false
	}
	var texts []string
	lines := strings.Split(string(raw), "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	for _, line := range lines {
		line = strings.TrimSuffix(line, "\r")
		entry, ok := decodeObject(line)
		if !ok {
			return "", false
		}
		if isClaudePrompt(entry) {
			texts = nil
			continue
		}
		if stringField(entry, "type") == "assistant" && !truthy(entry["isSidechain"]) {
			content, ok := objectField(entry, "message")["content"].([]any)
			if !ok {
				continue
			}
			for _, block := range content {
				item, ok := block.(map[string]any)
				if !ok || stringField(item, "type") != "text" {
					continue
				}
				if text, ok := item["text"].(string); ok {
					texts = append(texts, text)
				}
			}
		}
	}
	if len(texts) == 0 {
		return "", false
	}
	return strings.Join(texts, "\n"), true
}

func isClaudePrompt(entry map[string]any) bool {
	if stringField(entry, "type") != "user" || truthy(entry["isMeta"]) || truthy(entry["isSidechain"]) {
		return false
	}
	content := objectField(entry, "message")["content"]
	if _, ok := content.(string); ok {
		return true
	}
	list, ok := content.([]any)
	if !ok {
		return false
	}
	for _, block := range list {
		item, ok := block.(map[string]any)
		if ok && stringField(item, "type") != "tool_result" {
			return true
		}
	}
	return false
}

func agyLastAssistantText(transcriptPath, brainRoot string, maxBytes int64) (string, bool) {
	if transcriptPath == "" {
		return "", false
	}
	if brainRoot == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", false
		}
		brainRoot = filepath.Join(home, ".gemini", "antigravity-cli", "brain")
	}
	root, err := filepath.EvalSymlinks(brainRoot)
	if err != nil {
		return "", false
	}
	rawPath := filepath.Clean(transcriptPath)
	if !filepath.IsAbs(rawPath) {
		return "", false
	}
	relative, err := filepath.Rel(root, rawPath)
	if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) || filepath.IsAbs(relative) {
		return "", false
	}
	current := root
	for _, part := range strings.Split(relative, string(filepath.Separator)) {
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return "", false
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return "", false
		}
	}
	if maxBytes <= 0 {
		maxBytes = agyTranscriptMaxBytes
	}
	fd, err := os.OpenFile(rawPath, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return "", false
	}
	defer func() { _ = fd.Close() }()
	info, err := fd.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxBytes {
		return "", false
	}
	raw, err := io.ReadAll(io.LimitReader(fd, maxBytes+1))
	if err != nil || int64(len(raw)) > maxBytes {
		return "", false
	}
	return agyTranscriptText(raw)
}

func agyTranscriptText(raw []byte) (string, bool) {
	var texts []string
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		entry, ok := decodeObject(line)
		if !ok {
			return "", false
		}
		if isAgyPrompt(entry) {
			texts = nil
			continue
		}
		if stringField(entry, "type") == "assistant" || stringField(entry, "role") == "assistant" {
			if block := agyEntryText(entry); block != "" {
				texts = append(texts, block)
			}
		}
	}
	if len(texts) == 0 {
		return "", false
	}
	return strings.Join(texts, "\n"), true
}

func isAgyPrompt(entry map[string]any) bool {
	return stringField(entry, "type") == "user" || stringField(entry, "role") == "user"
}

func agyEntryText(entry map[string]any) string {
	content := entry["content"]
	if content == nil {
		content = objectField(entry, "message")["content"]
	}
	if text, ok := content.(string); ok {
		return text
	}
	list, ok := content.([]any)
	if !ok {
		return ""
	}
	var texts []string
	for _, block := range list {
		item, ok := block.(map[string]any)
		if !ok || stringField(item, "type") != "text" {
			continue
		}
		if text, ok := item["text"].(string); ok {
			texts = append(texts, text)
		}
	}
	return strings.Join(texts, "\n")
}

func decodeObject(line string) (map[string]any, bool) {
	var entry map[string]any
	if err := json.Unmarshal([]byte(line), &entry); err != nil || entry == nil {
		return nil, false
	}
	return entry, true
}

func truthy(value any) bool {
	switch typed := value.(type) {
	case nil:
		return false
	case bool:
		return typed
	case string:
		return typed != ""
	case float64:
		return typed != 0
	case map[string]any:
		return len(typed) > 0
	case []any:
		return len(typed) > 0
	}
	return true
}
