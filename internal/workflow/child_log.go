package workflow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/files"
)

// ChildLogTailBytes mirrors jaxflow_run.py's CHILD_LOG_CLASSIFY_WINDOW.
const ChildLogTailBytes = 65536

// ChildLogPath mirrors scripts/jaxflow_run.py's child_log_path. Both inputs are
// validated before any join: run_id shape, repo inside the files allowlist, and
// any existing ancestor directory (.local/runs/<id>) canonicalizing within repo.
func ChildLogPath(reposRoot, repo, runID string) *string {
	if !core.RunIDRe.MatchString(runID) {
		return nil
	}
	if _, ok := files.RelativeWithin(reposRoot, repo); !ok {
		return nil
	}
	canonRepo, err := filepath.EvalSymlinks(repo)
	if err != nil {
		return nil
	}
	current := canonRepo
	for _, part := range []string{".local", "runs", runID} {
		next := filepath.Join(current, part)
		if _, err := os.Lstat(next); err != nil {
			if os.IsNotExist(err) {
				path := filepath.Join(canonRepo, ".local", "runs", runID, "child.log")
				return &path
			}
			return nil
		}
		canonNext, err := filepath.EvalSymlinks(next)
		if err != nil {
			return nil
		}
		if _, ok := files.RelativeWithin(canonRepo, canonNext); !ok {
			return nil
		}
		if _, ok := files.RelativeWithin(reposRoot, canonNext); !ok {
			return nil
		}
		current = canonNext
	}
	path := filepath.Join(current, "child.log")
	if info, err := os.Lstat(path); err == nil {
		if !info.Mode().IsRegular() {
			return nil
		}
		if _, ok := files.RelativeWithin(canonRepo, path); !ok {
			return nil
		}
	} else if !os.IsNotExist(err) {
		return nil
	}
	return &path
}

// ReadChildLogTail reads at most the last 64 KiB via a seek from the end.
// A symlink is rejected (lstat), never followed. Any failure is nil.
func ReadChildLogTail(path string) *string {
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() {
		return nil
	}
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFREG {
		return nil
	}
	size := st.Size
	length := size
	if length > ChildLogTailBytes {
		length = ChildLogTailBytes
	}
	if length < 0 {
		return nil
	}
	buf := make([]byte, length)
	read := 0
	for int64(read) < length {
		n, err := unix.Pread(fd, buf[read:], size-length+int64(read))
		if err != nil || n == 0 {
			break
		}
		read += n
	}
	out := string(buf[:read])
	return &out
}

// LastStreamTextLine keeps the last valid NDJSON text event's first physical
// line, bounded to 300 UTF-16 units. `text` must already be redacted.
func LastStreamTextLine(text string) *string {
	var lastText *string
	for _, raw := range splitLogLines(text) {
		line := core.TrimJSWhitespace(raw)
		if line == "" {
			continue
		}
		var decoded any
		if err := json.Unmarshal([]byte(line), &decoded); err != nil {
			continue
		}
		event, ok := decoded.(map[string]any)
		if !ok || event["type"] != "text" {
			continue
		}
		part, ok := event["part"].(map[string]any)
		if !ok {
			continue
		}
		t, ok := part["text"].(string)
		if !ok || core.TrimJSWhitespace(t) == "" {
			continue
		}
		value := t
		lastText = &value
	}
	if lastText == nil {
		return nil
	}
	firstLine := core.TrimJSWhitespace(splitLogLines(*lastText)[0])
	if firstLine == "" {
		return nil
	}
	out := truncateUTF16(firstLine, 300)
	return &out
}

// RuntimeErrorDiagnostic returns the normalized diagnostic when lastLine is a
// terminal NDJSON error event. lastLine must already be redacted.
func RuntimeErrorDiagnostic(lastLine string) (string, bool) {
	if lastLine == "" {
		return "", false
	}
	var event map[string]any
	if err := json.Unmarshal([]byte(lastLine), &event); err != nil {
		return "", false
	}
	if event["type"] != "error" {
		return "", false
	}
	if nested, ok := event["error"].(map[string]any); ok {
		event = nested
	}
	data, _ := event["data"].(map[string]any)
	flatten := func(text string) string {
		cleaned := strings.Map(func(r rune) rune {
			if r < 32 {
				return ' '
			}
			return r
		}, text)
		return strings.Join(strings.Fields(cleaned), " ")
	}
	var parts []string
	name, _ := event["name"].(string)
	if flattened := flatten(name); flattened != "" {
		parts = append(parts, flattened)
	}
	if data != nil {
		if statusCode, ok := data["statusCode"]; ok && statusCode != nil && statusCode != "" {
			parts = append(parts, fmt.Sprint(statusCode))
		}
		message, _ := data["message"].(string)
		if flattened := flatten(message); flattened != "" {
			parts = append(parts, flattened)
		}
	}
	if len(parts) == 0 {
		return "runtime error — no cause emitted", true
	}
	runes := []rune(flatten(strings.Join(parts, " ")))
	if len(runes) > 300 {
		runes = runes[:300]
	}
	return string(runes), true
}

func truncateUTF16(s string, max int) string {
	units := 0
	for i, r := range s {
		width := 1
		if r > 0xFFFF {
			width = 2
		}
		if units+width > max {
			return s[:i]
		}
		units += width
	}
	return s
}

func splitLogLines(s string) []string {
	lines := make([]string, 0, 8)
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] != '\n' {
			continue
		}
		line := s[start:i]
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		lines = append(lines, line)
		start = i + 1
	}
	lines = append(lines, s[start:])
	return lines
}
