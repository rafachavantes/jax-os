package hook

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	runIDRe = sync.OnceValue(func() *regexp.Regexp {
		return regexp.MustCompile(`^[0-9a-f]{12}$`)
	})
	dispatchKinds = map[string]struct{}{"build": {}, "diff": {}, "spec": {}, "plan": {}}
)

func claudeCallback(o *options) (int, error) {
	raw, err := io.ReadAll(o.stdin)
	if err != nil {
		return 0, nil
	}
	payload := map[string]any{}
	if strings.TrimSpace(string(raw)) != "" {
		if err := json.Unmarshal(raw, &payload); err != nil {
			return 0, nil
		}
	}
	sessionID := stringField(payload, "session_id")
	if !uuidRe().MatchString(sessionID) {
		return 0, nil
	}
	sessionDir := filepath.Join(o.home, "callbacks", sessionID)
	info, err := os.Stat(sessionDir)
	if err != nil || !info.IsDir() {
		return 0, nil
	}
	pending, err := filepath.Glob(filepath.Join(sessionDir, "*.json"))
	if err != nil || len(pending) == 0 {
		return 0, nil
	}
	sort.Strings(pending)
	claimedPath, ok := claimPointer(pending[0])
	if !ok {
		return 0, nil
	}
	runID, kind, ok := validateClaimedPointer(claimedPath)
	if !ok {
		_ = os.Remove(claimedPath)
		_, _ = fmt.Fprintf(o.stderr, "jaxflow-hook: dropped malformed callback pointer %s\n", claimedPath)
		return 0, nil
	}
	return watchForLine(sessionDir, runID, kind, claimedPath, o)
}

func claimPointer(pointerPath string) (string, bool) {
	claimedPath := strings.TrimSuffix(pointerPath, filepath.Ext(pointerPath)) + ".claimed"
	if err := os.Rename(pointerPath, claimedPath); err != nil {
		return "", false
	}
	return claimedPath, true
}

func validateClaimedPointer(claimedPath string) (string, string, bool) {
	raw, err := os.ReadFile(claimedPath)
	if err != nil {
		return "", "", false
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil || data == nil || len(data) != 2 {
		return "", "", false
	}
	if _, ok := data["run_id"]; !ok {
		return "", "", false
	}
	if _, ok := data["kind"]; !ok {
		return "", "", false
	}
	runID, ok := data["run_id"].(string)
	if !ok {
		return "", "", false
	}
	kind, ok := data["kind"].(string)
	if !ok {
		return "", "", false
	}
	stem := strings.TrimSuffix(filepath.Base(claimedPath), ".claimed")
	if !runIDRe().MatchString(runID) || runID != stem {
		return "", "", false
	}
	if _, ok := dispatchKinds[kind]; !ok {
		return "", "", false
	}
	return runID, kind, true
}

func watchForLine(sessionDir, runID, kind, claimedPath string, o *options) (int, error) {
	linePath := filepath.Join(sessionDir, runID+".line")
	deadline := time.Now().Add(o.watchDeadline)
	for {
		if info, err := os.Stat(linePath); err == nil && info.Mode().IsRegular() {
			return deliverLine(linePath, claimedPath, o), nil
		}
		if !time.Now().Before(deadline) {
			_ = os.Remove(claimedPath)
			_, _ = fmt.Fprintf(o.stderr,
				"[JAXFLOW] %s %s callback watcher expired — run may still be going — use jaxflow status/result %s\n",
				kind, runID, runID)
			return 2, nil
		}
		time.Sleep(o.pollInterval)
	}
}

func deliverLine(linePath, claimedPath string, o *options) int {
	raw, err := os.ReadFile(linePath)
	if err != nil {
		raw = nil
	}
	if len(raw) > 4096 {
		raw = raw[:4096]
	}
	text := ""
	if strings.TrimSpace(string(raw)) != "" {
		text = strings.SplitN(string(raw), "\n", 2)[0]
	}
	_ = os.Remove(claimedPath)
	_ = os.Remove(linePath)
	_, _ = fmt.Fprintln(o.stderr, text)
	return 2
}

func watchForAnswer(sessionDir string, eventID int, o *options) (int, error) {
	armedPath := filepath.Join(sessionDir, fmt.Sprintf("answer-%d.armed", eventID))
	answerPath := filepath.Join(sessionDir, fmt.Sprintf("answer-%d.answer", eventID))
	deadline := time.Now().Add(o.watchDeadline)
	for {
		if superseded(sessionDir, eventID) {
			_ = os.Remove(armedPath)
			_ = os.Remove(answerPath)
			return 0, nil
		}
		if info, err := os.Stat(answerPath); err == nil && info.Mode().IsRegular() {
			raw, err := os.ReadFile(answerPath)
			if err != nil {
				raw = nil
			}
			if len(raw) > 4096 {
				raw = raw[:4096]
			}
			text := strings.TrimSpace(string(raw))
			_ = os.Remove(armedPath)
			_ = os.Remove(answerPath)
			_, _ = fmt.Fprintln(o.stderr, text)
			return 2, nil
		}
		if !time.Now().Before(deadline) {
			_ = os.Remove(armedPath)
			return 0, nil
		}
		time.Sleep(o.pollInterval)
	}
}

func superseded(sessionDir string, eventID int) bool {
	matches, err := filepath.Glob(filepath.Join(sessionDir, "answer-*.armed"))
	if err != nil {
		return false
	}
	for _, path := range matches {
		if armedEventID(path) > eventID {
			return true
		}
	}
	return false
}

func armedEventID(path string) int {
	name := filepath.Base(path)
	trimmed := strings.TrimSuffix(strings.TrimPrefix(name, "answer-"), ".armed")
	value, err := strconv.Atoi(trimmed)
	if err != nil {
		return -1
	}
	return value
}
