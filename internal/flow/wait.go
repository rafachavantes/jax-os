package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// RunWait polls the callback line, the ledger, and the pending-delivery spool
// until one of them resolves the run or the timeout expires (exit 0 either way).
func RunWait(e *Env, runID string, timeout time.Duration) (string, error) {
	if !core.RunIDRe.MatchString(runID) {
		return "", Refuse("run-id-invalid")
	}
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", Refuse("unknown-run")
	}
	started, err := l.LoadStarted(runID)
	_ = l.Close()
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", Refuse("unknown-run")
	}
	if started == nil {
		return "", Refuse("unknown-run")
	}
	payload := started.Payload
	callerSession := strValue(payload, "caller_session")
	kind := strValue(payload, "kind")
	if kind == "" {
		kind = started.Role
	}
	repo := strValue(payload, "repo")
	fallback := strValue(payload, "fallback")
	deadline := time.Now().Add(timeout)
	for {
		if lineFile, ok := callbackLineFile(e, callerSession, runID); ok {
			if raw, ok := ReadCappedNoFollow(lineFile, 4096); ok {
				_ = os.Remove(lineFile)
				text := string(raw)
				if idx := strings.IndexByte(text, '\n'); idx >= 0 {
					return strings.TrimSuffix(text[:idx], "\r"), nil
				}
				return text, nil
			}
		}
		if l2, err := openRO(e.DBPath); err == nil {
			finished, err := l2.LoadFinished(runID)
			_ = l2.Close()
			if err == nil && finished != nil {
				return finishedLine(kind, runID, started.Role, finished, false, fallback), nil
			}
		}
		if spooled, ok := spooledFinishedPayload(repo, runID, e.AllowlistRoot); ok {
			return finishedLine(kind, runID, started.Role, spooled, true, fallback), nil
		}
		if !time.Now().Before(deadline) {
			return "[JAXFLOW] " + kind + " " + runID + " wait expired — run may still be going — use jaxflow status/result " + runID, nil
		}
		e.sleep(e.WaitPoll)
	}
}

func callbackLineFile(e *Env, callerSession, runID string) (string, bool) {
	if !core.UUIDRe.MatchString(callerSession) || !core.RunIDRe.MatchString(runID) {
		return "", false
	}
	root := e.CallbacksRoot
	rootInfo, err := os.Lstat(root)
	if err != nil || rootInfo.Mode()&os.ModeSymlink != 0 || !rootInfo.IsDir() {
		return "", false
	}
	sessionDir := filepath.Join(root, callerSession)
	info, err := os.Lstat(sessionDir)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return "", false
	}
	line := filepath.Join(sessionDir, runID+".line")
	info, err = os.Lstat(line)
	if err != nil || info.Mode()&os.ModeSymlink != 0 {
		return "", false
	}
	if !Contained(line, root) {
		return "", false
	}
	return line, true
}

func safeSpoolPath(repo, runID, allowlistRoot string) (string, bool) {
	if repo == "" || allowlistRoot == "" || !core.RunIDRe.MatchString(runID) {
		return "", false
	}
	canonAllow, err := filepath.EvalSymlinks(allowlistRoot)
	if err != nil {
		return "", false
	}
	canonAllow, err = filepath.Abs(canonAllow)
	if err != nil {
		return "", false
	}
	canonRepo, ok := canonicalWithin(repo, canonAllow)
	if !ok {
		return "", false
	}
	canonLocal, ok := canonicalWithin(filepath.Join(canonRepo, ".local"), canonAllow)
	if !ok {
		return "", false
	}
	canonRuns, ok := canonicalWithin(filepath.Join(canonLocal, "runs"), canonAllow)
	if !ok {
		return "", false
	}
	canonRunDir, ok := canonicalWithin(filepath.Join(canonRuns, runID), canonAllow)
	if !ok || !isWithinCanonical(canonRunDir, canonRuns) {
		return "", false
	}
	spool := filepath.Join(canonRunDir, "finished.json")
	info, err := os.Lstat(spool)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return "", false
	}
	canonSpool, ok := canonicalWithin(spool, canonAllow)
	if !ok || !isWithinCanonical(canonSpool, canonRunDir) {
		return "", false
	}
	return canonSpool, true
}

func canonicalWithin(path, canonRoot string) (string, bool) {
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", false
	}
	resolved, err = filepath.Abs(resolved)
	if err != nil {
		return "", false
	}
	if !isWithinCanonical(resolved, canonRoot) {
		return "", false
	}
	return resolved, true
}

func isWithinCanonical(canonPath, canonRoot string) bool {
	rel, err := filepath.Rel(canonRoot, canonPath)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}

func spooledFinishedPayload(repo, runID, allowlistRoot string) (map[string]any, bool) {
	spool, ok := safeSpoolPath(repo, runID, allowlistRoot)
	if !ok {
		return nil, false
	}
	raw, ok := ReadCappedNoFollow(spool, 64*1024)
	if !ok {
		return nil, false
	}
	var event map[string]any
	if err := json.Unmarshal(raw, &event); err != nil {
		return nil, false
	}
	if strValue(event, "type") != "run-finished" {
		return nil, false
	}
	payload, ok := event["payload"].(map[string]any)
	if !ok {
		return nil, false
	}
	return payload, true
}

func finishedLine(kind, runID, role string, payload map[string]any, ledgerPending bool, fallback string) string {
	status := strValue(payload, "contract_status")
	outcome := ""
	if status == "cancelled" {
		outcome = "cancelled"
	} else if hasKey(payload, "result") || hasKey(payload, "verdict") {
		if role == "builder" {
			outcome = strValue(payload, "result")
		} else {
			outcome = strValue(payload, "verdict")
		}
	} else if role == "reviewer" {
		outcome = "no verdict"
	} else {
		outcome = "no result"
	}
	var stage, diagnostic, contractStatus, reportPath *string
	if v, ok := payload["stage"]; ok && v != nil {
		s := dash(v)
		stage = &s
	}
	if v, ok := payload["diagnostic"]; ok && v != nil {
		s := dash(v)
		diagnostic = &s
	}
	if status != "" {
		s := status
		contractStatus = &s
	}
	if v, ok := payload["report_path"]; ok && v != nil {
		s := dash(v)
		reportPath = &s
	}
	return FormatCallbackLine(kind, runID, outcome, stage, diagnostic, contractStatus, reportPath, ledgerPending, fallback)
}
