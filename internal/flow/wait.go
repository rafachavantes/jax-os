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
		return "", Refuse("unknown-run")
	}
	started, err := l.LoadStarted(runID)
	_ = l.Close()
	if err != nil || started == nil {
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
		if spooled, ok := spooledFinishedPayload(repo, runID); ok {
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

func spooledFinishedPayload(repo, runID string) (map[string]any, bool) {
	if repo == "" {
		return nil, false
	}
	runDir, ok := SafeRunSubpath(repo, "runs", runID, "")
	if !ok {
		return nil, false
	}
	spool := filepath.Join(runDir, "finished.json")
	if info, err := os.Lstat(spool); err != nil || info.Mode()&os.ModeSymlink != 0 {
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
