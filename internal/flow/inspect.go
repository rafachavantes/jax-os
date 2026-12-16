package flow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func RunStatus(e *Env, runID string) (string, error) {
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "unknown", nil
	}
	defer func() { _ = l.Close() }()
	started, err := l.LoadStarted(runID)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "unknown", nil
	}
	if started == nil {
		return "unknown", nil
	}
	finished, err := l.LoadFinished(runID)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "unknown", nil
	}
	var text string
	if finished != nil {
		contractStatus := strValue(finished, "contract_status")
		stage, hasStage := finished["stage"]
		diagnostic := strValue(finished, "diagnostic")
		switch contractStatus {
		case "interrupted":
			text = fmt.Sprintf("finished(interrupted) · %v — %s", valueOrDash(stage, hasStage), diagnostic)
		case "cancelled":
			text = "finished(cancelled)"
		default:
			result, hasResult := finished["result"]
			verdict, hasVerdict := finished["verdict"]
			outcome := ""
			if hasResult || hasVerdict {
				if started.Role == "builder" {
					outcome = fmt.Sprint(result)
				} else {
					outcome = fmt.Sprint(verdict)
				}
			} else if started.Role == "reviewer" {
				outcome = "no verdict"
			}
			if outcome != "" && outcome != "<nil>" {
				paren := outcome
				if contractStatus == "missing" || contractStatus == "invalid" {
					paren = outcome + ", report " + contractStatus
				}
				text = "finished(" + paren + ")"
				if hasStage && stage != nil {
					text = fmt.Sprintf("%s · %v — %s", text, stage, diagnostic)
				}
			} else {
				reason := strValue(finished, "reason")
				if reason != "" {
					text = fmt.Sprintf("finished(failed: %s, exit %v)", reason, valueOrDash(finished["exit_code"], hasKey(finished, "exit_code")))
				} else {
					text = "finished(no result)"
				}
			}
		}
	} else {
		session := strValue(started.Payload, "session")
		probe := e.run([]string{"tmux", "has-session", "-t", session}, "")
		if probe.Code == 0 {
			text = "running"
		} else {
			text = "dead"
		}
	}
	if history := managedHistoryLines(e, started.Payload, runID); history != "" {
		text += "\n" + history
	}
	if hint := checkpointHint(started.Payload, runID); hint != "" {
		text += "\n" + hint
	}
	if chain := chainBlock(e, runID); chain != "" {
		text = chain + "\n" + text
	}
	return text, nil
}

func valueOrDash(v any, present bool) any {
	if !present || v == nil {
		return "-"
	}
	return v
}

func RunResultCmd(e *Env, runID string) (string, error) {
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", Refuse("unknown-run")
	}
	defer func() { _ = l.Close() }()
	started, err := l.LoadStarted(runID)
	if err != nil || started == nil {
		return "", Refuse("unknown-run")
	}
	finished, err := l.LoadFinished(runID)
	if err != nil {
		return "", Refuse("unknown-run")
	}
	if finished == nil {
		return "", Refuse("run-not-finished", "hint: run "+runID+" has no terminal row yet; use jaxflow status or jaxflow wait")
	}
	if started.Role == "reviewer" {
		if runtime := strValue(started.Payload, "runtime"); runtime != "" {
			if line := reviewerRuntimeLine(runtime, reviewerFallback(strValue(started.Payload, "caller"), runtime)); line != "" {
				e.printLine("%s\n", line)
			}
		}
	}
	history := managedHistoryLines(e, started.Payload, runID)
	hint := checkpointHint(started.Payload, runID)
	var extras string
	if history != "" && hint != "" {
		extras = history + "\n" + hint
	} else if history != "" {
		extras = history
	} else if hint != "" {
		extras = hint
	}
	contractStatus := strValue(finished, "contract_status")
	if contractStatus == "cancelled" {
		text := "cancelled — " + strValue(finished, "summary")
		if extras != "" {
			return extras + "\n" + text, nil
		}
		return text, nil
	}
	if contractStatus == "interrupted" {
		outcome := "no verdict"
		if started.Role == "builder" {
			outcome = strValue(finished, "result")
		}
		text := fmt.Sprintf("interrupted — %s · %v — %s", outcome, valueOrDash(finished["stage"], hasKey(finished, "stage")), strValue(finished, "diagnostic"))
		if extras != "" {
			return extras + "\n" + text, nil
		}
		return text, nil
	}
	if reason, ok := finished["reason"]; ok && reason != nil {
		logPath := filepath.Join(strValue(started.Payload, "repo"), ".local", "runs", runID, "child.log")
		var lines strings.Builder
		fmt.Fprintf(&lines, "exit_code: %v\n", valueOrDash(finished["exit_code"], hasKey(finished, "exit_code")))
		if outcome, ok := finished["result"]; ok && outcome != nil {
			fmt.Fprintf(&lines, "outcome: %v\n", outcome)
		} else if outcome, ok := finished["verdict"]; ok && outcome != nil {
			fmt.Fprintf(&lines, "outcome: %v\n", outcome)
		}
		if stage, ok := finished["stage"]; ok && stage != nil {
			fmt.Fprintf(&lines, "stage: %v\n", stage)
			fmt.Fprintf(&lines, "diagnostic: %s\n", strValue(finished, "diagnostic"))
		}
		fmt.Fprintf(&lines, "reason: %v\n", reason)
		fmt.Fprintf(&lines, "tail:\n%s\n", strValue(finished, "tail"))
		if context, ok := finished["log_context"].([]any); ok && len(context) > 0 {
			parts := make([]string, 0, len(context))
			for _, item := range context {
				parts = append(parts, fmt.Sprint(item))
			}
			lines.WriteString("log context:\n" + strings.Join(parts, "\n---\n") + "\n")
		}
		fmt.Fprintf(&lines, "child.log: %s\n\n", logPath)
		e.printLine("%s", lines.String())
	}
	if tally, ok := finished["tally"]; ok && tally != nil {
		e.printLine("%v\n", tally)
	}
	var root string
	if started.Role == "builder" {
		root = branchWorktreePath(e.AllowlistRoot, started.Project, strValue(started.Payload, "target"), false)
	} else {
		root = strValue(started.Payload, "repo")
	}
	expected := filepath.Join(root, ".local", "reports", runID+".md")
	if strValue(finished, "report_path") != expected {
		return "", Refuse("report-path-mismatch")
	}
	resolved := ResolveLoose(expected)
	if !Contained(resolved, e.AllowlistRoot) {
		return "", Refuse("path-outside-allowlist")
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.Mode().IsRegular() {
		return "", Refuse("report-missing")
	}
	body, err := os.ReadFile(resolved)
	if err != nil {
		return "", Refuse("report-missing")
	}
	bodyText := resolved + "\n" + string(body)
	if extras != "" {
		bodyText = extras + "\n" + bodyText
	}
	if started.Role == "reviewer" {
		if chain := chainBlock(e, runID); chain != "" {
			return chain + "\n" + bodyText, nil
		}
	}
	return bodyText, nil
}

func branchWorktreePath(allowlistRoot, project, branch string, resolve bool) string {
	path := filepath.Join(allowlistRoot, project+"-"+strings.ReplaceAll(branch, "/", "-"))
	if resolve {
		return ResolveLoose(path)
	}
	return path
}

// pruneCancelledBuilderCheckpoints prunes the checkpoint refs owned by a
// cancelled builder attempt, best-effort under the worktree claim.
func pruneCancelledBuilderCheckpoints(e *Env, started *startedRow, runID string) {
	if started == nil || started.Role != "builder" {
		return
	}
	repo := strValue(started.Payload, "repo")
	branch := strValue(started.Payload, "target")
	if branch == "" {
		branch = strValue(started.Payload, "branch")
	}
	rootID := strValue(started.Payload, "root_build_run_id")
	if rootID == "" {
		rootID = runID
	}
	if repo == "" || branch == "" {
		return
	}
	if !checkpointPruneValidated(e, repo, true) {
		return
	}
	worktree := branchWorktreePath(e.AllowlistRoot, started.Project, branch, true)
	claim, err := worktreeClaimRetry(e, repo, worktree)
	if err != nil {
		e.printErr("checkpoint-ref: cancel prune skipped (lock busy)\n")
		return
	}
	defer func() { _ = claim.Close() }()
	pruneCheckpointsForRun(e, repo, rootID, runID)
}

// RunCancel kills a run's tmux session, waits for the worker's own terminal row,
// then replays the spool or posts a synthetic cancelled row.
func RunCancel(e *Env, runID string) (string, error) {
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", Refuse("unknown-run")
	}
	started, err := l.LoadStarted(runID)
	if err != nil || started == nil {
		_ = l.Close()
		return "", Refuse("unknown-run")
	}
	finished, err := l.HasFinished(runID)
	_ = l.Close()
	if err != nil {
		return "", Refuse("unknown-run")
	}
	if finished {
		return "", Refuse("already-finished")
	}
	payload := started.Payload
	if started.Role == "builder" {
		priorRepo := strValue(payload, "repo")
		priorBranch := strValue(payload, "target")
		if priorRepo != "" && priorBranch != "" {
			l2, _ := openRO(e.DBPath)
			if l2 != nil {
				latest, _ := l2.LatestBuilderAttempt(started.Project, priorRepo, priorBranch)
				_ = l2.Close()
				if latest != "" && latest != runID {
					return "", Refuse("resume-ineligible")
				}
			}
		}
	}
	if session := strings.TrimSpace(strValue(payload, "session")); session != "" {
		e.run([]string{"tmux", "kill-session", "-t", "=" + session}, "")
	}

	polls := int(e.CancelWait / e.CancelPoll)
	if polls < 1 {
		polls = 1
	}
	for i := 0; i < polls; i++ {
		l2, err := openRO(e.DBPath)
		if err == nil {
			won, err := l2.LoadFinished(runID)
			_ = l2.Close()
			if err == nil && won != nil {
				pruneCancelledBuilderCheckpoints(e, started, runID)
				outcome := "no verdict"
				if started.Role == "builder" {
					outcome = strValue(won, "result")
				}
				return fmt.Sprintf("finalized by worker — %s · %s — %s", outcome, dash(won["stage"]), dash(won["diagnostic"])), nil
			}
		}
		e.sleep(e.CancelPoll)
	}

	if repo := strValue(payload, "repo"); repo != "" {
		if spoolPath, ok := safeSpoolPath(repo, runID, e.AllowlistRoot); ok {
			if raw, ok := ReadCappedNoFollow(spoolPath, 64*1024); ok {
				var event map[string]any
				if json.Unmarshal(raw, &event) == nil {
					status, decoded, err := e.postWorkflow(e.EventsURL, event)
					if err != nil {
						return "", e.hubRefusal(err)
					}
					delivered := status == 409 || (status >= 200 && status < 300 && decoded != nil && decoded["ok"] == true)
					if !delivered {
						return "", Refuse(hubRejectedCode(status, decoded))
					}
					_ = os.Remove(spoolPath)
					pruneCancelledBuilderCheckpoints(e, started, runID)
					spooled, _ := event["payload"].(map[string]any)
					outcome := "no verdict"
					if started.Role == "builder" {
						outcome = strValue(spooled, "result")
					}
					return fmt.Sprintf("finalized from spool — %s · %s — %s", outcome, dash(spooled["stage"]), dash(spooled["diagnostic"])), nil
				}
			}
		}
	}

	cancelPayload := map[string]any{
		"phase": strValue(payload, "phase"), "exit_code": nil, "contract_status": "cancelled",
		"report_path": nil, "summary": "cancelled by " + strValue(payload, "caller") + " at " + ISO8601(e.now()),
	}
	if started.Role == "builder" {
		cancelPayload["head_sha"] = nil
	}
	body := map[string]any{
		"run_id": runID, "project": started.Project, "role": started.Role,
		"type": "run-finished", "source": "deterministic", "emitter": "wrapper", "payload": cancelPayload,
	}
	status, decoded, err := e.postWorkflow(e.EventsURL, body)
	if err != nil {
		return "", e.hubRefusal(err)
	}
	if status == 409 {
		pruneCancelledBuilderCheckpoints(e, started, runID)
		return "", Refuse("already-finished")
	}
	if status < 200 || status >= 300 || decoded == nil || decoded["ok"] != true {
		return "", Refuse(hubRejectedCode(status, decoded))
	}
	pruneCancelledBuilderCheckpoints(e, started, runID)
	return "cancelled", nil
}

func dash(v any) string {
	if v == nil {
		return "-"
	}
	return fmt.Sprint(v)
}

func hubRejectedCode(status int, decoded map[string]any) string {
	detail := fmt.Sprint(status)
	if decoded != nil {
		if errText, ok := decoded["error"].(string); ok {
			detail = fmt.Sprintf("%d %s", status, errText)
		}
	}
	return bound("hub-rejected: "+detail, 200)
}

func (e *Env) sleep(d time.Duration) {
	if e.Sleep != nil {
		e.Sleep(d)
		return
	}
	time.Sleep(d)
}
