package flow

import (
	"context"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func formatCallbackLine(kind, runID, outcome string, stage, diagnostic, contractStatus, reportPath *string, ledgerPending bool, fallback string) string {
	return FormatCallbackLine(kind, runID, outcome, stage, diagnostic, contractStatus, reportPath, ledgerPending, fallback)
}

func sendCallback(e *Env, manifest map[string]any, kind, outcome string, reportPath, stage, diagnostic *string, contractStatus string, ledgerPending bool) {
	if noCallbackFlag, _ := manifest["no_callback"].(bool); noCallbackFlag {
		return
	}
	runID := strValue(manifest, "run_id")
	line := formatCallbackLine(kind, runID, outcome, stage, diagnostic, &contractStatus, reportPath, ledgerPending, strValue(manifest, "fallback"))
	if strValue(manifest, "caller") == "codex" {
		session := strValue(manifest, "caller_session")
		if !core.UUIDRe.MatchString(session) {
			e.printErr("callback delivery failed: %s invalid-session; use jaxflow status/result\n", runID)
			return
		}
		result := e.run([]string{"codex", "queue", "--thread", session, "--message", line}, "")
		if result.Code != 0 {
			e.printErr("callback delivery failed: %s queue-failed; use jaxflow status/result\n", runID)
		}
		return
	}
	if strValue(manifest, "caller") == "agy" {
		session := strValue(manifest, "caller_session")
		if core.UUIDRe.MatchString(session) {
			if delivered, err := workflow.DeliverAgyCallback(context.Background(), e.agySocketPath(), session, runID, line); err == nil && delivered {
				return
			}
		}
	}
	writeCallbackFile(e, strValue(manifest, "caller_session"), runID, ".line", line+"\n", "callback delivery")
}

// deliverTerminalEvent spools, posts, and unspools a terminal event.
func deliverTerminalEvent(e *Env, repo, runID string, event map[string]any) bool {
	path := spoolPath(repo, runID)
	if err := writeSpoolAt(path, event); err != nil {
		e.printLine("event delivery FAILED: %s\n", bound(err.Error(), 200))
		return false
	}
	if _, err := e.PostEvent(event); err != nil {
		e.printLine("event delivery FAILED: %s\n", bound(err.Error(), 200))
		return false
	}
	_ = os.Remove(path)
	return true
}

func readPriorReportText(repo, runID string) string {
	path, ok := SafeRunSubpath(repo, "reports", runID, ".md")
	if !ok {
		return ""
	}
	raw, ok := ReadCappedNoFollow(path, reportCopyMax)
	if !ok {
		return ""
	}
	return string(raw)
}

func reviewRoundTally(e *Env, repo, project, kind, target, runID, newText string) string {
	l, err := openRO(e.DBPath)
	if err != nil {
		return ""
	}
	prevID, err := l.PreviousOKReview(project, kind, target, runID)
	_ = l.Close()
	if err != nil || prevID == "" {
		return ""
	}
	prevText := readPriorReportText(repo, prevID)
	if prevText == "" {
		return ""
	}
	return buildReviewTally(e, newText, prevText)
}

func reviewerFinishPayload(e *Env, manifest map[string]any, paths RunPaths, runID, project, phase string, child childResult) (map[string]any, string, string, bool) {
	status, summary, verdict, findings := FinalizeReviewerReport(e, paths, runID, project, phase)
	payload := map[string]any{
		"phase": phase, "exit_code": child.exitCode, "contract_status": status,
		"report_path": paths.Report, "summary": flatBound(summary, 200),
	}
	if status == "ok" {
		payload["verdict"] = verdict
		if findings != nil {
			payload["findings"] = findings
		}
		if raw, err := os.ReadFile(paths.Report); err == nil {
			if tally := reviewRoundTally(e, strValue(manifest, "repo"), project, strValue(manifest, "kind"), strValue(manifest, "target"), runID, string(raw)); tally != "" {
				payload["tally"] = tally
			}
		}
	} else {
		outcome := DeriveOutcome(Evidence{
			Role: "reviewer", ContractStatus: status,
			StreamLastLine: lastNonEmptyLine(child.logText), ExitCode: child.exitCode, ExitKnown: true,
			VerifyFrames: nil, TestsWritten: true,
			LastStreamText: lastStreamText(child.logText), HasLastText: true,
		})
		if outcome.Stage != "" {
			payload["stage"] = outcome.Stage
			payload["diagnostic"] = outcome.Diagnostic
		}
	}
	logDiagnosis(e, payload, child.logText, child.exitCode, true, status)
	capPayloadBytes(payload, runFinishedPayloadMax)
	event := map[string]any{
		"run_id": runID, "project": project, "role": "reviewer", "type": "run-finished",
		"source": "deterministic", "emitter": "wrapper", "payload": payload,
	}
	delivered := deliverTerminalEvent(e, strValue(manifest, "repo"), runID, event)
	return payload, summary, status, delivered
}

func finishReviewerWorker(e *Env, manifest map[string]any, repo string, paths RunPaths, runID, project, phase, kind string, child childResult, statusFirst bool) int {
	payload, summary, status, delivered := reviewerFinishPayload(e, manifest, paths, runID, project, phase, child)
	manifest["worker_summary"] = summary
	manifest["worker_contract_status"] = status
	manifest["worker_outcome"] = strValue(payload, "verdict")
	if statusFirst {
		updateStatusFromManifest(e, manifest)
	}
	outcome := strValue(payload, "verdict")
	if outcome == "" {
		outcome = "no verdict"
	}
	var stagePtr, diagPtr *string
	if value, ok := payload["stage"]; ok {
		stageText := dash(value)
		stagePtr = &stageText
	}
	if value, ok := payload["diagnostic"]; ok {
		diagnosticText := dash(value)
		diagPtr = &diagnosticText
	}
	reportPath := paths.Report
	sendCallback(e, manifest, kind, outcome, &reportPath, stagePtr, diagPtr, status, !delivered)
	return 0
}

func updateStatusFromManifest(e *Env, manifest map[string]any) {
	repo := strValue(manifest, "repo")
	if repo == "" {
		return
	}
	dispatchStart, _ := parseISOTime(strValue(manifest, "dispatch_start"))
	specGate, _ := manifest["spec_gate_required"].(bool)
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: strValue(manifest, "kind"), Runtime: strValue(manifest, "runtime"),
		Branch: strValue(manifest, "branch"), Target: strValue(manifest, "target"),
		DispatchStart: dispatchStart, WorkerSummary: strValue(manifest, "worker_summary"),
		WorkerOutcome: strValue(manifest, "worker_outcome"), SpecGateRequired: specGate,
	})
}

func builderStartedPayload(e *Env, runID string) map[string]any {
	l, err := openRO(e.DBPath)
	if err != nil {
		return nil
	}
	defer func() { _ = l.Close() }()
	payload, _, _, err := l.BuilderRunRows(runID)
	if err != nil {
		return nil
	}
	return payload
}

func managedLineageAgrees(manifest, started map[string]any) bool {
	if started == nil {
		return false
	}
	if ResolveLoose(strValue(started, "repo")) != ResolveLoose(strValue(manifest, "repo")) {
		return false
	}
	for _, key := range []string{"runtime", "session", "requested_profile", "model", "effort", "root_build_run_id", "resumes_run_id"} {
		if strValue(started, key) != strValue(manifest, key) {
			return false
		}
	}
	return strValue(started, "target") == strValue(manifest, "target")
}

func treatsAsManaged(manifest map[string]any) bool {
	profile := strValue(manifest, "requested_profile")
	return strValue(manifest, "runtime") == "opencode-builder" || profile == "default" || profile == "fallback"
}

func cancelPayloadForRefusal(e *Env, manifest map[string]any, message, repo string, delivered bool) {
	runID := strValue(manifest, "run_id")
	event := map[string]any{
		"run_id": runID, "project": strValue(manifest, "project"), "role": "builder",
		"type": "run-finished", "source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"phase": strValue(manifest, "phase"), "exit_code": nil, "contract_status": "cancelled",
			"report_path": nil, "summary": flatBound(message, 200), "head_sha": nil,
		},
	}
	path := spoolPath(repo, runID)
	_ = writeSpoolAt(path, event)
	_, postErr := e.PostEvent(event)
	if postErr == nil {
		delivered = true
		_ = os.Remove(path)
	}
	manifest["worker_summary"] = flatBound(message, 200)
	manifest["worker_contract_status"] = "cancelled"
	manifest["worker_outcome"] = nil
	sendCallback(e, manifest, strValue(manifest, "kind"), "cancelled", nil, nil, nil, "cancelled", !delivered)
}

func refuseBuilderRun(e *Env, message string, manifest map[string]any, controlRepo, worktree, branch string) int {
	e.printErr("%s\n", message)
	runID := strValue(manifest, "run_id")
	cancelPayloadForRefusal(e, manifest, message, controlRepo, false)
	started := builderStartedPayload(e, runID)
	fresh := started != nil && strValue(started, "resumes_run_id") == "" &&
		(strValue(started, "root_build_run_id") == "" || strValue(started, "root_build_run_id") == runID)
	var ownsReservation bool
	if treatsAsManaged(manifest) {
		_, checkpointErr := os.Stat(checkpointPath(controlRepo, runID))
		ownsReservation = fresh && managedLineageAgrees(manifest, started) && os.IsNotExist(checkpointErr)
	} else {
		ownsReservation = started == nil || fresh
	}
	if ownsReservation {
		cleanupWorktree(e, worktree, branch, controlRepo)
		pruneCheckpointsByPrefix(e, controlRepo, runID)
		_ = os.RemoveAll(manifestDir(controlRepo, runID))
	}
	return REFUSED
}

func refuseUnvalidatedBuilderRun(e *Env, message string, manifest map[string]any, manifestPath string) int {
	e.printErr("%s\n", message)
	runID := strValue(manifest, "run_id")
	event := map[string]any{
		"run_id": runID, "project": strValue(manifest, "project"), "role": "builder",
		"type": "run-finished", "source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"phase": strValue(manifest, "phase"), "exit_code": nil, "contract_status": "cancelled",
			"report_path": nil, "summary": flatBound(message, 200), "head_sha": nil,
		},
	}
	path := filepath.Join(filepath.Dir(manifestPath), "finished.json")
	_ = writeSpoolAt(path, event)
	delivered := true
	if _, err := e.PostEvent(event); err != nil {
		delivered = false
	} else {
		_ = os.Remove(path)
	}
	manifest["worker_summary"] = flatBound(message, 200)
	manifest["worker_contract_status"] = "cancelled"
	manifest["worker_outcome"] = nil
	sendCallback(e, manifest, strValue(manifest, "kind"), "cancelled", nil, nil, nil, "cancelled", !delivered)
	return REFUSED
}

func refuseDiffRun(e *Env, message string, manifest map[string]any, manifestPath string) int {
	e.printErr("%s\n", message)
	runID := strValue(manifest, "run_id")
	event := map[string]any{
		"run_id": runID, "project": strValue(manifest, "project"), "role": "reviewer",
		"type": "run-finished", "source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"phase": strValue(manifest, "phase"), "exit_code": nil, "contract_status": "cancelled",
			"report_path": nil, "summary": flatBound(message, 200),
		},
	}
	path := filepath.Join(filepath.Dir(manifestPath), "finished.json")
	_ = writeSpoolAt(path, event)
	delivered := true
	if _, err := e.PostEvent(event); err != nil {
		delivered = false
	} else {
		_ = os.Remove(path)
	}
	manifest["worker_summary"] = flatBound(message, 200)
	manifest["worker_contract_status"] = "cancelled"
	manifest["worker_outcome"] = nil
	sendCallback(e, manifest, strValue(manifest, "kind"), "cancelled", nil, nil, nil, "cancelled", !delivered)
	return REFUSED
}

func validateRunPaths(manifest map[string]any, allowlistRoot string) (string, string, bool) {
	runID := strValue(manifest, "run_id")
	if !core.RunIDRe.MatchString(runID) {
		return "", "", false
	}
	controlRepo := ResolveLoose(strValue(manifest, "repo"))
	worktree := ResolveLoose(strValue(manifest, "worktree"))
	expected := branchWorktreePath(allowlistRoot, strValue(manifest, "project"), strValue(manifest, "target"), true)
	branch := strValue(manifest, "branch")
	if controlRepo == "" || worktree == "" ||
		!Contained(controlRepo, allowlistRoot) || !Contained(worktree, allowlistRoot) ||
		worktree != expected || (branch != "" && branch != strValue(manifest, "target")) {
		return "", "", false
	}
	return controlRepo, worktree, true
}

func manifestIdentityError(manifestPath, controlRepo, runID string) string {
	expected := filepath.Join(manifestDir(controlRepo, runID), "manifest.json")
	if ResolveLoose(manifestPath) != ResolveLoose(expected) {
		return "path-outside-allowlist"
	}
	info, err := os.Lstat(manifestPath)
	if err != nil {
		return "agent-settings-permissions"
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return "agent-settings-symlink"
	}
	if !info.Mode().IsRegular() {
		return "agent-settings-permissions"
	}
	return ""
}

func findSecretInList(text string) string {
	for _, line := range strings.Split(text, "\n") {
		if trimmed := strings.TrimSpace(line); trimmed != "" && IsSecretPath(trimmed) {
			return trimmed
		}
	}
	return ""
}
