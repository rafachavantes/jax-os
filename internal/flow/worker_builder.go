package flow

import (
	"os"
	"path/filepath"
	"strings"
)

func childLogPath(repo, runID string) string {
	return filepath.Join(manifestDir(repo, runID), "child.log")
}

func builderReadRoots(e *Env, controlRepo, worktree string, documents []string) []string {
	var roots []string
	appendRoot := func(path string) {
		resolved := ResolveLoose(path)
		for _, existing := range roots {
			if existing == resolved {
				return
			}
		}
		roots = append(roots, resolved)
	}
	appendRoot(controlRepo)
	appendRoot(worktree)
	if owner, resolved := controlOwner(e, controlRepo); resolved {
		appendRoot(owner)
	}
	for _, document := range documents {
		parent := filepath.Dir(ResolveLoose(document))
		covered := false
		for _, root := range roots {
			if Contained(parent, root) {
				covered = true
				break
			}
		}
		if !covered {
			appendRoot(parent)
		}
	}
	return roots
}

func buildBuilderHandoff(planDest, specDest, agentsPath, branch, headSHA string, whitelist []string, verifyCmd, buildCmd string, readRoots []string) string {
	var roots strings.Builder
	for _, root := range readRoots {
		roots.WriteString("  - " + root + "\n")
	}
	buildLine := "none"
	if buildCmd != "" {
		buildLine = buildCmd
	}
	return "Project AGENTS.md: " + agentsPath + "\n" +
		"Branch: " + branch + "\n" +
		"target: " + branch + "\n" +
		"HEAD: " + headSHA + "\n" +
		"Never print secrets (API keys, tokens, credentials) anywhere in the report or output.\n\n" +
		"read-scope:\n" + roots.String() +
		"paths:\n" +
		"  spec: " + specDest + "\n" +
		"  plan: " + planDest + "\n" +
		"  refs: none\n" +
		"assumptions: The plan is the sole authority; the repo is at `" + branch + "` @ `" + headSHA + "`.\n" +
		"commands:\n" +
		"  test: " + verifyCmd + "\n" +
		"  build: " + buildLine + "\n" +
		"verification: owner-verifies\n" +
		"out-of-scope: Anything the plan does not name. No push, no merge, no rebase.\n\n" +
		"whitelist: " + strings.Join(whitelist, ", ") + "\n"
}

type preparedBuilderLaunch struct {
	argv        []string
	promptPath  string
	paths       RunPaths
	childEnv    []string
	selection   map[string]any
	handoffHead string
}

func prepareBuilderLaunch(e *Env, manifest map[string]any, manifestPath, controlRepo, worktree string) (preparedBuilderLaunch, error) {
	runID := strValue(manifest, "run_id")
	project := strValue(manifest, "project")
	phase := strValue(manifest, "phase")
	runtime := strValue(manifest, "runtime")
	branch := strValue(manifest, "target")
	planPath := ResolveLoose(strValue(manifest, "plan_path"))
	defect := planPathDefect(planPath, e.AllowlistRoot)
	if defect == "secret-detected" {
		return preparedBuilderLaunch{}, Refuse("secret-detected: " + planPath)
	}
	if defect != "" {
		return preparedBuilderLaunch{}, Refuse(defect)
	}
	if treatsAsManaged(manifest) {
		started := builderStartedPayload(e, runID)
		if !managedLineageAgrees(manifest, started) {
			return preparedBuilderLaunch{}, Refuse("resume-ineligible")
		}
		l, err := openRO(e.DBPath)
		if err != nil {
			return preparedBuilderLaunch{}, Refuse("resume-ineligible")
		}
		latest, latestErr := l.LatestBuilderAttempt(project, controlRepo, branch)
		_ = l.Close()
		if latestErr != nil || latest != runID {
			return preparedBuilderLaunch{}, Refuse("resume-ineligible")
		}
	}
	validatedResume := false
	if resumeStart, ok := manifest["resume_start"].(map[string]any); ok {
		expected := WorkState{
			Head:        strValue(resumeStart, "head"),
			PlanSHA256:  strValue(resumeStart, "plan_sha256"),
			Fingerprint: strValue(resumeStart, "fingerprint"),
		}
		actual, err := CaptureWorkState(e, worktree, planPath)
		if err != nil {
			return preparedBuilderLaunch{}, err
		}
		if err := requireSameWorkState(expected, actual); err != nil {
			return preparedBuilderLaunch{}, err
		}
		validatedResume = strValue(manifest, "resumes_run_id") != ""
	}
	if err := Preflight(e, PreflightArgs{
		Role: "builder", Project: project, Phase: phase, Repo: worktree, Runtime: runtime,
	}, PreflightOptions{AllowUntracked: true, AllowTrackedDirty: validatedResume, SkipHandoff: true}); err != nil {
		return preparedBuilderLaunch{}, mapPreflightRefusal(err)
	}
	paths, err := SafeRunPaths(worktree, runID)
	if err != nil {
		return preparedBuilderLaunch{}, err
	}
	if err := os.MkdirAll(paths.Scratch, 0o700); err != nil {
		return preparedBuilderLaunch{}, err
	}
	childEnv := os.Environ()
	childEnv = append(childEnv, "JAXFLOW_ONESHOT=1")
	var selection map[string]any
	if runtime == "opencode-builder" {
		childEnv, selection, err = resolveManagedLaunch(e, manifest, worktree, manifestPath, controlRepo)
		if err != nil {
			return preparedBuilderLaunch{}, err
		}
	}
	planText, readErr := os.ReadFile(planPath)
	if readErr != nil {
		return preparedBuilderLaunch{}, readErr
	}
	specDest, refusalCode := resolveHandoffSpecPath(string(planText), planPath, worktree, e.AllowlistRoot)
	if refusalCode != "" {
		return preparedBuilderLaunch{}, Refuse(refusalCode)
	}
	headProbe := e.run([]string{"git", "rev-parse", "HEAD"}, worktree)
	head := strings.TrimSpace(headProbe.Stdout)
	if headProbe.Code != 0 {
		head = "unknown"
	}
	handoffBranch := strValue(manifest, "branch")
	if handoffBranch == "" {
		handoffBranch = branch
	}
	whitelist := stringSlice(manifest["whitelist"])
	verifyCmd := strValue(manifest, "verify")
	buildCmd := strValue(manifest, "build")
	handoff := buildBuilderHandoff(planPath, specDest, filepath.Join(worktree, "AGENTS.md"),
		handoffBranch, head, whitelist, verifyCmd, buildCmd,
		builderReadRoots(e, controlRepo, worktree, []string{planPath, specDest}))
	promptText, promptErr := AssemblePrompt(e, "builder", map[string]string{
		"run_id": runID, "project": project, "role": "builder", "phase": phase,
		"report": paths.Report, "tests": paths.Tests, "scratch": paths.Scratch, "repo": worktree,
	}, handoff)
	if promptErr != nil {
		return preparedBuilderLaunch{}, promptErr
	}
	promptPath := filepath.Join(paths.Scratch, "prompt.txt")
	if err := os.WriteFile(promptPath, []byte(promptText), 0o600); err != nil {
		return preparedBuilderLaunch{}, err
	}
	modelOverride := ""
	effortOverride := ""
	if selection != nil {
		modelOverride = strValue(selection, "runtime_model")
		effortOverride = strValue(selection, "effort")
	} else {
		model := strValue(manifest, "model")
		effort := strValue(manifest, "effort")
		if model != "default" {
			modelOverride = model
		}
		if effort != "n/a" {
			effortOverride = effort
		}
	}
	argv, argvErr := runtimeArgv(runtime, "builder", worktree, promptPath, paths.ReviewerOutput,
		modelOverride, effortOverride, "", nil, nil)
	if argvErr != nil {
		return preparedBuilderLaunch{}, argvErr
	}
	return preparedBuilderLaunch{
		argv: argv, promptPath: promptPath, paths: paths, childEnv: childEnv,
		selection: selection, handoffHead: head,
	}, nil
}

func stringSlice(value any) []string {
	switch typed := value.(type) {
	case []string:
		return typed
	case []any:
		out := make([]string, 0, len(typed))
		for _, item := range typed {
			if text, ok := item.(string); ok {
				out = append(out, text)
			}
		}
		return out
	}
	return nil
}

func builderFinishPayload(e *Env, manifest map[string]any, paths RunPaths, runID, project, phase, worktree, verifyCmd, buildCmd string, child childResult) (map[string]any, string, string, Outcome, bool) {
	status, summary, reportResult := FinalizeBuilderReport(e, worktree, paths.Report, runID, project, phase)
	headSHA := ""
	head := e.run([]string{"git", "rev-parse", "--verify", "HEAD^{commit}"}, worktree)
	if head.Code == 0 && isHexSHA(strings.TrimSpace(head.Stdout)) {
		headSHA = strings.TrimSpace(head.Stdout)
	}
	verifyFrames := runVerifyCommands(e, worktree, verifyCmd, buildCmd)
	testsWritten := writeVerifyTestsFile(paths.Tests, verifyFrames, worktree)
	baseSHA := strValue(manifest, "base_sha")
	descendant := headSHA != "" && isHexSHA(baseSHA) && headSHA != baseSHA &&
		e.run([]string{"git", "merge-base", "--is-ancestor", baseSHA, headSHA}, worktree).Code == 0
	lastText := lastStreamText(child.logText)
	outcome := DeriveOutcome(Evidence{
		Role: "builder", ReportResult: reportResult, HasReportResult: reportResult != "",
		ReportSummary: summary, ContractStatus: status,
		StreamLastLine: lastNonEmptyLine(child.logText),
		ExitCode:       child.exitCode, ExitKnown: true,
		VerifyFrames: verifyFrames, TestsWritten: testsWritten,
		IsDescendant: descendant, LastStreamText: lastText, HasLastText: lastText != "",
	})
	payload := map[string]any{
		"phase": phase, "exit_code": child.exitCode, "contract_status": status,
		"report_path": paths.Report, "summary": flatBound(summary, 200),
		"head_sha": headSHA, "result": outcome.Result,
	}
	if outcome.Stage != "" {
		payload["stage"] = outcome.Stage
		payload["diagnostic"] = outcome.Diagnostic
	}
	logDiagnosis(e, payload, child.logText, child.exitCode, true, status)
	capPayloadBytes(payload, runFinishedPayloadMax)
	verifyFailedNow := false
	for _, frame := range verifyFrames {
		if frame.Result.Code != 0 {
			verifyFailedNow = true
		}
	}
	verifyContradicts := reportResult == "failure" && !verifyFailedNow && testsWritten
	return payload, summary, status, outcome, verifyContradicts
}

func runBuilderWorker(e *Env, manifest map[string]any, manifestPath string) int {
	runID := strValue(manifest, "run_id")
	project := strValue(manifest, "project")
	phase := strValue(manifest, "phase")
	controlRepo, worktree, ok := validateRunPaths(manifest, e.AllowlistRoot)
	if !ok {
		return refuseUnvalidatedBuilderRun(e, "path-outside-allowlist", manifest, manifestPath)
	}
	if identity := manifestIdentityError(manifestPath, controlRepo, runID); identity != "" {
		return refuseUnvalidatedBuilderRun(e, identity, manifest, manifestPath)
	}
	branch := strValue(manifest, "target")
	claimHeld := treatsAsManaged(manifest)
	if treatsAsManaged(manifest) {
		started := builderStartedPayload(e, runID)
		if !managedLineageAgrees(manifest, started) {
			return refuseUnvalidatedBuilderRun(e, "resume-ineligible", manifest, manifestPath)
		}
		claim, claimErr := worktreeClaimRetry(e, controlRepo, worktree)
		if claimErr != nil {
			code, _ := asRefusal(claimErr)
			if code != nil {
				return refuseUnvalidatedBuilderRun(e, code.Code, manifest, manifestPath)
			}
			return refuseUnvalidatedBuilderRun(e, "resume-ineligible", manifest, manifestPath)
		}
		defer func() { _ = claim.Close() }()
	}
	launch, err := prepareBuilderLaunch(e, manifest, manifestPath, controlRepo, worktree)
	if err != nil {
		message := err.Error()
		if refusal, isRefusal := asRefusal(err); isRefusal {
			message = refusal.Code
		}
		return refuseBuilderRun(e, message, manifest, controlRepo, worktree, branch)
	}
	if strValue(manifest, "runtime") == "opencode-builder" {
		emitLaunchRecord(e, manifest, launch.selection, worktree, controlRepo)
	}
	logPath := childLogPath(controlRepo, runID)
	signalContext := &workerSignalContext{
		e: e, manifest: manifest, role: "builder", kind: "build", outcome: "failure",
		phase: phase, runID: runID, project: project, spoolRepo: controlRepo,
		logPath: logPath, worktree: worktree, baseSHA: strValue(manifest, "base_sha"), persist: true,
		claimHeld: claimHeld,
	}
	spec := childSpec{
		argv: launch.argv, cwd: worktree, env: launch.childEnv, promptPath: launch.promptPath,
		logPath: logPath, pidPath: filepath.Join(manifestDir(controlRepo, runID), "child.pid"),
		signalContext: signalContext,
	}
	child := runChild(e, spec)
	switch child.status {
	case "missing-cli":
		return refuseBuilderRun(e, "missing-cli: "+launch.argv[0], manifest, controlRepo, worktree, branch)
	case "terminated":
		return 0
	case "pid-failed":
		return refuseBuilderRun(e, "child.pid publication failed", manifest, controlRepo, worktree, branch)
	case "log-failed", "start-failed", "prompt-failed", "pipe-failed", "report-open-failed":
		return refuseBuilderRun(e, child.status, manifest, controlRepo, worktree, branch)
	}
	payload, summary, status, outcome, verifyContradicts := builderFinishPayload(e, manifest, launch.paths,
		runID, project, phase, worktree, strValue(manifest, "verify"), strValue(manifest, "build"), child)
	event := map[string]any{
		"run_id": runID, "project": project, "role": "builder", "type": "run-finished",
		"source": "deterministic", "emitter": "wrapper", "payload": payload,
	}
	persistResumeCheckpoint(e, manifest, controlRepo, worktree, payload)
	captureCheckpointBestEffort(e, manifest, controlRepo, worktree, claimHeld)
	delivered := deliverTerminalEvent(e, controlRepo, runID, event)
	manifest["worker_summary"] = summary
	manifest["worker_contract_status"] = status
	manifest["worker_outcome"] = strValue(payload, "result")
	resultText := strValue(payload, "result")
	if verifyContradicts {
		resultText += " (jaxflow verify passed — read the evidence)"
	}
	var stagePtr, diagPtr *string
	if outcome.Stage != "" {
		stage := outcome.Stage
		diagnostic := outcome.Diagnostic
		stagePtr, diagPtr = &stage, &diagnostic
	}
	reportPath := launch.paths.Report
	sendCallback(e, manifest, "build", resultText, &reportPath, stagePtr, diagPtr, status, !delivered)
	return 0
}
