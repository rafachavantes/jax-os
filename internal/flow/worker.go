package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// RunWorker is the internal `--run-worker <abs_manifest_path>` entrypoint.
func RunWorker(e *Env, manifestPath string) int {
	if !filepath.IsAbs(manifestPath) {
		e.printErr("run-worker requires one absolute manifest path\n")
		return REFUSED
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		e.printErr("run-worker requires one absolute manifest path\n")
		return REFUSED
	}
	var manifest map[string]any
	if err := json.Unmarshal(raw, &manifest); err != nil || manifest == nil {
		e.printErr("manifest invalid\n")
		return REFUSED
	}
	var code int
	switch {
	case strValue(manifest, "role") == "builder":
		code = runBuilderWorker(e, manifest, manifestPath)
	case strValue(manifest, "kind") == "diff":
		code = runDiffReviewerWorker(e, manifest, manifestPath)
	default:
		return runDocReviewerWorker(e, manifest, manifestPath)
	}
	updateStatusFromManifest(e, manifest)
	return code
}

func reviewReadRoots(e *Env, reviewRepo, controlBase string, documents []string) []string {
	var roots []string
	control := controlBase
	if owner, resolved := controlOwner(e, controlBase); resolved {
		control = owner
	}
	reviewResolved := ResolveLoose(reviewRepo)
	if ResolveLoose(control) != reviewResolved {
		roots = append(roots, ResolveLoose(control))
	}
	granted := append([]string{reviewResolved}, roots...)
	covered := func(path string) bool {
		for _, owner := range granted {
			if Contained(path, owner) {
				return true
			}
		}
		return false
	}
	for _, document := range documents {
		resolved := ResolveLoose(document)
		if covered(resolved) {
			continue
		}
		if related := relatedWorktreeFor(e, resolved, control); related != "" {
			granted = append(granted, related)
			roots = append(roots, related)
			continue
		}
		parent := filepath.Dir(resolved)
		if covered(parent) {
			continue
		}
		granted = append(granted, parent)
		roots = append(roots, parent)
	}
	return roots
}

func relatedWorktreeFor(e *Env, document, control string) string {
	listed := e.run([]string{"git", "worktree", "list", "--porcelain"}, control)
	if listed.Code != 0 {
		return ""
	}
	controlResolved := ResolveLoose(control)
	for _, line := range strings.Split(listed.Stdout, "\n") {
		if !strings.HasPrefix(line, "worktree ") {
			continue
		}
		candidate := ResolveLoose(strings.TrimSpace(strings.TrimPrefix(line, "worktree ")))
		if candidate != controlResolved && Contained(document, candidate) {
			return candidate
		}
	}
	return ""
}

func docReviewerStdio(runtime, outputPath string) (string, bool) {
	if runtime == "claude" || runtime == "agy" {
		return outputPath, true
	}
	return "", false
}

func runDocReviewerWorker(e *Env, manifest map[string]any, manifestPath string) int {
	repo := ResolveLoose(strValue(manifest, "repo"))
	if repo == "" || !Contained(repo, e.AllowlistRoot) {
		e.printErr("path-outside-allowlist\n")
		return REFUSED
	}
	runID := strValue(manifest, "run_id")
	if !core.RunIDRe.MatchString(runID) {
		e.printErr("path-outside-allowlist\n")
		return REFUSED
	}
	target := ResolveLoose(strValue(manifest, "target"))
	if !Contained(target, e.AllowlistRoot) {
		e.printErr("path-outside-allowlist\n")
		return REFUSED
	}
	if IsSecretPath(target) {
		e.printErr("secret-detected: %s\n", target)
		return REFUSED
	}
	paths, err := SafeRunPaths(repo, runID)
	if err != nil {
		e.printErr("run path collision\n")
		return REFUSED
	}
	if err := os.MkdirAll(paths.Scratch, 0o700); err != nil {
		e.printErr("path-outside-allowlist\n")
		return REFUSED
	}
	framing := "Document under review: " + target + "\n" +
		"Review kind: " + strValue(manifest, "kind") + " — this is a document review. " +
		"Read the named document and required evidence from disk before reviewing. " +
		"The document is the only object under review: it is both the " +
		"evidence-of-should and evidence-of-is. There is no diff range and no " +
		"separate spec/plan; write the document path in place of the reviewed range.\n"
	targetText, readErr := os.ReadFile(target)
	if readErr != nil {
		e.printErr("path-outside-allowlist\n")
		return REFUSED
	}
	gateRequired := false
	lines := strings.Split(string(targetText), "\n")
	if len(lines) > 10 {
		lines = lines[:10]
	}
	for _, line := range lines {
		lower := strings.ToLower(strings.TrimSpace(line))
		if strings.HasPrefix(lower, "owner gate: required") || strings.HasPrefix(lower, "rafa gate: required") {
			gateRequired = true
			break
		}
	}
	manifest["spec_gate_required"] = gateRequired
	handoff := framing
	if mode := strValue(manifest, "threat_model"); mode != "" {
		handoff += "\n\n" + threatModelLines[mode] + "\n"
	}
	if focus := strValue(manifest, "focus"); focus != "" {
		handoff += "\n\n--focus: " + focus + "\n"
	}
	handoff += "\n\nTest-output evidence: " + paths.Tests + " (doc review — no commands were required).\n"
	promptText, promptErr := AssemblePrompt(e, "reviewer", map[string]string{
		"run_id": runID, "project": strValue(manifest, "project"), "role": "reviewer",
		"phase": strValue(manifest, "phase"), "report": paths.Report, "tests": paths.Tests,
		"scratch": paths.Scratch, "repo": repo,
	}, handoff)
	if promptErr != nil {
		e.printErr("contract-unreadable\n")
		return REFUSED
	}
	promptPath := filepath.Join(paths.Scratch, "prompt.txt")
	if err := os.WriteFile(promptPath, []byte(ReviewerPromptPreamble+promptText), 0o600); err != nil {
		e.printErr("prompt-write-failed\n")
		return REFUSED
	}
	runtime := strValue(manifest, "runtime")
	extraRoots := reviewReadRoots(e, repo, repo, []string{target})
	model := strValue(manifest, "model")
	effort := strValue(manifest, "effort")
	var argv []string
	childEnv := os.Environ()
	if runtime == "agy" {
		preparedArgv, env, cleanup, prepErr := prepareAgyReviewer(e, paths.Scratch, repo, model, effort, extraRoots, nil)
		if prepErr != nil {
			e.printErr("%s\n", prepErr.Error())
			return REFUSED
		}
		defer cleanup()
		argv = preparedArgv
		childEnv = env
	} else {
		var argvErr error
		argv, argvErr = runtimeArgv(runtime, "reviewer", repo, promptPath, paths.ReviewerOutput,
			model, effort, "", extraRoots, nil)
		if argvErr != nil {
			e.printErr("%s\n", argvErr.Error())
			return REFUSED
		}
	}
	stdoutFile, drainStderr := docReviewerStdio(runtime, paths.ReviewerOutput)
	logPath := childLogPath(repo, runID)
	signalContext := &workerSignalContext{
		e: e, manifest: manifest, role: "reviewer", kind: strValue(manifest, "kind"),
		outcome: "no verdict", phase: strValue(manifest, "phase"), runID: runID,
		project: strValue(manifest, "project"), spoolRepo: repo, logPath: logPath,
	}
	child := runChild(e, childSpec{
		argv: argv, cwd: "/tmp", env: childEnv, promptPath: promptPath,
		logPath: logPath, pidPath: filepath.Join(manifestDir(repo, runID), "child.pid"),
		stdoutFile: stdoutFile, drainStderr: drainStderr, signalContext: signalContext,
	})
	switch child.status {
	case "missing-cli":
		return refuseDiffRun(e, "missing-cli: "+argv[0], manifest, manifestPath)
	case "terminated":
		return 0
	case "ok":
	default:
		return refuseDiffRun(e, child.status, manifest, manifestPath)
	}
	return finishReviewerWorker(e, manifest, repo, paths, runID, strValue(manifest, "project"),
		strValue(manifest, "phase"), strValue(manifest, "kind"), child, true)
}

func buildDiffHandoff(e *Env, manifest map[string]any, repo, specPath, planPath, testsPath, baseSHA, headSHA string) string {
	correction := ""
	priorReviewLine := ""
	if sinceRunID := strValue(manifest, "since_review_run_id"); sinceRunID != "" {
		if priorReport, ok := SafeRunSubpath(repo, "reports", sinceRunID, ".md"); ok {
			verdict := strValue(manifest, "since_verdict")
			if verdict == "" {
				verdict = "unknown"
			}
			correction = "Correction review of " + sinceRunID + " (verdict " + verdict + ")\n"
			priorReviewLine = "  prior-review: " + priorReport + "\n"
		}
	}
	handoff := correction +
		"diff: " + baseSHA + ".." + headSHA + "\n" +
		"paths:\n" +
		"  spec: " + specPath + "\n" +
		"  plan: " + planPath + "\n" +
		"  test-output: " + testsPath + "\n" +
		priorReviewLine +
		"\n" +
		"The diff under review is NOT embedded in this prompt. Produce it yourself: run " +
		"`git diff " + baseSHA + ".." + headSHA + "` in your working directory (the worktree). For a " +
		"large change start with `git diff --stat " + baseSHA + ".." + headSHA + "`, then one file at " +
		"a time with `git diff " + baseSHA + ".." + headSHA + " -- <path>`. Only these three command " +
		"shapes are allowed; the output is the evidence-of-is the reviewer contract names.\n"
	if mode := strValue(manifest, "threat_model"); mode != "" {
		handoff += "\n" + threatModelLines[mode] + "\n"
	}
	if focus := strValue(manifest, "focus"); focus != "" {
		handoff += "\n--focus: " + focus + "\n"
	}
	return handoff
}

func validateDiffWorkerInputs(e *Env, manifest map[string]any, worktree, builderRunID, baseSHA, headSHA string) (string, string, string, string, error) {
	if !core.RunIDRe.MatchString(builderRunID) {
		return "path-outside-allowlist", "", "", "", nil
	}
	testsPath := filepath.Join(worktree, ".local", "reports", builderRunID+".tests.txt")
	if manifestTests := strValue(manifest, "tests_path"); manifestTests != "" && ResolveLoose(manifestTests) != ResolveLoose(testsPath) {
		return "path-outside-allowlist", "", "", "", nil
	}
	planPath := ResolveLoose(strValue(manifest, "plan_path"))
	defect := planPathDefect(planPath, e.AllowlistRoot)
	if defect == "secret-detected" {
		return "secret-detected: " + planPath, "", "", "", nil
	}
	if defect != "" {
		return defect, "", "", "", nil
	}
	specPath := ResolveLoose(strValue(manifest, "spec_path"))
	legacyCopyOK := specPath != "" && !IsSecretPath(specPath) && Contained(specPath, worktree)
	if legacyCopyOK {
		if info, err := os.Stat(specPath); err != nil || !info.Mode().IsRegular() {
			legacyCopyOK = false
		}
	}
	if !legacyCopyOK {
		planText, readErr := os.ReadFile(planPath)
		if readErr != nil {
			return "unknown-run", "", "", "", nil
		}
		derived, refusalCode := resolveHandoffSpecPath(string(planText), planPath, worktree, e.AllowlistRoot)
		if refusalCode != "" {
			return refusalCode, "", "", "", nil
		}
		if specPath != derived {
			return "path-outside-allowlist", "", "", "", nil
		}
		specPath = derived
	}
	if err := checkDiffSecrets(e, worktree, baseSHA, headSHA); err != nil {
		return "", "", "", "", err
	}
	return "", testsPath, planPath, specPath, nil
}

func runDiffReviewerWorker(e *Env, manifest map[string]any, manifestPath string) int {
	runID := strValue(manifest, "run_id")
	controlRepo, worktree, ok := validateRunPaths(manifest, e.AllowlistRoot)
	if !ok {
		return refuseDiffRun(e, "path-outside-allowlist", manifest, manifestPath)
	}
	builderRunID := strValue(manifest, "builder_run_id")
	baseSHA := strValue(manifest, "base_sha")
	headSHA := strValue(manifest, "head_sha")
	message, testsPath, planPath, specPath, err := validateDiffWorkerInputs(e, manifest, worktree, builderRunID, baseSHA, headSHA)
	if err != nil {
		if refusal, isRefusal := asRefusal(err); isRefusal {
			refusalMessage := refusal.Code
			if refusal.Hint != "" {
				refusalMessage += "\n" + refusal.Hint
			}
			return refuseDiffRun(e, refusalMessage, manifest, manifestPath)
		}
		return refuseDiffRun(e, err.Error(), manifest, manifestPath)
	}
	if message != "" {
		return refuseDiffRun(e, message, manifest, manifestPath)
	}
	paths, pathErr := SafeRunPaths(controlRepo, runID)
	if pathErr != nil {
		return refuseDiffRun(e, "run path collision", manifest, manifestPath)
	}
	if err := os.MkdirAll(paths.Scratch, 0o700); err != nil {
		return refuseDiffRun(e, "path-outside-allowlist", manifest, manifestPath)
	}
	handoff := buildDiffHandoff(e, manifest, controlRepo, specPath, planPath, testsPath, baseSHA, headSHA)
	promptText, promptErr := AssemblePrompt(e, "reviewer", map[string]string{
		"run_id": runID, "project": strValue(manifest, "project"), "role": "reviewer",
		"phase": strValue(manifest, "phase"), "report": paths.Report, "tests": paths.Tests,
		"scratch": paths.Scratch, "repo": controlRepo,
	}, handoff)
	if promptErr != nil {
		return refuseDiffRun(e, "contract-unreadable", manifest, manifestPath)
	}
	promptPath := filepath.Join(paths.Scratch, "prompt.txt")
	if err := os.WriteFile(promptPath, []byte(ReviewerPromptPreamble+promptText), 0o600); err != nil {
		return refuseDiffRun(e, "prompt-write-failed", manifest, manifestPath)
	}
	runtime := strValue(manifest, "runtime")
	extraRoots := reviewReadRoots(e, worktree, controlRepo, []string{planPath, specPath})
	model := strValue(manifest, "model")
	effort := strValue(manifest, "effort")
	var argv []string
	childEnv := os.Environ()
	if runtime == "agy" {
		preparedArgv, env, cleanup, prepErr := prepareAgyReviewer(e, paths.Scratch, worktree, model, effort, extraRoots, []string{baseSHA, headSHA})
		if prepErr != nil {
			return refuseDiffRun(e, prepErr.Error(), manifest, manifestPath)
		}
		defer cleanup()
		argv = preparedArgv
		childEnv = env
	} else {
		var argvErr error
		argv, argvErr = runtimeArgv(runtime, "reviewer", worktree, promptPath, paths.ReviewerOutput,
			model, effort, worktree, extraRoots, []string{baseSHA, headSHA})
		if argvErr != nil {
			return refuseDiffRun(e, argvErr.Error(), manifest, manifestPath)
		}
	}
	stdoutFile, drainStderr := docReviewerStdio(runtime, paths.ReviewerOutput)
	signalContext := &workerSignalContext{
		e: e, manifest: manifest, role: "reviewer", kind: "diff",
		outcome: "no verdict", phase: strValue(manifest, "phase"), runID: runID,
		project: strValue(manifest, "project"), spoolRepo: controlRepo,
		logPath: childLogPath(controlRepo, runID),
	}
	child := runChild(e, childSpec{
		argv: argv, cwd: worktree, env: childEnv, promptPath: promptPath,
		logPath: childLogPath(controlRepo, runID), pidPath: filepath.Join(manifestDir(controlRepo, runID), "child.pid"),
		stdoutFile: stdoutFile, drainStderr: drainStderr, signalContext: signalContext,
	})
	switch child.status {
	case "missing-cli":
		return refuseDiffRun(e, "missing-cli: "+argv[0], manifest, manifestPath)
	case "terminated":
		return 0
	case "ok":
	default:
		return refuseDiffRun(e, child.status, manifest, manifestPath)
	}
	return finishReviewerWorker(e, manifest, controlRepo, paths, runID, strValue(manifest, "project"),
		strValue(manifest, "phase"), "diff", child, false)
}
