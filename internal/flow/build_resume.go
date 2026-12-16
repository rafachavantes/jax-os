package flow

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

var resumeOutcomeSet = map[string]bool{"failure": true, "blocked": true}

func resumeRows(e *Env, dbPath, resumeID string) (map[string]any, map[string]any, error) {
	l, err := openRO(dbPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return nil, nil, refusal
		}
		return nil, nil, Refuse("resume-ineligible")
	}
	defer func() { _ = l.Close() }()
	started, finished, _, err := l.BuilderRunRows(resumeID)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return nil, nil, refusal
		}
	}
	if err != nil || started == nil || finished == nil {
		return nil, nil, Refuse("resume-ineligible")
	}
	return started, finished, nil
}

func readPriorManifest(path string) (map[string]any, error) {
	fd, ok := noFollowOpenInside(path, filepath.Dir(path))
	if !ok {
		return nil, Refuse("resume-ineligible")
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	info, err := file.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0o022 != 0 {
		return nil, Refuse("resume-ineligible")
	}
	data, err := readManifestNoFollow(path)
	if err != nil {
		return nil, Refuse("resume-ineligible")
	}
	return data, nil
}

func resumeCheckpointLoaded(repo, resumeID, project string, started, finished map[string]any) (map[string]any, map[string]any, string, map[string]any, *ResumeCheckpoint, error) {
	priorPath := filepath.Join(manifestDir(repo, resumeID), "manifest.json")
	prior, err := readPriorManifest(priorPath)
	if err != nil {
		return nil, nil, "", nil, nil, Refuse("resume-ineligible")
	}
	checkpoint, err := readCheckpoint(checkpointPath(repo, resumeID))
	if err != nil {
		return nil, nil, "", nil, nil, Refuse("resume-ineligible")
	}
	startedProfile := strValue(started, "requested_profile")
	priorProfile := strValue(prior, "requested_profile")
	if strValue(started, "runtime") != "opencode-builder" || strValue(started, "kind") != "build" ||
		strValue(prior, "runtime") != "opencode-builder" || strValue(prior, "kind") != "build" ||
		strValue(prior, "role") != "builder" || strValue(prior, "run_id") != resumeID ||
		(startedProfile != "default" && startedProfile != "fallback") ||
		(priorProfile != "default" && priorProfile != "fallback") || priorProfile != startedProfile ||
		!resumeOutcomeSet[strValue(finished, "result")] ||
		checkpoint.RunID != resumeID || !resumeOutcomeSet[checkpoint.Outcome] {
		return nil, nil, "", nil, nil, Refuse("resume-ineligible")
	}
	return started, finished, priorPath, prior, checkpoint, nil
}

func resumeLocate(repo, project, allowlistRoot string, started map[string]any, prior map[string]any, checkpoint *ResumeCheckpoint) (string, string, error) {
	for _, recorded := range []string{strValue(started, "repo"), strValue(prior, "repo"), checkpoint.Repo} {
		if recorded == "" || ResolveLoose(recorded) != repo {
			return "", "", Refuse("resume-ineligible")
		}
	}
	branch := strValue(prior, "branch")
	if branch == "" {
		branch = strValue(prior, "target")
	}
	if branch == "" || strValue(started, "target") != branch || checkpoint.Branch != branch {
		return "", "", Refuse("resume-ineligible")
	}
	priorWorktree := strValue(prior, "worktree")
	if priorWorktree == "" || checkpoint.Worktree == "" {
		return "", "", Refuse("resume-ineligible")
	}
	worktree := ResolveLoose(priorWorktree)
	if ResolveLoose(checkpoint.Worktree) != worktree {
		return "", "", Refuse("resume-ineligible")
	}
	expected := branchWorktreePath(allowlistRoot, project, branch, true)
	info, err := os.Stat(worktree)
	if worktree != expected || !Contained(worktree, allowlistRoot) || err != nil || !info.IsDir() {
		return "", "", Refuse("resume-ineligible")
	}
	return branch, worktree, nil
}

func resumePlan(e *Env, prior map[string]any) ([]string, string, string, string, error) {
	var whitelist []string
	switch raw := prior["whitelist"].(type) {
	case []any:
		for _, item := range raw {
			value, ok := item.(string)
			if !ok || value == "" {
				return nil, "", "", "", Refuse("resume-ineligible")
			}
			whitelist = append(whitelist, value)
		}
	case []string:
		whitelist = append(whitelist, raw...)
	}
	verify := strValue(prior, "verify")
	phase := strValue(prior, "phase")
	if len(whitelist) == 0 || verify == "" || phase == "" {
		return nil, "", "", "", Refuse("resume-ineligible")
	}
	planPath, err := canonicalizeTarget(strValue(prior, "plan_path"), e.AllowlistRoot)
	if err != nil {
		return nil, "", "", "", Refuse("resume-ineligible")
	}
	if planPathDefect(planPath, e.AllowlistRoot) != "" {
		return nil, "", "", "", Refuse("resume-ineligible")
	}
	return whitelist, verify, phase, planPath, nil
}

func resumeProfileName(args BuildArgs, prior map[string]any) string {
	profileName := strValue(prior, "requested_profile")
	if args.Fallback {
		profileName = "fallback"
	}
	return profileName
}

func resumeProfile(e *Env, args BuildArgs, prior map[string]any) (string, string, string, error) {
	settings, err := e.ReadSettings()
	if err != nil || !settings.Integrations.Agents.Opencode {
		return "", "", "", Refuse("agent-disabled: opencode", "hint: turn OpenCode on in /settings -> General")
	}
	saved, readErr := agentsettings.ReadSettings(filepath.Join(e.JaxosHome, "agent-settings.json"))
	if readErr != nil {
		return "", "", "", Refuse("agent-settings-permissions")
	}
	if saved == nil {
		return "", "", "", Refuse("agent-settings-uninitialized")
	}
	profileName := resumeProfileName(args, prior)
	if profileName != "default" && profileName != "fallback" {
		return "", "", "", Refuse("resume-ineligible")
	}
	profile := saved.Builders.Default
	if profileName == "fallback" {
		profile = saved.Builders.Fallback
	}
	model := strings.TrimSuffix(profile.Connection, "/") + "/" + profile.Model
	effort := "n/a"
	if profile.Effort != nil {
		effort = *profile.Effort
	}
	if model == "/" || !validReviewerModel(model) || core.UTF16Len(model) > HubCaps["model"] {
		return "", "", "", Refuse("model-invalid")
	}
	if effort == "" || core.UTF16Len(effort) > HubCaps["effort"] {
		return "", "", "", Refuse("effort-invalid")
	}
	return "opencode-builder", model, effort, nil
}

func resumeRecheck(repo, worktree, branch, resumeID, priorPath string, startedNow, finishedNow map[string]any) (map[string]any, *ResumeCheckpoint, map[string]any, string, string, error) {
	prior, err := readPriorManifest(priorPath)
	if err != nil {
		return nil, nil, nil, "", "", Refuse("resume-ineligible")
	}
	checkpoint, err := readCheckpoint(checkpointPath(repo, resumeID))
	if err != nil {
		return nil, nil, nil, "", "", Refuse("resume-ineligible")
	}
	for _, recorded := range []string{strValue(prior, "repo"), strValue(startedNow, "repo"), checkpoint.Repo} {
		if ResolveLoose(recorded) != repo {
			return nil, nil, nil, "", "", Refuse("resume-ineligible")
		}
	}
	if ResolveLoose(strValue(prior, "worktree")) != worktree || ResolveLoose(checkpoint.Worktree) != worktree {
		return nil, nil, nil, "", "", Refuse("resume-ineligible")
	}
	baseSHA := strValue(prior, "base_sha")
	rootBuildRunID := strValue(prior, "root_build_run_id")
	priorBranch := strValue(prior, "branch")
	if priorBranch == "" {
		priorBranch = strValue(prior, "target")
	}
	priorProfile := strValue(prior, "requested_profile")
	startedProfile := strValue(startedNow, "requested_profile")
	if strValue(prior, "run_id") != resumeID ||
		!resumeOutcomeSet[strValue(finishedNow, "result")] ||
		checkpoint.RunID != resumeID || !resumeOutcomeSet[checkpoint.Outcome] ||
		checkpoint.Outcome != strValue(finishedNow, "result") ||
		checkpoint.Branch != branch || priorBranch != branch ||
		!isHexSHA(baseSHA) || checkpoint.Base != baseSHA ||
		checkpoint.RootBuildRunID != rootBuildRunID || strValue(startedNow, "root_build_run_id") != rootBuildRunID ||
		(startedProfile != "default" && startedProfile != "fallback") ||
		(priorProfile != "default" && priorProfile != "fallback") || priorProfile != startedProfile {
		return nil, nil, nil, "", "", Refuse("resume-ineligible")
	}
	return prior, checkpoint, startedNow, baseSHA, rootBuildRunID, nil
}

var branchRefPrefix = "refs/heads/"

func gitCommonDir(e *Env, path string) (string, bool) {
	probe := e.run([]string{"git", "rev-parse", "--git-common-dir"}, path)
	raw := strings.TrimSpace(probe.Stdout)
	if probe.Code != 0 || raw == "" {
		return "", false
	}
	found := raw
	if !filepath.IsAbs(found) {
		found = filepath.Join(path, found)
	}
	return ResolveLoose(found), true
}

func registeredWorktree(e *Env, repo, worktree, branch string) bool {
	listed := e.run([]string{"git", "worktree", "list", "--porcelain"}, repo)
	if listed.Code != 0 {
		return false
	}
	current := ""
	for _, line := range strings.Split(listed.Stdout, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			current = strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
			continue
		}
		if strings.HasPrefix(line, "branch ") && current != "" {
			ref := strings.TrimSpace(strings.TrimPrefix(line, "branch "))
			if ref == branchRefPrefix+branch && ResolveLoose(current) == worktree {
				return true
			}
		}
	}
	return false
}

func resumeGitChecks(e *Env, repo, worktree, branch, resumeID, latest string, startedPayload map[string]any, baseSHA, planPath string, checkpoint *ResumeCheckpoint) error {
	if latest != resumeID {
		return Refuse("resume-ineligible", "hint: latest attempt is "+latest)
	}
	if priorSession := strValue(startedPayload, "session"); priorSession != "" {
		if e.run([]string{"tmux", "has-session", "-t", priorSession}, "").Code == 0 {
			return Refuse("resume-ineligible")
		}
	}
	commonRepo, repoOK := gitCommonDir(e, repo)
	commonWorktree, worktreeOK := gitCommonDir(e, worktree)
	if !repoOK || !worktreeOK || commonRepo != commonWorktree {
		return Refuse("resume-ineligible")
	}
	if !registeredWorktree(e, repo, worktree, branch) {
		return Refuse("resume-ineligible")
	}
	attached := e.run([]string{"git", "rev-parse", "--abbrev-ref", "HEAD"}, worktree)
	if attached.Code != 0 || strings.TrimSpace(attached.Stdout) != branch {
		return Refuse("resume-ineligible")
	}
	if e.run([]string{"git", "merge-base", "--is-ancestor", baseSHA, "HEAD"}, worktree).Code != 0 {
		return Refuse("resume-ineligible")
	}
	actual, err := CaptureWorkState(e, worktree, planPath)
	if err != nil {
		return Refuse("resume-ineligible")
	}
	if err := requireSameWorkState(checkpoint.WorkState, actual); err != nil {
		return err
	}
	if checkpoint.PlanRevision != actual.PlanSHA256 {
		return Refuse("resume-state-changed")
	}
	return nil
}

func dispatchResumeBuild(e *Env, args BuildArgs, repo, project, caller, callerSession string) (string, error) {
	resumeID := args.Resume
	dbPath := e.DBPath
	started, finished, err := resumeRows(e, dbPath, resumeID)
	if err != nil {
		return "", err
	}
	_, _, _, prior, checkpoint, err := resumeCheckpointLoaded(repo, resumeID, project, started, finished)
	if err != nil {
		return "", err
	}
	// started is the run-started payload in the Python implementation.
	startedPayload := started
	branch, worktree, err := resumeLocate(repo, project, e.AllowlistRoot, startedPayload, prior, checkpoint)
	if err != nil {
		return "", err
	}
	_, _, _, planPath, err := resumePlan(e, prior)
	if err != nil {
		return "", err
	}
	planText, readErr := os.ReadFile(planPath)
	if readErr != nil {
		return "", Refuse("resume-ineligible")
	}
	if defects := validatePlanStructure(e, string(planText), planPath); len(defects) > 0 {
		return "", Refuse("resume-ineligible")
	}
	runtime, model, effort, err := resumeProfile(e, args, prior)
	if err != nil {
		return "", err
	}
	claim, err := worktreeClaim(repo, worktree)
	if err != nil {
		code, _ := configedit.CodeOf(err)
		return "", Refuse(code)
	}
	defer func() { _ = claim.Close() }()

	l, err := openRO(dbPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", Refuse("resume-ineligible")
	}
	startedNow, finishedNow, _, rowsErr := l.BuilderRunRows(resumeID)
	latest, latestErr := l.LatestBuilderAttempt(project, repo, branch)
	_ = l.Close()
	if rowsErr != nil {
		if refusal, ok := asRefusal(rowsErr); ok {
			return "", refusal
		}
	}
	if rowsErr != nil || latestErr != nil || startedNow == nil || finishedNow == nil {
		return "", Refuse("resume-ineligible")
	}
	prior, checkpoint, startedPayload, baseSHA, rootBuildRunID, err := resumeRecheck(repo, worktree, branch, resumeID,
		filepath.Join(manifestDir(repo, resumeID), "manifest.json"), startedNow, finishedNow)
	if err != nil {
		return "", err
	}
	whitelist, verify, phase, planPath, err := resumePlan(e, prior)
	if err != nil {
		return "", err
	}
	profileName := resumeProfileName(args, prior)
	if err := resumeGitChecks(e, repo, worktree, branch, resumeID, latest, startedPayload, baseSHA, planPath, checkpoint); err != nil {
		return "", err
	}
	if err := Preflight(e, PreflightArgs{
		Role: "builder", Project: project, Phase: phase, Repo: worktree, Runtime: runtime,
	}, PreflightOptions{AllowUntracked: true, AllowTrackedDirty: true, RequireFeatBranch: false, SkipHandoff: true}); err != nil {
		return "", mapPreflightRefusal(err)
	}
	runID, session, _, err := AllocRun(e, project, "build", worktree)
	if err != nil {
		return "", mapPreflightRefusal(err)
	}
	preRef, preSHA, err := captureCheckpoint(e, checkpointCaptureOpts{
		ControlRepo: repo, Worktree: worktree, RootRunID: rootBuildRunID, RunID: runID,
		Branch: branch, BaseSHA: baseSHA, Stage: "pre", ClaimHeld: true,
	})
	if err != nil {
		return "", err
	}
	callerPane := e.get("TMUX_PANE")
	manifest := buildManifestBase(args, project, phase, repo, worktree, branch, baseSHA,
		caller, callerSession, model, effort, runtime, runID, session, whitelist, verify, planPath, e)
	manifest["requested_profile"] = profileName
	manifest["root_build_run_id"] = rootBuildRunID
	manifest["resumes_run_id"] = resumeID
	manifest["reservation_owned"] = false
	manifest["resume_start"] = map[string]any{
		"head": checkpoint.WorkState.Head, "plan_sha256": checkpoint.WorkState.PlanSHA256,
		"fingerprint": checkpoint.WorkState.Fingerprint,
	}
	if buildCmd := strValue(prior, "build"); buildCmd != "" {
		manifest["build"] = buildCmd
	}
	startedOut := buildStartedBase(phase, runtime, branch, caller, callerSession, model, effort, session, repo, verify)
	if callerPane != "" {
		startedOut["caller_pane"] = callerPane
	}
	startedOut["requested_profile"] = profileName
	startedOut["root_build_run_id"] = rootBuildRunID
	startedOut["resumes_run_id"] = resumeID
	if buildCmd := strValue(prior, "build"); buildCmd != "" {
		startedOut["build"] = buildCmd
	}
	dispatched, dispatchErr := dispatchRun(e, dispatchParams{
		Repo: repo, Project: project, Phase: phase, Kind: "build", Role: "builder",
		RunID: runID, Session: session, Manifest: manifest,
		ManifestDir: manifestDir(repo, runID), StartedPayload: startedOut,
		BeforeLaunch: func() error {
			// Fix 1: release the worktree claim BEFORE tmux starts the worker.
			return claim.Close()
		},
	})
	if dispatchErr != nil {
		pruneCheckpointRef(e, repo, preRef, preSHA)
		return "", dispatchErr
	}
	return dispatched, nil
}
