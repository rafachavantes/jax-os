package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

func loadFinishedBuild(e *Env, dbPath, builderRunID string) (string, map[string]any, map[string]any, error) {
	l, err := openRO(dbPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", nil, nil, refusal
		}
		return "", nil, nil, Refuse("unknown-run")
	}
	defer func() { _ = l.Close() }()
	started, finished, project, err := l.BuilderRunRows(builderRunID)
	if err != nil {
		return "", nil, nil, Refuse("unknown-run")
	}
	if started == nil {
		role, payload, found, _ := l.AnyStartedRow(builderRunID)
		if !found {
			return "", nil, nil, Refuse("unknown-run", "hint: no run-started row for "+builderRunID)
		}
		if role == "reviewer" {
			return "", nil, nil, Refuse("unknown-run", "hint: run "+builderRunID+" is a reviewer run, not a build")
		}
		kind := strValue(payload, "kind")
		if kind == "" {
			kind = "unknown"
		}
		return "", nil, nil, Refuse("unknown-run", "hint: run "+builderRunID+" is a "+kind+" run, not a build")
	}
	if strValue(started, "kind") != "build" {
		kind := strValue(started, "kind")
		if kind == "" {
			kind = "unknown"
		}
		return "", nil, nil, Refuse("unknown-run", "hint: run "+builderRunID+" is a "+kind+" run, not a build")
	}
	if finished == nil {
		return "", nil, nil, Refuse("unknown-run", "hint: build "+builderRunID+" has not finished yet")
	}
	if strValue(finished, "head_sha") == "" {
		return "", nil, nil, Refuse("unknown-run", "hint: build "+builderRunID+" finished without a head_sha")
	}
	return project, started, finished, nil
}

func loadBuildInputs(e *Env, repo, builderRunID, worktree string) (map[string]any, string, string, error) {
	manifestPath := filepath.Join(manifestDir(repo, builderRunID), "manifest.json")
	unusable := func() error {
		return Refuse("unknown-run", "hint: build manifest for "+builderRunID+" missing or invalid: "+manifestPath)
	}
	builderManifest, err := readManifestNoFollow(manifestPath)
	if err != nil {
		return nil, "", "", unusable()
	}
	planPath := strValue(builderManifest, "plan_path")
	if planPath != "" {
		planPath = ResolveLoose(planPath)
	}
	if planPathDefect(planPath, e.AllowlistRoot) != "" {
		return nil, "", "", unusable()
	}
	planText, readErr := os.ReadFile(planPath)
	if readErr != nil {
		return nil, "", "", unusable()
	}
	specDest, refusalCode := resolveHandoffSpecPath(string(planText), planPath, worktree, e.AllowlistRoot)
	if refusalCode != "" {
		return nil, "", "", Refuse(refusalCode)
	}
	return builderManifest, planPath, specDest, nil
}

func evidencePath(worktree, builderRunID string) (string, error) {
	testsPath := filepath.Join(worktree, ".local", "reports", builderRunID+".tests.txt")
	if err := os.MkdirAll(filepath.Dir(testsPath), 0o700); err != nil {
		return "", Refuse("path-outside-allowlist", "hint: evidence directory unreadable")
	}
	info, err := os.Lstat(testsPath)
	if err == nil && (info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular()) {
		return "", Refuse("path-outside-allowlist", "hint: evidence path is a symlink or not a regular file: "+testsPath)
	}
	return testsPath, nil
}

func logReviewRefusal(e *Env, repo, reason, target, phase, builderRunID, priorReviewRunID string) {
	line, _ := json.Marshal(map[string]any{
		"ts": ISO8601(e.now()), "verb": "review", "kind": "diff", "reason": reason,
		"target": target, "phase": phase, "builder_run_id": builderRunID,
		"prior_review_run_id": priorReviewRunID,
	})
	path := filepath.Join(repo, ".local", "runs", "refusals.jsonl")
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0o644)
	if err != nil {
		return
	}
	defer func() { _ = file.Close() }()
	_, _ = file.Write(append(line, '\n'))
}

func reviewGuards(e *Env, args ReviewArgs, repo, dbPath, project, branch, phase, builderRunID string) map[string]any {
	l, err := openRO(dbPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return map[string]any{"refusal": refusal}
		}
		return map[string]any{"prior_review_run_id": nil, "prior_verdict": nil, "override": "none"}
	}
	prior, _ := l.DiffReviewsForBranch(project, branch)
	_ = l.Close()
	for _, row := range prior {
		if row.Finished != nil || row.Session == "" {
			continue
		}
		if e.run([]string{"tmux", "has-session", "-t", row.Session}, "").Code == 0 {
			logReviewRefusal(e, repo, "review-running", branch, phase, builderRunID, row.RunID)
			return map[string]any{"refusal": Refuse("review-running", "hint: run "+row.RunID+" is still reviewing this branch")}
		}
	}
	var selected *DiffReviewRow
	for i := range prior {
		row := &prior[i]
		if row.Finished == nil {
			continue
		}
		if strValue(row.Finished, "contract_status") != "ok" || !reviewerVerdicts[strValue(row.Finished, "verdict")] {
			continue
		}
		if selected == nil || row.FinishedTS.String > selected.FinishedTS.String {
			selected = row
		}
	}
	flagOverride := "none"
	if args.Full != "" {
		flagOverride = "full"
	} else if args.Since != "" {
		flagOverride = "since"
	}
	if selected == nil {
		return map[string]any{"prior_review_run_id": nil, "prior_verdict": nil, "override": flagOverride}
	}
	verdict := strValue(selected.Finished, "verdict")
	override := "none"
	switch {
	case args.Full != "":
		override = "full"
	case args.Since != "":
		override = "since"
	case verdict == "approve" || verdict == "approve-with-changes":
		priorHead := readManifestField(repo, selected.RunID, "head_sha")
		logReviewRefusal(e, repo, "prior-review-accepted", branch, phase, builderRunID, selected.RunID)
		return map[string]any{"refusal": Refuse("prior-review-accepted",
			"hint: run "+selected.RunID+" already "+verdict+" at "+priorHead+"; pass --full \"<reason>\" or --since "+selected.RunID)}
	default:
		e.printLine("hint: prior review %s rejected this branch; consider --since %s\n", selected.RunID, selected.RunID)
	}
	return map[string]any{
		"prior_review_run_id": selected.RunID, "prior_verdict": verdict, "override": override,
	}
}

// DispatchDiffReview dispatches a `--diff` review of a finished build.
func DispatchDiffReview(e *Env, args ReviewArgs) (string, error) {
	if args.Since != "" && args.Full != "" {
		return "", Refuse("since-full-conflict")
	}
	if args.Full != "" && strings.TrimSpace(args.Full) == "" {
		return "", Refuse("full-reason-blank")
	}
	if args.Since != "" && !core.RunIDRe.MatchString(args.Since) {
		return "", Refuse("since-invalid")
	}
	if err := requireCompatibleLedger(e); err != nil {
		return "", err
	}
	cwd, err := e.Cwd()
	if err != nil {
		return "", Refuse("not-a-git-toplevel")
	}
	repo, err := requireGitRepoAndPreset(e, cwd, false)
	if err != nil {
		return "", err
	}
	caller, err := ResolveCaller(e.get, args.From)
	if err != nil {
		return "", err
	}
	selected, err := SelectReviewer(e, caller, args.Model, args.Effort)
	if err != nil {
		return "", err
	}
	builderRunID := args.Diff
	dbPath := e.DBPath
	project, startedPayload, finishedPayload, err := loadFinishedBuild(e, dbPath, builderRunID)
	if err != nil {
		return "", err
	}
	branch := strValue(startedPayload, "target")
	verifyCmd := strValue(startedPayload, "verify")
	buildCmd := strValue(startedPayload, "build")
	phase := args.Phase
	if phase == "" {
		phase = strValue(startedPayload, "phase")
	}
	worktree := branchWorktreePath(e.AllowlistRoot, project, branch, true)
	if !Contained(worktree, e.AllowlistRoot) {
		return "", Refuse("worktree-missing")
	}
	if info, statErr := os.Stat(worktree); statErr != nil || !info.IsDir() {
		return "", Refuse("worktree-missing")
	}
	builderManifest, planPath, specDest, err := loadBuildInputs(e, repo, builderRunID, worktree)
	if err != nil {
		return "", err
	}
	testsPath, err := evidencePath(worktree, builderRunID)
	if err != nil {
		return "", err
	}
	guardInfo := reviewGuards(e, args, repo, dbPath, project, branch, phase, builderRunID)
	if refusal, ok := guardInfo["refusal"].(error); ok {
		return "", refusal
	}
	existing, existed, restore := snapshotEvidence(testsPath)
	verifyField, err := verifyOrReuse(e, args, worktree, testsPath, existing, existed, restore, builderRunID, verifyCmd, buildCmd, finishedPayload)
	if err != nil {
		return "", err
	}
	baseSHA, headSHA, err := resolveReviewRange(e, repo, worktree, branch, builderManifest)
	if err != nil {
		restore()
		return "", err
	}
	sinceRunID, sinceVerdict, baseSHA, err := resolveSince(e, args, repo, worktree, branch, dbPath, headSHA, baseSHA)
	if err != nil {
		restore()
		return "", err
	}
	if err := preflightDiff(e, worktree, builderRunID, project, phase, selected.Runtime, baseSHA, headSHA, specDest, planPath, testsPath, dbPath); err != nil {
		restore()
		return "", err
	}
	runID, session, _, err := AllocRun(e, project, "diff", repo)
	if err != nil {
		restore()
		return "", mapPreflightRefusal(err)
	}
	callerSession, err := RequireCallerSession(e.get, caller)
	if err != nil {
		restore()
		return "", err
	}
	callerPane := e.get("TMUX_PANE")
	manifest, startedEventPayload := diffManifests(e, args, repo, worktree, project, phase, branch,
		builderRunID, baseSHA, headSHA, testsPath, caller, callerSession, callerPane,
		selected.Model, selected.Effort, selected.Runtime, selected.Fallback, runID, session,
		planPath, specDest, verifyField, guardInfo, sinceRunID, sinceVerdict)
	manifest["dispatch_start"] = ISO8601(e.now())
	if err := CheckHubCaps(map[string]any{
		"phase": phase, "target": branch, "model": selected.Model,
		"effort": selected.Effort, "repo": repo, "callerSession": callerSession, "callerPane": callerPane,
	}); err != nil {
		restore()
		return "", err
	}
	dispatched, err := dispatchRun(e, dispatchParams{
		Repo: repo, Project: project, Phase: phase, Kind: "diff", Role: "reviewer",
		RunID: runID, Session: session, Manifest: manifest,
		ManifestDir: manifestDir(repo, runID), StartedPayload: startedEventPayload,
	})
	if err != nil {
		restore()
		return "", err
	}
	if selected.Fallback != "" {
		e.printLine("reviewer_runtime: %s (fallback: %s)\n", selected.Runtime, selected.Fallback)
	}
	return dispatched, nil
}
