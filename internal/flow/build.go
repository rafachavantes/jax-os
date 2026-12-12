package flow

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// BuildArgs carries every `build` flag.
type BuildArgs struct {
	Plan       string
	Phase      string
	Branch     string
	Whitelist  string
	Verify     string
	Build      string
	Base       string
	Resume     string
	Fallback   bool
	From       string
	NoCallback bool
	Builder    string
	Model      string
	Effort     string
}

func validatedBuildPlan(e *Env, raw string) (string, error) {
	planPath, err := canonicalizeTarget(raw, e.AllowlistRoot)
	if err != nil {
		return "", err
	}
	defect := planPathDefect(planPath, e.AllowlistRoot)
	if defect == "secret-detected" {
		return "", Refuse("secret-detected: " + planPath)
	}
	if defect != "" {
		return "", Refuse("plan is not a readable file")
	}
	planText, readErr := os.ReadFile(planPath)
	if readErr != nil {
		return "", Refuse("plan is not a readable file")
	}
	if defects := validatePlanStructure(e, string(planText), planPath); len(defects) > 0 {
		return "", Refuse("plan-invalid", "hint: "+strings.Join(defects, "; "))
	}
	return planPath, nil
}

func validatePlanStructure(e *Env, planText, planDest string) []string {
	if _, refusalCode := resolveHandoffSpecPath(planText, planDest, "", e.AllowlistRoot); refusalCode != "" {
		return []string{"unresolvable **Spec:** line: " + refusalCode}
	}
	return nil
}

func resolveExplicitBase(e *Env, raw, repo string) (string, error) {
	if raw == "" {
		return "", nil
	}
	if strings.HasPrefix(raw, "-") || strings.ContainsAny(raw, " \t\n\r\v\f") ||
		core.UTF16Len(raw) < 1 || core.UTF16Len(raw) > 512 {
		return "", Refuse("base-invalid")
	}
	probe := e.run([]string{"git", "rev-parse", "--verify", raw + "^{commit}"}, repo)
	resolved := strings.TrimSpace(probe.Stdout)
	if probe.Code != 0 || !isHexSHA(resolved) {
		return "", Refuse("base-invalid")
	}
	return resolved, nil
}

func controlAgentsTracked(e *Env, repo string) bool {
	return e.run([]string{"git", "ls-files", "--error-unmatch", "--", "AGENTS.md"}, repo).Code == 0
}

func baseSHAForPolicy(e *Env, repo, baseSHA string) (string, error) {
	if baseSHA != "" {
		return baseSHA, nil
	}
	defaultBranch := DefaultBranch(e, repo)
	probe := e.run([]string{"git", "rev-parse", "--verify", defaultBranch + "^{commit}"}, repo)
	resolved := strings.TrimSpace(probe.Stdout)
	if probe.Code != 0 || !isHexSHA(resolved) {
		return "", Refuse("base-invalid")
	}
	return resolved, nil
}

func agentsPolicyPreflight(e *Env, repo, baseSHA string) (string, string, error) {
	control := filepath.Join(repo, "AGENTS.md")
	if _, err := os.Lstat(control); err != nil {
		return "absent", baseSHA, nil
	}
	if !controlAgentsTracked(e, repo) {
		return "local-only", baseSHA, nil
	}
	baseSHA, err := baseSHAForPolicy(e, repo, baseSHA)
	if err != nil {
		return "", "", err
	}
	status := e.run([]string{"git", "status", "--porcelain", "--untracked-files=no", "--", "AGENTS.md"}, repo)
	if status.Code != 0 || strings.TrimSpace(status.Stdout) != "" {
		return "", "", Refuse("agents-tracked-dirty",
			"hint: AGENTS.md is tracked and has uncommitted changes; reconcile it through the project's own workflow before dispatching a build")
	}
	controlBlob := e.run([]string{"git", "hash-object", "--", "AGENTS.md"}, repo)
	controlHash := strings.TrimSpace(controlBlob.Stdout)
	committed := e.run([]string{"git", "rev-parse", "--verify", baseSHA + ":AGENTS.md"}, repo)
	committedHash := strings.TrimSpace(committed.Stdout)
	if controlBlob.Code != 0 || !isHexSHA(controlHash) || committed.Code != 0 || committedHash != controlHash {
		return "", "", Refuse("agents-tracked-mismatch",
			"hint: AGENTS.md differs from the selected base's committed policy; reconcile it through the project's own workflow before dispatching a build")
	}
	return "tracked", baseSHA, nil
}

func reserveBuildWorktree(e *Env, repo, worktree, branch string, baseSHA string) (string, error) {
	if err := os.Mkdir(worktree, 0o755); err != nil {
		if os.IsExist(err) {
			return "", Refuse("branch-exists")
		}
		return "", Refuse("build failed: " + bound(err.Error(), 200))
	}
	if baseSHA == "" {
		defaultBranch := DefaultBranch(e, repo)
		probe := e.run([]string{"git", "rev-parse", "--verify", defaultBranch + "^{commit}"}, repo)
		resolved := strings.TrimSpace(probe.Stdout)
		if probe.Code != 0 || !isHexSHA(resolved) {
			_ = os.RemoveAll(worktree)
			return "", Refuse("build failed: base-invalid")
		}
		baseSHA = resolved
	}
	added := e.run([]string{"git", "worktree", "add", "-b", branch, worktree, baseSHA}, repo)
	if added.Code != 0 {
		_ = os.RemoveAll(worktree)
		hint := strings.TrimSpace(added.Stderr)
		if hint != "" {
			return "", Refuse("branch-exists", "hint: "+hint)
		}
		return "", Refuse("branch-exists")
	}
	return baseSHA, nil
}

func copyAgentsMD(e *Env, repo, worktree string) error {
	control := filepath.Join(repo, "AGENTS.md")
	info, err := os.Stat(control)
	if err != nil || !info.Mode().IsRegular() {
		return nil
	}
	dest := filepath.Join(worktree, "AGENTS.md")
	if destInfo, statErr := os.Lstat(dest); statErr == nil {
		if destInfo.Mode()&os.ModeSymlink != 0 || !destInfo.Mode().IsRegular() || !controlAgentsTracked(e, worktree) {
			return Refuse("agents-copy-collision", "hint: "+dest+" exists and is not a tracked regular file")
		}
		return nil
	}
	if !Contained(ResolveLoose(dest), ResolveLoose(worktree)) {
		return Refuse("path-outside-allowlist")
	}
	if e.run([]string{"git", "check-ignore", "-q", "AGENTS.md"}, worktree).Code != 0 {
		return Refuse("agents-copy-not-ignored",
			"hint: the local-only AGENTS.md copy would not be ignored in the build worktree; add it to the shared exclude before dispatching")
	}
	content, readErr := os.ReadFile(control)
	if readErr != nil {
		return Refuse("build failed: " + bound(readErr.Error(), 200))
	}
	fd, createErr := os.OpenFile(dest, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if createErr != nil {
		if os.IsExist(createErr) {
			return Refuse("agents-copy-collision", "hint: "+dest+" appeared during the build")
		}
		return Refuse("build failed: " + bound(createErr.Error(), 200))
	}
	defer func() { _ = fd.Close() }()
	if _, writeErr := fd.Write(content); writeErr != nil {
		return Refuse("build failed: " + bound(writeErr.Error(), 200))
	}
	return nil
}

func buildManifestBase(args BuildArgs, project, phase, repo, worktree, branch, baseSHA, caller, callerSession, model, effort, runtime, runID, session string, whitelist []string, verify, planPath string, e *Env) map[string]any {
	return map[string]any{
		"kind": "build", "role": "builder", "project": project, "phase": phase,
		"repo": repo, "worktree": worktree, "branch": branch, "target": branch,
		"base_sha": baseSHA,
		"caller":   caller, "caller_session": callerSession, "model": model, "effort": effort,
		"runtime": runtime, "run_id": runID, "session": session,
		"no_callback": noCallback(args.NoCallback, caller), "whitelist": whitelist,
		"verify": verify, "plan_path": planPath, "dispatch_start": ISO8601(e.now()),
	}
}

func buildStartedBase(phase, runtime, branch, caller, callerSession, model, effort, session, repo, verify string) map[string]any {
	return map[string]any{
		"phase": phase, "runtime": runtime, "kind": "build", "target": branch,
		"caller": caller, "caller_session": callerSession, "model": model, "effort": effort,
		"session": session, "repo": repo, "verify": verify,
	}
}

// DispatchBuild dispatches a fresh build, or routes `--resume` to the retry path.
func DispatchBuild(e *Env, args BuildArgs) (string, error) {
	cwd, err := e.Cwd()
	if err != nil {
		return "", Refuse("not-a-git-toplevel")
	}
	repo, err := requireToplevel(e, cwd, false)
	if err != nil {
		return "", err
	}
	caller, err := ResolveCaller(e.get, args.From)
	if err != nil {
		return "", err
	}
	callerSession, err := RequireCallerSession(e.get, caller)
	if err != nil {
		return "", err
	}
	project := SlugifyProject(filepath.Base(repo))
	if args.Resume != "" {
		if args.Plan != "" || args.Phase != "" || args.Branch != "" || args.Whitelist != "" ||
			args.Verify != "" || args.Build != "" || args.Base != "" || args.Builder != "" ||
			args.Model != "" || args.Effort != "" {
			return "", Refuse("resume-ineligible")
		}
		if !core.RunIDRe.MatchString(args.Resume) {
			return "", Refuse("resume-ineligible")
		}
		return dispatchResumeBuild(e, args, repo, project, caller, callerSession)
	}
	if args.Plan == "" || args.Phase == "" || args.Branch == "" || args.Whitelist == "" || args.Verify == "" {
		return "", Refuse("build-missing-required-flags")
	}
	phase := args.Phase
	planPath, err := validatedBuildPlan(e, args.Plan)
	if err != nil {
		return "", err
	}
	selection, err := SelectBuilderProfile(e, args.Fallback, args.Builder, args.Model, args.Effort)
	if err != nil {
		return "", err
	}
	if err := CheckHubCaps(map[string]any{
		"phase": phase, "verify": args.Verify, "build": args.Build, "target": args.Branch,
		"callerSession": callerSession, "callerPane": e.get("TMUX_PANE"),
		"model": selection.Model, "effort": selection.Effort, "repo": repo,
	}); err != nil {
		return "", err
	}
	baseSHA, err := resolveExplicitBase(e, args.Base, repo)
	if err != nil {
		return "", err
	}
	var whitelist []string
	for _, part := range strings.Split(args.Whitelist, ",") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			whitelist = append(whitelist, trimmed)
		}
	}
	worktree := branchWorktreePath(e.AllowlistRoot, project, args.Branch, false)
	agentsMode, baseSHA, err := agentsPolicyPreflight(e, repo, baseSHA)
	if err != nil {
		return "", err
	}
	baseSHA, err = reserveBuildWorktree(e, repo, worktree, args.Branch, baseSHA)
	if err != nil {
		return "", err
	}
	var runID string
	committed := false
	defer func() {
		if !committed {
			cleanupWorktree(e, worktree, args.Branch, repo)
			if runID != "" {
				pruneCheckpointsByPrefix(e, repo, runID)
			}
		}
	}()
	if err := Preflight(e, PreflightArgs{
		Role: "builder", Project: project, Phase: phase, Repo: worktree, Runtime: selection.Runtime,
	}, PreflightOptions{AllowUntracked: true, SkipHandoff: true}); err != nil {
		return "", mapPreflightRefusal(err)
	}
	runID, session, _, err := AllocRun(e, project, "build", worktree)
	if err != nil {
		return "", mapPreflightRefusal(err)
	}
	if agentsMode != "tracked" {
		if err := copyAgentsMD(e, repo, worktree); err != nil {
			return "", err
		}
	}
	if _, _, err := captureCheckpoint(e, checkpointCaptureOpts{
		ControlRepo: repo, Worktree: worktree, RootRunID: runID, RunID: runID,
		Branch: args.Branch, BaseSHA: baseSHA, Stage: "pre", ClaimHeld: false,
	}); err != nil {
		return "", err
	}
	callerPane := e.get("TMUX_PANE")
	manifest := buildManifestBase(args, project, phase, repo, worktree, args.Branch, baseSHA,
		caller, callerSession, selection.Model, selection.Effort, selection.Runtime, runID, session,
		whitelist, args.Verify, planPath, e)
	if args.Build != "" {
		manifest["build"] = args.Build
	}
	manifest["requested_profile"] = selection.RequestedProfile
	manifest["root_build_run_id"] = runID
	manifest["reservation_owned"] = true
	started := buildStartedBase(phase, selection.Runtime, args.Branch, caller, callerSession,
		selection.Model, selection.Effort, session, repo, args.Verify)
	if callerPane != "" {
		started["caller_pane"] = callerPane
	}
	if args.Build != "" {
		started["build"] = args.Build
	}
	started["requested_profile"] = selection.RequestedProfile
	started["root_build_run_id"] = runID
	dispatched, err := dispatchRun(e, dispatchParams{
		Repo: repo, Project: project, Phase: phase, Kind: "build", Role: "builder",
		RunID: runID, Session: session, Manifest: manifest,
		ManifestDir: manifestDir(repo, runID), StartedPayload: started,
	})
	if err != nil {
		return "", err
	}
	committed = true
	return dispatched, nil
}
