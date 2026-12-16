package flow

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type MergeArgs struct {
	Branch  string
	SHA     string
	Phase   string
	Checks  string
	Target  string
	From    string
	Recheck bool
}

func validateMergeInputs(e *Env, repo string, args MergeArgs) (string, string, error) {
	if !shaRe.MatchString(args.SHA) {
		return "", "", Refuse("sha-mismatch", "hint: --sha must be the full 40-character commit sha from the approval")
	}
	if !validBranchShape(args.Branch) {
		return "", "", Refuse("branch-invalid", "hint: --branch must be a non-empty ref of at most 512 UTF-16 code units (emoji count as two) with no whitespace")
	}
	phase := strings.TrimSpace(args.Phase)
	phaseCap := HubCaps["phase"]
	if phase == "" || phase != args.Phase || core.UTF16Len(phase) > phaseCap || strings.ContainsAny(phase, "\r\n\t\ufeff") {
		return "", "", Refuse("phase-invalid", fmt.Sprintf("hint: --phase must be a single line of at most %d UTF-16 code units (emoji count as two) with no leading or trailing whitespace", phaseCap))
	}
	if !validTargetShape(args.Target) {
		return "", "", Refuse("target-invalid", "hint: --target must be a literal branch name of 1-512 UTF-16 code units with no whitespace or leading dash")
	}
	if result := e.run([]string{"git", "check-ref-format", "refs/heads/" + args.Target}, repo); result.Code != 0 {
		return "", "", Refuse("target-invalid", "hint: --target is not a valid branch name: "+bound(args.Target, 120))
	}
	return phase, args.Target, nil
}

func localMergeSubject(phase, branch, subjectMode string) string {
	prefix := ""
	if subjectMode == "default" {
		prefix = "feat: "
	}
	return prefix + phase + " (merge " + branch + ")"
}

func mergeResumeVerify(e *Env, args MergeArgs, repo, target, subject string) (string, bool, error) {
	mergeSHA, ok := gitRead(e, repo, []string{"git", "rev-parse", target + "^{commit}"}, `^[0-9a-f]{40}$`)
	if !ok {
		return "", false, Refuse("sha-mismatch", "hint: resume refused -- "+target+" does not resolve to a commit")
	}
	actualSubject, _ := gitRead(e, repo, []string{"git", "log", "-1", "--format=%s", mergeSHA}, "")
	if actualSubject != subject {
		return "", false, Refuse("sha-mismatch", fmt.Sprintf("hint: resume refused -- %s's merge commit %s does not record %s (subject: %s; expected: %s)",
			target, mergeSHA, args.Branch, bound(actualSubjectOrUnreadable(actualSubject), 120), bound(subject, 120)))
	}
	branchPresent := true
	present := e.run([]string{"git", "show-ref", "--verify", "--quiet", "refs/heads/" + args.Branch}, repo)
	if present.Code == 1 {
		branchPresent = false
	} else if present.Code != 0 {
		return "", false, Refuse("sha-mismatch", "hint: resume refused -- could not read "+args.Branch+": "+bound(strings.TrimSpace(present.Stderr+present.Stdout), 200))
	}
	if branchPresent {
		src, _ := gitRead(e, repo, []string{"git", "rev-parse", "--verify", args.Branch + "^{commit}"}, `^[0-9a-f]{40}$`)
		if src != args.SHA {
			return "", false, Refuse("sha-mismatch", fmt.Sprintf("hint: resume refused -- %s now points at %s, not the approved %s", args.Branch, actualSubjectOrUnreadable(src), args.SHA))
		}
	}
	e.printLine("resuming: %s already carries the merge of %s\n", target, args.SHA)
	return mergeSHA, branchPresent, nil
}

func actualSubjectOrUnreadable(value string) string {
	if value == "" {
		return "<unreadable>"
	}
	return value
}

func mergePrepareTarget(e *Env, args MergeArgs, repo, target string) (string, error) {
	head := e.run([]string{"git", "rev-parse", "--verify", args.Branch + "^{commit}"}, repo)
	if head.Code != 0 || strings.TrimSpace(head.Stdout) != args.SHA {
		return "", Refuse("sha-mismatch", fmt.Sprintf("hint: %s@%s is not the approved %s", args.Branch, strings.TrimSpace(head.Stdout), args.SHA))
	}
	status := statusTracked(e, repo)
	if status.Code != 0 {
		return "", Refuse("dirty-tracked-tree", "hint: git status failed, so the tree could not be checked: "+bound(strings.TrimSpace(status.Stderr+status.Stdout), 200))
	}
	if strings.TrimSpace(status.Stdout) != "" {
		return "", Refuse("dirty-tracked-tree")
	}
	switched := e.run([]string{"git", "switch", target}, repo)
	if switched.Code != 0 {
		return "", Refuse("target-mismatch", "hint: git switch "+target+" failed: "+bound(strings.TrimSpace(switched.Stderr+switched.Stdout), 200))
	}
	onTarget := currentBranch(e, repo)
	if onTarget != target {
		return "", Refuse("target-mismatch", fmt.Sprintf("hint: expected to be on %s, got %s", target, actualSubjectOrUnreadable(onTarget)))
	}
	targetTip, _ := gitRead(e, repo, []string{"git", "rev-parse", "HEAD"}, `^[0-9a-f]{40}$`)
	return targetTip, nil
}

func mergeStageCheckCommit(e *Env, args MergeArgs, repo, project, worktree, target, subject, allowlistRoot, targetTip, method string) (string, map[string]any, error) {
	flags := []string{"--no-ff", "--no-commit"}
	if method == "squash" {
		flags = []string{"--squash"}
	}
	mergeArgv := append([]string{"git", "merge"}, append(flags, args.SHA)...)
	merged := e.run(mergeArgv, repo)
	if merged.Code != 0 {
		return "", nil, Refuse("merge-failed", "hint: "+bound(strings.TrimSpace(merged.Stderr), 200)+abortMerge(e, repo, method))
	}
	treeBeforeProbe := e.run([]string{"git", "write-tree"}, repo)
	treeBefore := strings.TrimSpace(treeBeforeProbe.Stdout)
	if treeBeforeProbe.Code != 0 || !shaRe.MatchString(treeBefore) {
		detail := bound(strings.TrimSpace(treeBeforeProbe.Stderr+treeBeforeProbe.Stdout), 200)
		return "", nil, Refuse("merge-failed", "hint: could not fingerprint the merged index: "+detail+abortMerge(e, repo, method))
	}
	fastForward := targetTip != "" && isStrictDescendant(e, repo, targetTip, args.SHA)
	reused, _, reviewID := false, "", ""
	if fastForward {
		reused, _, reviewID = mergeChecksReuse(e, repo, project, worktree, args.Branch, args.SHA, args.Checks, args.Recheck)
	}
	audit := checksAudit(reused, reviewID, args.SHA)
	if !reused {
		checked := e.run([]string{"/bin/bash", "-lc", args.Checks}, repo)
		if checked.Code != 0 {
			return "", nil, Refuse("checks-failed", fmt.Sprintf("hint: %s exit %d%s", args.Checks, checked.Code, abortMerge(e, repo, method)))
		}
		headAfter := e.run([]string{"git", "rev-parse", "--verify", "HEAD^{commit}"}, repo)
		if headAfter.Code != 0 || (targetTip != "" && strings.TrimSpace(headAfter.Stdout) != targetTip) {
			return "", nil, Refuse("checks-dirtied-tree", "hint: the checks command moved HEAD"+abortMerge(e, repo, method))
		}
		treeAfterProbe := e.run([]string{"git", "write-tree"}, repo)
		treeAfter := strings.TrimSpace(treeAfterProbe.Stdout)
		if treeAfterProbe.Code != 0 || !shaRe.MatchString(treeAfter) {
			detail := bound(strings.TrimSpace(treeAfterProbe.Stderr+treeAfterProbe.Stdout), 200)
			return "", nil, Refuse("checks-dirtied-tree", "hint: the index could not be fingerprinted after the checks: "+detail+abortMerge(e, repo, method))
		}
		stagedChanged := treeAfter != treeBefore
		if stagedChanged || e.run([]string{"git", "diff", "--quiet"}, repo).Code != 0 {
			detail := "(unstaged)"
			if stagedChanged {
				detail = "(staged)"
			}
			return "", nil, Refuse("checks-dirtied-tree", "hint: the checks command modified a tracked file "+detail+abortMerge(e, repo, method))
		}
	}
	message := []string{"git", "commit", "-m", subject}
	if method == "squash" {
		message = append(message, "-m", "Jaxflow-Squash-Source: "+args.SHA)
	}
	committed := e.run(message, repo)
	if committed.Code != 0 {
		return "", nil, Refuse("merge-failed", "hint: commit refused: "+bound(strings.TrimSpace(committed.Stderr+committed.Stdout), 200)+abortMerge(e, repo, method))
	}
	mergeSHA, _ := gitRead(e, repo, []string{"git", "rev-parse", "HEAD"}, `^[0-9a-f]{40}$`)
	return mergeSHA, audit, nil
}

func mergePush(e *Env, repo, target string) (bool, error) {
	remote := e.run([]string{"git", "remote", "get-url", "origin"}, repo)
	if remote.Code != 0 && remote.Code != 2 {
		return false, Refuse("push-failed", "hint: could not probe origin: "+bound(strings.TrimSpace(remote.Stderr+remote.Stdout), 200))
	}
	if remote.Code == 0 {
		push := e.run([]string{"git", "push", "origin", target}, repo)
		if push.Code != 0 {
			return false, Refuse("push-failed", "hint: "+bound(strings.TrimSpace(push.Stderr), 200))
		}
		return true, nil
	}
	return false, nil
}

// RunMerge delivers an approved branch (local preset or GitHub PR preset).
func RunMerge(e *Env, args MergeArgs) (int, error) {
	cwd, err := e.Cwd()
	if err != nil {
		return 0, Refuse("not-a-git-toplevel")
	}
	repo, err := requireGitRepoAndPreset(e, cwd, true)
	if err != nil {
		return 0, err
	}
	caller, err := ResolveCaller(e.get, args.From)
	if err != nil {
		return 0, err
	}
	project := SlugifyProject(filepath.Base(repo))
	startedAt := e.now()

	phase, approvedTarget, err := validateMergeInputs(e, repo, args)
	if err != nil {
		return 0, err
	}
	target, noPresetBlock, preset, err := resolveDeliveryTarget(e, repo)
	if err != nil {
		return 0, err
	}
	if !validTargetShape(target) {
		return 0, Refuse("preset-unknown", "hint: the delivery target is not a usable ref: "+bound(actualSubjectOrUnreadable(target), 120))
	}
	if containsString(prPresets, preset) {
		if github, _ := settingsGithub(e); !github {
			return 0, Refuse("github-integration-disabled")
		}
		required, _, err := requiredTargetForBranch(e, repo, args.Branch)
		if err != nil {
			return 0, err
		}
		if approvedTarget != required {
			return 0, Refuse("target-mismatch", fmt.Sprintf("hint: approved target %s differs from the configured %s", bound(approvedTarget, 120), bound(required, 120)))
		}
		if err := requireCompatibleLedger(e); err != nil {
			return 0, err
		}
		if strings.HasPrefix(args.Branch, "release/") {
			return runMergePR(e, args, repo, project, caller, required, phase, startedAt)
		}
		worktree := branchWorktreePath(e.AllowlistRoot, project, args.Branch, true)
		claim, err := worktreeClaim(repo, worktree)
		if err != nil {
			return 0, err
		}
		defer func() { _ = claim.Close() }()
		return runMergePR(e, args, repo, project, caller, required, phase, startedAt)
	}
	if approvedTarget != target {
		return 0, Refuse("target-mismatch", fmt.Sprintf("hint: approved target %s differs from policy target %s", bound(approvedTarget, 120), bound(target, 120)))
	}
	return runMergeLocal(e, args, repo, project, caller, target, noPresetBlock, phase, startedAt)
}

func runMergeLocal(e *Env, args MergeArgs, repo, project, caller, target string, noPresetBlock bool, phase string, startedAt time.Time) (int, error) {
	method, subjectMode, err := mergeConventions(e, repo)
	if err != nil {
		return 0, err
	}
	if subjectMode == "phase" && !validCommitSubject(phase) {
		return 0, Refuse("phase-invalid", "hint: an explicit phase subject must be a single trimmed line with no control characters or Co-Authored-By text")
	}
	subject := localMergeSubject(phase, args.Branch, subjectMode)
	if err := requireCompatibleLedger(e); err != nil {
		return 0, err
	}
	worktree := branchWorktreePath(e.AllowlistRoot, project, args.Branch, true)
	claim, err := worktreeClaim(repo, worktree)
	if err != nil {
		return 0, err
	}
	defer func() { _ = claim.Close() }()
	if err := refuseNonterminalBuilder(e, project, repo, args.Branch); err != nil {
		return 0, err
	}
	receipt := "Jaxflow-Squash-Source: " + args.SHA
	squashProbe := e.run([]string{"git", "log", "-1", "--format=%H", "--fixed-strings", "--grep=" + receipt, target, "--"}, repo)
	if squashProbe.Code != 0 {
		return 0, Refuse("sha-mismatch", "hint: could not check prior squash delivery")
	}
	squashCommit := strings.TrimSpace(squashProbe.Stdout)
	if squashCommit != "" {
		tip, _ := gitRead(e, repo, []string{"git", "rev-parse", target + "^{commit}"}, "")
		body, _ := gitRead(e, repo, []string{"git", "log", "-1", "--format=%b", squashCommit}, "")
		parents, _ := gitRead(e, repo, []string{"git", "log", "-1", "--format=%P", squashCommit}, "")
		if method != "squash" || !shaRe.MatchString(squashCommit) || squashCommit != tip || body != receipt || !shaRe.MatchString(parents) {
			return 0, Refuse("sha-mismatch", "hint: prior squash delivery does not match the approved retry")
		}
	}
	probe := e.run([]string{"git", "rev-parse", "--verify", target + "^2"}, repo)
	mergeResume := probe.Code == 0 && strings.TrimSpace(probe.Stdout) == args.SHA
	if mergeResume && method == "squash" {
		return 0, Refuse("sha-mismatch", "hint: prior delivery used merge, not squash")
	}
	resuming := squashCommit != "" || mergeResume
	if !resuming && probe.Code == 0 {
		tipSHA, _ := gitRead(e, repo, []string{"git", "rev-parse", target + "^{commit}"}, `^[0-9a-f]{40}$`)
		tipSubject := ""
		if tipSHA != "" {
			tipSubject, _ = gitRead(e, repo, []string{"git", "log", "-1", "--format=%s", tipSHA}, "")
		}
		if tipSubject == subject {
			return 0, Refuse("sha-mismatch", fmt.Sprintf("hint: %s's tip already carries %q for a different source commit (%s, not %s)",
				target, subject, firstN(strings.TrimSpace(probe.Stdout), 12), firstN(args.SHA, 12)))
		}
	}

	mergeSHA := ""
	branchPresent := true
	targetTip := ""
	if resuming {
		mergeSHA, branchPresent, err = mergeResumeVerify(e, args, repo, target, subject)
		if err != nil {
			return 0, err
		}
	} else {
		targetTip, err = mergePrepareTarget(e, args, repo, target)
		if err != nil {
			return 0, err
		}
	}
	var audit map[string]any
	if resuming {
		audit = map[string]any{"mode": "resumed"}
	} else {
		mergeSHA, audit, err = mergeStageCheckCommit(e, args, repo, project, worktree, target, subject, e.AllowlistRoot, targetTip, method)
		if err != nil {
			return 0, err
		}
	}
	if mergeSHA == "" {
		return 0, Refuse("merge-failed", "hint: the merge commit exists but its sha could not be read; re-run the same jaxflow merge to resume")
	}
	payload := attachMissionID(e, map[string]any{
		"phase": phase, "branch": args.Branch, "sha": args.SHA,
		"target": target, "approved_by": "owner", "merge_sha": mergeSHA,
		"checks": audit,
	}, resuming)
	if err := postMergeAudit(e, project, payload, "merge commit "+mergeSHA+" kept; re-run the same jaxflow merge to resume", true); err != nil {
		return 0, err
	}
	pushed, err := mergePush(e, repo, target)
	if err != nil {
		return 0, err
	}
	if branchPresent {
		squashSHA := ""
		if method == "squash" {
			squashSHA = args.SHA
		}
		cleanupMergedWorktree(e, repo, worktree, args.Branch, squashSHA)
	}
	pruneCheckpointsForBranch(e, repo, args.Branch)
	outcome := "merged " + mergeSHA + " — no remote delivery configured"
	if pushed {
		outcome = "merged " + mergeSHA + " pushed origin/" + target
	}
	targetNote := ""
	if noPresetBlock {
		targetNote = "target: " + target + " (no preset block)"
	}
	return recordMergeStatus(e, repo, caller, target, startedAt, outcome, audit, args.Checks, targetNote), nil
}
