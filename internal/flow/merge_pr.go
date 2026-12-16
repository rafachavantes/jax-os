package flow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

func prRevalidate(e *Env, view map[string]any, number int, sha, target, branch string) error {
	if strValue(view, "state") != "OPEN" {
		return Refuse("pr-closed", fmt.Sprintf("hint: PR #%d is no longer open (%s); jaxflow never reopens or re-merges one", number, strings.ToLower(strValue(view, "state"))))
	}
	if strValue(view, "headRefOid") != sha {
		return Refuse("pr-head-moved", fmt.Sprintf("hint: PR #%d's head is %s, not the approved %s", number, firstN(strValue(view, "headRefOid"), 12), firstN(sha, 12)))
	}
	if strValue(view, "baseRefName") != target {
		return Refuse("pr-identity-mismatch", fmt.Sprintf("hint: PR #%d's base is %q, not the approved %q", number, strValue(view, "baseRefName"), target))
	}
	if strValue(view, "headRefName") != branch {
		return Refuse("pr-identity-mismatch", fmt.Sprintf("hint: PR #%d's head branch is %q, not the approved %q", number, strValue(view, "headRefName"), branch))
	}
	return nil
}

func prAwaitMergeable(e *Env, view map[string]any, repo, repoSlug string, number int, sha, target, branch string) (map[string]any, error) {
	mergeable := strValue(view, "mergeable")
	attempts := 0
	for mergeable == "UNKNOWN" && attempts < 3 {
		e.sleep(2 * time.Second)
		next, err := ghPRView(e, repo, repoSlug, number, false)
		if err != nil {
			return nil, err
		}
		view = next
		if err := prRevalidate(e, view, number, sha, target, branch); err != nil {
			return nil, err
		}
		mergeable = strValue(view, "mergeable")
		attempts++
	}
	if mergeable == "UNKNOWN" {
		return nil, Refuse("mergeability-unknown")
	}
	if err := prRevalidate(e, view, number, sha, target, branch); err != nil {
		return nil, err
	}
	return view, nil
}

func prMergeAndReadback(e *Env, args MergeArgs, repo, repoSlug string, number int, target, method string, subject *string) (map[string]any, string, error) {
	argv := []string{"gh", "pr", "merge", strconv.Itoa(number), "--repo", repoSlug, "--" + method, "--match-head-commit", args.SHA}
	if subject != nil {
		argv = append(argv, "--subject", *subject)
	}
	if method == "squash" {
		argv = append(argv, "--body", "")
	}
	merged := e.run(argv, repo)
	if merged.Code != 0 {
		stderrText := merged.Stderr
		if stderrText == "" {
			stderrText = merged.Stdout
		}
		code := "github-merge-refused"
		if strings.Contains(strings.ToLower(stderrText), "merge queue") {
			code = "merge-queue-required"
		}
		checksOut := e.run([]string{"gh", "pr", "checks", strconv.Itoa(number), "--repo", repoSlug}, repo)
		checksText := checksOut.Stdout
		if checksText == "" {
			checksText = checksOut.Stderr
		}
		return nil, "", Refuse(code, "hint: "+bound(strings.TrimSpace(stderrText), 300)+"\nchecks: "+bound(strings.TrimSpace(checksText), 300))
	}
	view, err := ghPRView(e, repo, repoSlug, number, false)
	if err != nil {
		return nil, "", err
	}
	if strValue(view, "state") != "MERGED" {
		return nil, "", Refuse("merge-not-completed", fmt.Sprintf("hint: gh pr merge exited 0 but PR #%d is still %s, not merged -- GitHub may have accepted the request without merging it yet (e.g. a merge queue or auto-merge); check the PR directly. Nothing was recorded as merged.", number, strings.ToLower(strValue(view, "state"))))
	}
	if strValue(view, "headRefOid") != args.SHA || strValue(view, "baseRefName") != target {
		return nil, "", Refuse("github-unreachable", fmt.Sprintf("hint: gh pr merge reported success but PR #%d does not read back as merged", number))
	}
	mergeSHA := ""
	if commit, ok := view["mergeCommit"].(map[string]any); ok {
		mergeSHA = strValue(commit, "oid")
	}
	if mergeSHA == "" {
		return nil, "", Refuse("github-unreachable", fmt.Sprintf("hint: PR #%d merged but no merge commit sha was reported", number))
	}
	return view, mergeSHA, nil
}

func prAlreadyMerged(view map[string]any, number int, sha string) (string, error) {
	if strValue(view, "headRefOid") != sha {
		return "", Refuse("pr-head-moved", fmt.Sprintf("hint: PR #%d merged at head %s, not the approved %s", number, firstN(strValue(view, "headRefOid"), 12), firstN(sha, 12)))
	}
	mergeSHA := ""
	if commit, ok := view["mergeCommit"].(map[string]any); ok {
		mergeSHA = strValue(commit, "oid")
	}
	if mergeSHA == "" {
		return "", Refuse("github-unreachable", fmt.Sprintf("hint: PR #%d is merged but its merge commit sha could not be read", number))
	}
	return mergeSHA, nil
}

func resolveAutoMethod(e *Env, repo, repoSlug string) (string, error) {
	owner, name := splitRepoSlug(repoSlug)
	if owner == "" {
		return "", Refuse("merge-method-unavailable", "hint: could not read merge capabilities: malformed repo slug")
	}
	query := "query($owner: String!, $name: String!) { repository(owner: $owner, name: $name) { mergeCommitAllowed squashMergeAllowed rebaseMergeAllowed } }"
	result := e.run([]string{"gh", "api", "graphql", "-f", "query=" + query, "-f", "owner=" + owner, "-f", "name=" + name}, repo)
	if result.Code != 0 {
		detail := strings.TrimSpace(result.Stderr)
		if detail == "" {
			detail = strings.TrimSpace(result.Stdout)
		}
		return "", Refuse("merge-method-unavailable", "hint: could not read merge capabilities: "+bound(detail, 200))
	}
	var data map[string]any
	if err := json.Unmarshal([]byte(result.Stdout), &data); err != nil {
		return "", Refuse("merge-method-unavailable", "hint: the merge capability response was not valid JSON")
	}
	if errorsField, ok := data["errors"]; ok && errorsField != nil {
		return "", Refuse("merge-method-unavailable", "hint: GitHub returned an error for the merge capability query")
	}
	dataField, _ := data["data"].(map[string]any)
	repository, ok := dataField["repository"].(map[string]any)
	if !ok {
		return "", Refuse("merge-method-unavailable", "hint: the merge capability response had no repository object")
	}
	flags := make([]bool, 3)
	for i, key := range []string{"mergeCommitAllowed", "squashMergeAllowed", "rebaseMergeAllowed"} {
		value, ok := repository[key].(bool)
		if !ok {
			return "", Refuse("merge-method-unavailable", "hint: the merge capability response is missing boolean method flags")
		}
		flags[i] = value
	}
	for i, method := range []string{"merge", "squash", "rebase"} {
		if flags[i] {
			return method, nil
		}
	}
	return "", Refuse("merge-method-unavailable", "hint: GitHub reports no merge method enabled (merge, squash, rebase)")
}

func prRunChecks(e *Env, args MergeArgs, repo, project string) (map[string]any, error) {
	isRelease := strings.HasPrefix(args.Branch, "release/")
	checksDir := ""
	if !isRelease {
		checksDir = branchWorktreePath(e.AllowlistRoot, project, args.Branch, true)
		if !Contained(checksDir, e.AllowlistRoot) || !isDir(checksDir) || !isRegisteredWorktree(e, repo, checksDir, args.Branch) {
			return nil, Refuse("checks-failed", "hint: no registered build worktree for "+args.Branch+" at "+checksDir)
		}
	} else {
		canonAllow := ResolveLoose(e.AllowlistRoot)
		checksDir = filepath.Join(canonAllow, project+"-release-checks-"+firstN(args.SHA, 12))
		if !Contained(checksDir, canonAllow) {
			return nil, Refuse("path-outside-allowlist")
		}
		if info, err := os.Lstat(checksDir); err == nil {
			if info.Mode()&os.ModeSymlink != 0 {
				return nil, Refuse("path-outside-allowlist")
			}
			return nil, Refuse("merge-failed", "hint: the release checks path already exists: "+checksDir)
		}
		added := e.run([]string{"git", "worktree", "add", "--detach", checksDir, args.SHA}, repo)
		if added.Code != 0 {
			return nil, Refuse("merge-failed", "hint: could not create the release checks checkout: "+bound(strings.TrimSpace(added.Stderr+added.Stdout), 200))
		}
	}
	cleanup := func() {
		if !isRelease {
			return
		}
		removed := e.run([]string{"git", "worktree", "remove", checksDir}, repo)
		if removed.Code != 0 {
			e.printLine("release checks worktree %s kept (%s)\n", checksDir, bound(strings.TrimSpace(removed.Stderr+removed.Stdout), 200))
		}
	}
	audit, err := prRunChecksInDir(e, args, repo, project, checksDir, isRelease)
	if err != nil {
		cleanup()
		return nil, err
	}
	cleanup()
	return audit, nil
}

func prRunChecksInDir(e *Env, args MergeArgs, repo, project, checksDir string, isRelease bool) (map[string]any, error) {
	head := e.run([]string{"git", "rev-parse", "HEAD"}, checksDir)
	if head.Code != 0 || strings.TrimSpace(head.Stdout) != args.SHA {
		return nil, Refuse("sha-mismatch", "hint: "+checksDir+" is not at the approved "+args.SHA)
	}
	status := statusTracked(e, checksDir)
	if status.Code != 0 {
		return nil, Refuse("dirty-tracked-tree", "hint: git status failed: "+bound(strings.TrimSpace(status.Stderr+status.Stdout), 200))
	}
	if strings.TrimSpace(status.Stdout) != "" {
		return nil, Refuse("dirty-tracked-tree")
	}
	reused, reviewID := false, ""
	if !isRelease {
		reused, _, reviewID = mergeChecksReuse(e, repo, project, checksDir, args.Branch, args.SHA, args.Checks, args.Recheck)
	}
	audit := checksAudit(reused, reviewID, args.SHA)
	if !reused {
		checked := e.run([]string{"/bin/bash", "-lc", args.Checks}, checksDir)
		if checked.Code != 0 {
			return nil, Refuse("checks-failed", fmt.Sprintf("hint: %s exit %d", args.Checks, checked.Code))
		}
		after := statusTracked(e, checksDir)
		if after.Code != 0 || strings.TrimSpace(after.Stdout) != "" {
			return nil, Refuse("checks-dirtied-tree", "hint: the checks command modified a tracked file")
		}
		headAfter := e.run([]string{"git", "rev-parse", "--verify", "HEAD^{commit}"}, checksDir)
		if headAfter.Code != 0 || strings.TrimSpace(headAfter.Stdout) != args.SHA {
			return nil, Refuse("checks-dirtied-tree", "hint: the checks command moved HEAD from the approved "+firstN(args.SHA, 12))
		}
	}
	return audit, nil
}

func syncLocalTarget(e *Env, repo, target string) {
	e.run([]string{"git", "fetch", "origin", target}, repo)
	switched := e.run([]string{"git", "switch", target}, repo)
	if switched.Code != 0 {
		return
	}
	status := statusTracked(e, repo)
	if status.Code == 0 && strings.TrimSpace(status.Stdout) == "" {
		if ff := e.run([]string{"git", "merge", "--ff-only", "origin/" + target}, repo); ff.Code != 0 {
			e.printLine("local %s not fast-forwarded (diverged from origin/%s); left as-is\n", target, target)
		}
		return
	}
	e.printLine("local %s not synced (tracked tree not clean)\n", target)
}

// pruneReleaseBranchCheckpoints validates containment before taking the
// per-worktree claim that release merges otherwise skip.
func pruneReleaseBranchCheckpoints(e *Env, repo, project, branch string) {
	if !checkpointPruneValidated(e, repo, true) {
		return
	}
	worktree := branchWorktreePath(e.AllowlistRoot, project, branch, true)
	claim, err := worktreeClaim(repo, worktree)
	if err != nil {
		return
	}
	defer func() { _ = claim.Close() }()
	pruneCheckpointsForBranch(e, repo, branch)
}

func runMergePR(e *Env, args MergeArgs, repo, project, caller, target, phase string, startedAt time.Time) (int, error) {
	method, subjectMode, err := mergeConventions(e, repo)
	if err != nil {
		return 0, err
	}
	isRelease := strings.HasPrefix(args.Branch, "release/")
	repoSlug, err := githubRepoSlug(e, repo)
	if err != nil {
		return 0, err
	}
	recorded, err := findRecordedPR(e, project, args.Branch)
	if err != nil {
		return 0, err
	}
	number := 0
	found := false
	if recorded != nil {
		if n, ok := recorded["pr_number"].(float64); ok {
			number, found = int(n), true
		}
	}
	if !found {
		n, ok, err := resolvePRNumber(e, repo, repoSlug, args.Branch, target)
		if err != nil {
			return 0, err
		}
		number, found = n, ok
	}
	if !found {
		return 0, Refuse("pr-not-found", "hint: no recorded PR for "+args.Branch+" -- run jaxflow pr open first")
	}
	view, err := ghPRView(e, repo, repoSlug, number, false)
	if err != nil {
		return 0, err
	}
	if strValue(view, "baseRefName") != target {
		return 0, Refuse("pr-identity-mismatch", fmt.Sprintf("hint: PR #%d's base is %q, not the approved %q", number, strValue(view, "baseRefName"), target))
	}
	if strValue(view, "headRefName") != args.Branch {
		return 0, Refuse("pr-identity-mismatch", fmt.Sprintf("hint: PR #%d's head branch is %q, not the approved %q", number, strValue(view, "headRefName"), args.Branch))
	}
	resumed := strValue(view, "state") == "MERGED"
	mergeSHA := ""
	var audit map[string]any
	if resumed {
		mergeSHA, err = prAlreadyMerged(view, number, args.SHA)
		if err != nil {
			return 0, err
		}
		audit = map[string]any{"mode": "resumed"}
	} else {
		if strValue(view, "state") == "CLOSED" {
			return 0, Refuse("pr-closed", fmt.Sprintf("hint: PR #%d is closed and unmerged; jaxflow never reopens one", number))
		}
		if strValue(view, "headRefOid") != args.SHA {
			return 0, Refuse("pr-head-moved", fmt.Sprintf("hint: PR #%d's head is %s, not the approved %s", number, firstN(strValue(view, "headRefOid"), 12), firstN(args.SHA, 12)))
		}
		if isRelease {
			method, subjectMode = "merge", "default"
		} else {
			if method == "auto" {
				method, err = resolveAutoMethod(e, repo, repoSlug)
				if err != nil {
					return 0, err
				}
			}
			if method == "rebase" && subjectMode != "default" {
				return 0, policyInvalid("`auto` resolved to `rebase`, which cannot carry `Merge subject: " + subjectMode + "`")
			}
			if subjectMode == "phase" && !validCommitSubject(phase) {
				return 0, Refuse("phase-invalid", "hint: an explicit phase subject must be a single trimmed line with no control characters or Co-Authored-By text")
			}
		}
		audit, err = prRunChecks(e, args, repo, project)
		if err != nil {
			return 0, err
		}
		_, err = prAwaitMergeable(e, view, repo, repoSlug, number, args.SHA, target, args.Branch)
		if err != nil {
			return 0, err
		}
		title := ""
		if method != "rebase" && (subjectMode == "pr-title" || (method == "squash" && subjectMode == "default")) {
			view, err = ghPRView(e, repo, repoSlug, number, true)
			if err != nil {
				return 0, err
			}
			if err := prRevalidate(e, view, number, args.SHA, target, args.Branch); err != nil {
				return 0, err
			}
			title, err = trustedPRTitle(strValue(view, "title"))
			if err != nil {
				return 0, err
			}
		}
		subject := prSubject(method, subjectMode, phase, args.Branch, title)
		view, mergeSHA, err = prMergeAndReadback(e, args, repo, repoSlug, number, target, method, subject)
		if err != nil {
			return 0, err
		}
	}
	payload := attachMissionID(e, map[string]any{
		"phase": phase, "branch": args.Branch, "sha": args.SHA, "target": target,
		"approved_by": "owner", "merge_sha": mergeSHA, "pr_number": number,
		"pr_url": strValue(view, "url"), "checks": audit,
	}, resumed)
	if err := postMergeAudit(e, project, payload, fmt.Sprintf("PR #%d merged as %s; re-run the same jaxflow merge to resume", number, mergeSHA), false); err != nil {
		return 0, err
	}
	syncLocalTarget(e, repo, target)
	if !strings.HasPrefix(args.Branch, "release/") {
		cleanupMergedWorktree(e, repo, branchWorktreePath(e.AllowlistRoot, project, args.Branch, true), args.Branch, "")
	}
	if strings.HasPrefix(args.Branch, "release/") {
		pruneReleaseBranchCheckpoints(e, repo, project, args.Branch)
	} else {
		pruneCheckpointsForBranch(e, repo, args.Branch)
	}
	outcome := fmt.Sprintf("merged %s via PR #%d (%s)", mergeSHA, number, strValue(view, "url"))
	return recordMergeStatus(e, repo, caller, target, startedAt, outcome, audit, args.Checks, ""), nil
}
