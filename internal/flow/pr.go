package flow

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

type PROpenArgs struct {
	Branch   string
	SHA      string
	Target   string
	Title    string
	BodyFile string
	From     string
}

type ReleaseArgs struct {
	From string
}

var shaRe = regexp.MustCompile(`^[0-9a-f]{40}$`)

func settingsGithub(e *Env) (bool, error) {
	if e.ReadSettings == nil {
		return false, nil
	}
	settings, err := e.ReadSettings()
	if err != nil {
		return false, nil
	}
	return settings.Integrations.Github, nil
}

func validateBodyFile(e *Env, raw string) (string, error) {
	if raw == "" {
		return "", nil
	}
	resolved, err := filepath.EvalSymlinks(raw)
	if err != nil {
		return "", Refuse("path-outside-allowlist")
	}
	if !Contained(resolved, e.AllowlistRoot) {
		return "", Refuse("path-outside-allowlist")
	}
	if IsSecretPath(resolved) {
		return "", Refuse("secret-detected")
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.Mode().IsRegular() {
		return "", Refuse("path-outside-allowlist")
	}
	file, err := os.Open(resolved)
	if err != nil {
		return "", Refuse("path-outside-allowlist")
	}
	_ = file.Close()
	return resolved, nil
}

func ledgerMatches(record map[string]any, number int, prURL, branch, target, sha string) bool {
	if record == nil {
		return false
	}
	recordNumber, ok := record["pr_number"].(float64)
	if !ok || int(recordNumber) != number {
		return false
	}
	return strValue(record, "pr_url") == prURL && strValue(record, "branch") == branch &&
		strValue(record, "base") == target && strValue(record, "sha") == sha
}

func openPR(e *Env, repo, project, caller, branch, sha, target, title, bodyFile, releaseSnapshot string) (map[string]any, error) {
	if _, _, err := mergeConventions(e, repo); err != nil {
		return nil, err
	}
	repoSlug, err := githubRepoSlug(e, repo)
	if err != nil {
		return nil, err
	}
	kind := "feature"
	if strings.HasPrefix(branch, "release/") {
		kind = "release"
	}
	recorded, err := findRecordedPR(e, project, branch)
	if err != nil {
		return nil, err
	}
	number := 0
	found := false
	if recorded != nil {
		if n, ok := recorded["pr_number"].(float64); ok {
			number, found = int(n), true
		}
	}
	if !found {
		n, ok, err := resolvePRNumber(e, repo, repoSlug, branch, target)
		if err != nil {
			return nil, err
		}
		number, found = n, ok
	}
	prURL := ""
	if !found {
		pushed := e.run([]string{"git", "push", "origin", sha + ":refs/heads/" + branch}, repo)
		if pushed.Code != 0 {
			return nil, Refuse("push-failed", "hint: "+bound(strings.TrimSpace(pushed.Stderr+pushed.Stdout), 200))
		}
		create := []string{"gh", "pr", "create", "--repo", repoSlug, "--head", branch, "--base", target, "--title", title}
		if bodyFile != "" {
			create = append(create, "--body-file", bodyFile)
		} else {
			create = append(create, "--fill")
		}
		created := e.run(create, repo)
		if created.Code != 0 {
			return nil, Refuse("github-unreachable", "hint: gh pr create failed: "+bound(strings.TrimSpace(created.Stderr+created.Stdout), 200))
		}
		m := ghPRURLRe.FindStringSubmatch(strings.TrimSpace(created.Stdout))
		if m == nil {
			return nil, Refuse("github-unreachable", "hint: gh pr create printed no PR URL: "+bound(created.Stdout, 200))
		}
		number, _ = strconv.Atoi(m[1])
		prURL = strings.TrimSpace(created.Stdout)
	} else {
		view, err := ghPRView(e, repo, repoSlug, number, false)
		if err != nil {
			return nil, err
		}
		prURL = strValue(view, "url")
		if strValue(view, "baseRefName") != target {
			return nil, Refuse("pr-identity-mismatch", fmt.Sprintf("hint: PR #%d's base is %q, not the approved %q", number, strValue(view, "baseRefName"), target))
		}
		if strValue(view, "headRefName") != branch {
			return nil, Refuse("pr-identity-mismatch", fmt.Sprintf("hint: PR #%d's head branch is %q, not the approved %q", number, strValue(view, "headRefName"), branch))
		}
		state := strValue(view, "state")
		if state == "CLOSED" || state == "MERGED" {
			return nil, Refuse("pr-closed", fmt.Sprintf("hint: PR #%d is %s; jaxflow never reopens one", number, strings.ToLower(state)))
		}
		headOID := strValue(view, "headRefOid")
		if headOID != sha {
			if !isStrictDescendant(e, repo, headOID, sha) {
				return nil, Refuse("pr-remote-diverged", fmt.Sprintf("hint: PR #%d's remote head %s is not an ancestor of the approved %s; force-push is never used", number, firstN(headOID, 12), firstN(sha, 12)))
			}
			pushed := e.run([]string{"git", "push", "origin", sha + ":refs/heads/" + branch}, repo)
			if pushed.Code != 0 {
				return nil, Refuse("push-failed", "hint: "+bound(strings.TrimSpace(pushed.Stderr+pushed.Stdout), 200))
			}
			e.printLine("fast-forwarded PR #%d to %s; a NEW approval is required for this sha\n", number, sha)
		} else if ledgerMatches(recorded, number, prURL, branch, target, sha) {
			e.printLine("PR #%d already open at %s; nothing to do\n", number, sha)
			return map[string]any{"number": number, "url": prURL, "repo_slug": repoSlug}, nil
		}
	}

	payload := map[string]any{
		"repo": repoSlug, "branch": branch, "sha": sha, "base": target,
		"pr_number": number, "pr_url": prURL, "kind": kind,
	}
	if releaseSnapshot != "" {
		payload["snapshot_sha"] = releaseSnapshot
	}
	event := map[string]any{
		"project": project, "role": "lead", "type": "pr-opened", "source": "deterministic",
		"emitter": "wrapper", "payload": payload,
	}
	if pane := e.get("TMUX_PANE"); regexp.MustCompile(`^%[0-9]{1,10}$`).MatchString(pane) {
		event["pane"] = pane
	}
	if _, err := e.PostEvent(event); err != nil {
		return nil, e.hubRetryRefusal(err, fmt.Sprintf("PR #%d (%s) is open on GitHub; re-run the same jaxflow pr open to resume", number, prURL))
	}
	runtime := caller
	if caller == "jaxos" {
		runtime = ""
	}
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: "pr-open", Runtime: runtime, Branch: branch,
		DispatchStart: e.now(), WorkerSummary: fmt.Sprintf("PR #%d opened: %s", number, prURL),
	})
	e.printLine("PR #%d: %s\n", number, prURL)
	return map[string]any{"number": number, "url": prURL, "repo_slug": repoSlug}, nil
}

// RunPROpen implements `pr open <branch>`.
func RunPROpen(e *Env, args PROpenArgs) (map[string]any, error) {
	cwd, err := e.Cwd()
	if err != nil {
		return nil, Refuse("not-a-git-toplevel")
	}
	repo, err := requireGitRepoAndPreset(e, cwd, true)
	if err != nil {
		return nil, err
	}
	caller, err := ResolveCaller(e.get, args.From)
	if err != nil {
		return nil, err
	}
	project := SlugifyProject(filepath.Base(repo))
	if github, _ := settingsGithub(e); !github {
		return nil, Refuse("github-integration-disabled")
	}
	if !shaRe.MatchString(args.SHA) {
		return nil, Refuse("sha-mismatch", "hint: --sha must be the full 40-character commit sha from the approval")
	}
	if !validBranchShape(args.Branch) {
		return nil, Refuse("branch-invalid", "hint: --branch must be a non-empty ref of at most 512 UTF-16 code units with no whitespace")
	}
	if !validTargetShape(args.Target) {
		return nil, Refuse("target-invalid", "hint: --target must be a literal branch name of 1-512 UTF-16 code units with no whitespace or leading dash")
	}
	if fmtResult := e.run([]string{"git", "check-ref-format", "refs/heads/" + args.Target}, repo); fmtResult.Code != 0 {
		return nil, Refuse("target-invalid", "hint: --target is not a valid branch name: "+bound(args.Target, 120))
	}
	head := e.run([]string{"git", "rev-parse", "--verify", args.Branch + "^{commit}"}, repo)
	if head.Code != 0 || strings.TrimSpace(head.Stdout) != args.SHA {
		return nil, Refuse("sha-mismatch", fmt.Sprintf("hint: %s@%s is not the approved %s", args.Branch, strings.TrimSpace(head.Stdout), args.SHA))
	}
	_, _, preset, err := resolveDeliveryTarget(e, repo)
	if err != nil {
		return nil, err
	}
	if !containsString(prPresets, preset) {
		return nil, Refuse("preset-not-pr", "hint: jaxflow pr open only works on a repo whose AGENTS.md Preset is a PR preset (`single-branch-pr` or `dual-branch-pr`)")
	}
	required, _, err := requiredTargetForBranch(e, repo, args.Branch)
	if err != nil {
		return nil, err
	}
	if args.Target != required {
		return nil, Refuse("target-mismatch", fmt.Sprintf("hint: approved target %s differs from the configured %s", bound(args.Target, 120), bound(required, 120)))
	}
	bodyFile, err := validateBodyFile(e, args.BodyFile)
	if err != nil {
		return nil, err
	}
	if err := requireCompatibleLedger(e); err != nil {
		return nil, err
	}
	return openPR(e, repo, project, caller, args.Branch, args.SHA, args.Target, args.Title, bodyFile, "")
}

// RunRelease implements `release` (dual-branch-pr only).
func RunRelease(e *Env, args ReleaseArgs) (map[string]any, error) {
	cwd, err := e.Cwd()
	if err != nil {
		return nil, Refuse("not-a-git-toplevel")
	}
	repo, err := requireGitRepoAndPreset(e, cwd, true)
	if err != nil {
		return nil, err
	}
	if github, _ := settingsGithub(e); !github {
		return nil, Refuse("github-integration-disabled")
	}
	if !Contained(repo, e.AllowlistRoot) {
		return nil, Refuse("path-outside-allowlist")
	}
	_, _, preset, err := resolveDeliveryTarget(e, repo)
	if err != nil {
		return nil, err
	}
	if !containsString(releasePresets, preset) {
		return nil, Refuse("preset-no-release")
	}
	if _, _, err := mergeConventions(e, repo); err != nil {
		return nil, err
	}
	caller, err := ResolveCaller(e.get, args.From)
	if err != nil {
		return nil, err
	}
	project := SlugifyProject(filepath.Base(repo))
	repoSlug, err := githubRepoSlug(e, repo)
	if err != nil {
		return nil, err
	}
	productionTarget, err := resolveProductionTarget(e, repo)
	if err != nil {
		return nil, err
	}
	if err := requireCompatibleLedger(e); err != nil {
		return nil, err
	}
	latest, err := findLatestReleasePR(e, project, repoSlug)
	if err != nil {
		return nil, err
	}
	if latest != nil && strings.HasPrefix(strValue(latest, "branch"), "release/") {
		number, _ := latest["pr_number"].(float64)
		view, viewErr := ghPRView(e, repo, repoSlug, int(number), false)
		if viewErr == nil && strValue(view, "state") == "OPEN" &&
			strValue(view, "baseRefName") == productionTarget &&
			strValue(view, "headRefOid") == strValue(latest, "snapshot_sha") {
			e.printLine("reusing PR #%v (%s) -- snapshot %s\n", latest["pr_number"], strValue(latest, "pr_url"), strValue(latest, "snapshot_sha"))
			return map[string]any{
				"number": latest["pr_number"], "url": strValue(latest, "pr_url"),
				"snapshot_sha": strValue(latest, "snapshot_sha"), "branch": strValue(latest, "branch"),
			}, nil
		}
	}
	deliveryTarget, _, _, err := resolveDeliveryTarget(e, repo)
	if err != nil {
		return nil, err
	}
	fetched := e.run([]string{"git", "fetch", "origin", deliveryTarget}, repo)
	if fetched.Code != 0 {
		return nil, Refuse("github-unreachable", "hint: git fetch origin "+deliveryTarget+" failed: "+bound(strings.TrimSpace(fetched.Stderr+fetched.Stdout), 200))
	}
	snapshot, ok := gitRead(e, repo, []string{"git", "rev-parse", "--verify", "origin/" + deliveryTarget + "^{commit}"}, `^[0-9a-f]{40}$`)
	if !ok {
		return nil, Refuse("github-unreachable", "hint: origin/"+deliveryTarget+" does not resolve to a commit after fetch")
	}
	date := e.now().Format("2006-01-02")
	branch := "release/" + date + "-staging-promotion"
	suffix := 1
	releaseBranchTaken := func(candidate string) bool {
		for _, ref := range []string{"refs/heads/" + candidate, "refs/remotes/origin/" + candidate} {
			if found, ok := gitRead(e, repo, []string{"git", "rev-parse", "--verify", ref}, `^[0-9a-f]{40}$`); ok && found != snapshot {
				return true
			}
		}
		return false
	}
	for releaseBranchTaken(branch) {
		suffix++
		branch = fmt.Sprintf("release/%s-staging-promotion-%d", date, suffix)
	}
	updated := e.run([]string{"git", "update-ref", "refs/heads/" + branch, snapshot}, repo)
	if updated.Code != 0 {
		return nil, Refuse("merge-failed", "hint: could not create local ref "+branch+": "+bound(strings.TrimSpace(updated.Stderr+updated.Stdout), 200))
	}
	result, err := openPR(e, repo, project, caller, branch, snapshot, productionTarget,
		"Release: "+deliveryTarget+" promotion "+date, "", snapshot)
	if err != nil {
		return nil, err
	}
	result["snapshot_sha"] = snapshot
	result["branch"] = branch
	return result, nil
}

func validBranchShape(branch string) bool {
	if branch == "" || strings.ContainsAny(branch, " \t\r\n") {
		return false
	}
	n := coreUTF16Len(branch)
	return n >= 1 && n <= 512
}

func validTargetShape(target string) bool {
	if target == "" || strings.HasPrefix(target, "-") || strings.ContainsAny(target, " \t\r\n") {
		return false
	}
	n := coreUTF16Len(target)
	return n >= 1 && n <= 512
}

func coreUTF16Len(s string) int {
	n := 0
	for _, r := range s {
		if r > 0xFFFF {
			n += 2
		} else {
			n++
		}
	}
	return n
}
