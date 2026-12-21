package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const ghPRViewFields = "number,url,state,headRefOid,headRefName,baseRefName,mergeable,mergeCommit"

var githubRemoteRe = regexp.MustCompile(`^(?:git@github\.com:|https://github\.com/)([^/\s]+)/([^/\s]+?)(?:\.git)?/?$`)

var ghPRURLRe = regexp.MustCompile(`^https://github\.com/[^/\s]+/[^/\s]+/pull/([0-9]+)\s*$`)

func gitRead(e *Env, repo string, argv []string, shape string) (string, bool) {
	result := e.run(argv, repo)
	out := strings.TrimSpace(result.Stdout)
	if result.Code != 0 || out == "" {
		return "", false
	}
	if shape != "" {
		if !regexp.MustCompile(shape).MatchString(out) {
			return "", false
		}
	}
	return out, true
}

func requireToplevel(e *Env, cwd string, strict bool) (string, error) {
	argv := []string{"git", "rev-parse", "--show-toplevel"}
	result := e.run(argv, cwd)
	top := strings.TrimSpace(result.Stdout)
	valid := result.Code == 0
	if strict {
		info, err := os.Stat(top)
		valid = top != "" && filepath.IsAbs(top) && err == nil && info.IsDir()
	}
	if !valid {
		return "", Refuse("not-a-git-toplevel")
	}
	return ResolveLoose(top), nil
}

func isStrictDescendant(e *Env, repo, base, head string) bool {
	if !isHexSHA(base) || !isHexSHA(head) || base == head {
		return false
	}
	ancestor := e.run([]string{"git", "merge-base", "--is-ancestor", base, head}, repo)
	return ancestor.Code == 0
}

func isRegisteredWorktree(e *Env, repo, worktree, branch string) bool {
	listed := e.run([]string{"git", "worktree", "list", "--porcelain"}, repo)
	if listed.Code != 0 {
		return false
	}
	current := ""
	for _, line := range strings.Split(listed.Stdout, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			current = strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
		} else if strings.HasPrefix(line, "branch ") && current != "" {
			ref := strings.TrimSpace(strings.TrimPrefix(line, "branch "))
			if ref == "refs/heads/"+branch && ResolveLoose(current) == ResolveLoose(worktree) {
				return true
			}
		}
	}
	return false
}

func statusTracked(e *Env, cwd string) RunResult {
	return e.run([]string{"git", "status", "--porcelain", "--untracked-files=no"}, cwd)
}

func githubRepoSlug(e *Env, repo string) (string, error) {
	remote, ok := gitRead(e, repo, []string{"git", "remote", "get-url", "origin"}, "")
	if !ok {
		return "", Refuse("github-unreachable")
	}
	m := githubRemoteRe.FindStringSubmatch(remote)
	if m == nil {
		return "", Refuse("github-unreachable")
	}
	return m[1] + "/" + m[2], nil
}

func ghPRView(e *Env, repo, repoSlug string, number int, includeTitle bool) (map[string]any, error) {
	fields := ghPRViewFields
	if includeTitle {
		fields += ",title"
	}
	result := e.run([]string{"gh", "pr", "view", strconv.Itoa(number), "--repo", repoSlug, "--json", fields}, repo)
	if result.Code != 0 {
		return nil, Refuse("github-unreachable")
	}
	var view map[string]any
	if err := json.Unmarshal([]byte(result.Stdout), &view); err != nil {
		return nil, Refuse("github-unreachable")
	}
	return view, nil
}

func resolvePRNumber(e *Env, repo, repoSlug, branch, base string) (int, bool, error) {
	listed := e.run([]string{"gh", "pr", "list", "--repo", repoSlug, "--head", branch, "--base", base, "--state", "all", "--json", "number"}, repo)
	if listed.Code != 0 {
		return 0, false, Refuse("github-unreachable")
	}
	var matches []map[string]any
	if err := json.Unmarshal([]byte(strings.TrimSpace(listed.Stdout)), &matches); err != nil {
		if strings.TrimSpace(listed.Stdout) == "" {
			return 0, false, nil
		}
		return 0, false, Refuse("github-unreachable")
	}
	if len(matches) > 1 {
		return 0, false, Refuse("pr-ambiguous")
	}
	if len(matches) == 0 {
		return 0, false, nil
	}
	value, ok := matches[0]["number"].(float64)
	if !ok {
		return 0, false, Refuse("github-unreachable")
	}
	return int(value), true, nil
}

func lookupRecordedPR(e *Env, project string, match func(map[string]any) bool) (map[string]any, error) {
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return nil, refusal
		}
		return nil, nil
	}
	defer func() { _ = l.Close() }()
	payload, err := l.findOpenedPR(project, match)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return nil, refusal
		}
		return nil, nil
	}
	return payload, nil
}

func findRecordedPR(e *Env, project, branch string) (map[string]any, error) {
	return lookupRecordedPR(e, project, func(m map[string]any) bool {
		return strValue(m, "branch") == branch
	})
}

func findLatestReleasePR(e *Env, project, repoSlug string) (map[string]any, error) {
	return lookupRecordedPR(e, project, func(m map[string]any) bool {
		return strValue(m, "kind") == "release" && strValue(m, "repo") == repoSlug
	})
}

func latestBuilderAttempt(e *Env, project, repo, branch string) (string, error) {
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", nil
	}
	defer func() { _ = l.Close() }()
	runID, err := l.LatestBuilderAttempt(project, repo, branch)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal
		}
		return "", nil
	}
	return runID, nil
}

func refuseNonterminalBuilder(e *Env, project, repo, branch string) error {
	latest, err := latestBuilderAttempt(e, project, repo, branch)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return refusal
		}
		return nil
	}
	if latest == "" {
		return nil
	}
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return refusal
		}
		return nil
	}
	defer func() { _ = l.Close() }()
	finished, err := l.HasFinished(latest)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return refusal
		}
		return nil
	}
	if !finished {
		return Refuse("resume-ineligible")
	}
	return nil
}
