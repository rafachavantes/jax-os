package flow

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var specLineRe = regexp.MustCompile("(?im)^\\**Spec:\\**\\s*`?([^`\\n]+)`?")

var headingRe = regexp.MustCompile(`(?m)^(#{1,6})[ \t]+(.+?)[ \t]*$`)

func planPathDefect(planPath, allowlistRoot string) string {
	if planPath == "" {
		return "path-outside-allowlist"
	}
	if IsSecretPath(planPath) {
		return "secret-detected"
	}
	info, err := os.Stat(planPath)
	if err != nil || !info.Mode().IsRegular() || !Contained(planPath, allowlistRoot) {
		return "path-outside-allowlist"
	}
	return ""
}

func splitSpecFragment(raw string) (string, string) {
	idx := strings.LastIndexByte(raw, '#')
	if idx < 0 {
		return raw, ""
	}
	fragment := strings.TrimSpace(raw[idx+1:])
	if fragment == "" || strings.Contains(fragment, "..") {
		return raw, ""
	}
	return raw[:idx], fragment
}

func findHeading(text, fragment string) bool {
	for _, match := range headingRe.FindAllStringSubmatch(text, -1) {
		if strings.TrimSpace(match[2]) == fragment {
			return true
		}
	}
	return false
}

// resolveHandoffSpecPath resolves the plan's declared **Spec:** line to its original file.
func resolveHandoffSpecPath(planText, planDest, worktree, allowlistRoot string) (string, string) {
	match := specLineRe.FindStringSubmatch(planText)
	if match == nil {
		return planDest, ""
	}
	raw := strings.TrimSpace(match[1])
	pathPart, fragment := splitSpecFragment(raw)
	candidate, err := canonicalizeTarget(pathPart, allowlistRoot)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", refusal.Code
		}
		return "", "path-outside-allowlist"
	}
	if IsSecretPath(candidate) {
		return "", "secret-detected: " + candidate
	}
	info, statErr := os.Stat(candidate)
	if statErr != nil || !info.Mode().IsRegular() {
		return "", "spec-reference-invalid"
	}
	if fragment == "" {
		return candidate, ""
	}
	rawDoc, readErr := os.ReadFile(candidate)
	if readErr != nil {
		return "", "spec-reference-invalid"
	}
	if !findHeading(string(rawDoc), fragment) {
		return "", "spec-fragment-not-found"
	}
	return candidate + "#" + fragment, ""
}

func resolveReviewRange(e *Env, repo, worktree, branch string, builderManifest map[string]any) (string, string, error) {
	head := e.run([]string{"git", "rev-parse", "HEAD"}, worktree)
	headSHA := ""
	if head.Code == 0 {
		headSHA = strings.TrimSpace(head.Stdout)
	}
	baseSHA := ""
	recorded := strValue(builderManifest, "base_sha")
	if recorded != "" {
		why := ""
		if !isHexSHA(recorded) {
			why = "not a 40-hex SHA"
		} else if e.run([]string{"git", "merge-base", "--is-ancestor", recorded, "HEAD"}, worktree).Code != 0 {
			why = "not an ancestor of HEAD"
		} else {
			baseSHA = recorded
		}
		if why != "" {
			e.printLine("hint: recorded build base %s unusable (%s); reviewing merge-base..HEAD\n", recorded, why)
		}
	}
	if baseSHA == "" {
		base := e.run([]string{"git", "merge-base", branch, DefaultBranch(e, repo)}, worktree)
		if base.Code == 0 {
			baseSHA = strings.TrimSpace(base.Stdout)
		}
	}
	if !isHexSHA(baseSHA) || !isHexSHA(headSHA) {
		return "", "", Refuse("reviewer-head-mismatch")
	}
	return baseSHA, headSHA, nil
}

func validateSinceChain(e *Env, chain []map[string]any, branch, currentMergeBase, worktree string) string {
	for i, node := range chain {
		if strValue(node, "target") != branch || strValue(node, "builder_target") != branch {
			return "since-lineage-mismatch"
		}
		if strValue(node, "contract_status") != "ok" || !reviewerVerdicts[strValue(node, "verdict")] {
			return "since-not-terminal"
		}
		baseSHA, headSHA := strValue(node, "base_sha"), strValue(node, "head_sha")
		if baseSHA == "" || headSHA == "" {
			return "since-chain-broken"
		}
		if e.run([]string{"git", "merge-base", "--is-ancestor", baseSHA, headSHA}, worktree).Code != 0 {
			return "since-ancestry-broken"
		}
		if i == 0 {
			if baseSHA != currentMergeBase {
				return "since-root-stale"
			}
		} else if baseSHA != strValue(chain[i-1], "head_sha") {
			return "since-continuity-broken"
		}
	}
	return ""
}

func resolveSince(e *Env, args ReviewArgs, repo, worktree, branch, dbPath, headSHA, baseSHA string) (string, string, string, error) {
	if args.Since == "" {
		return "", "", baseSHA, nil
	}
	l, err := openRO(dbPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return "", "", "", refusal
		}
		return "", "", "", Refuse("since-chain-missing", "hint: chain unreadable; run a full review instead")
	}
	chain, kind, badRunID := l.ReviewChain(repo, args.Since)
	_ = l.Close()
	if kind != "" {
		return "", "", "", Refuse("since-chain-"+kind, "hint: chain walk failed at "+badRunID+" ("+kind+"); run a full review instead")
	}
	target := chain[len(chain)-1]
	targetHead := strValue(target, "head_sha")
	if targetHead == "" {
		return "", "", "", Refuse("since-chain-broken", "hint: "+strValue(target, "run_id")+" has no head_sha; run a full review instead")
	}
	if e.run([]string{"git", "merge-base", "--is-ancestor", targetHead, headSHA}, worktree).Code != 0 {
		return "", "", "", Refuse("since-not-ancestor", "hint: the --since target's head_sha is not an ancestor of HEAD; run a full review instead")
	}
	if lockError := validateSinceChain(e, chain, branch, baseSHA, worktree); lockError != "" {
		return "", "", "", Refuse(lockError, "hint: run a full review instead")
	}
	return args.Since, strValue(target, "verdict"), targetHead, nil
}

func preflightDiff(e *Env, worktree, builderRunID, project, phase, runtime, baseSHA, headSHA, specDest, planPath, testsPath, dbPath string) error {
	stubPath := filepath.Join(worktree, ".local", "runs", builderRunID+"-diff-handoff-stub.txt")
	if err := os.MkdirAll(filepath.Dir(stubPath), 0o700); err != nil {
		return Refuse("dispatch-failed", "hint: "+bound(err.Error(), 200))
	}
	content := "diff: " + baseSHA + ".." + headSHA + "\npaths:\n  spec: " + specDest + "\n  plan: " + planPath + "\n  test-output: " + testsPath + "\n"
	if err := os.WriteFile(stubPath, []byte(content), 0o644); err != nil {
		return Refuse("dispatch-failed", "hint: "+bound(err.Error(), 200))
	}
	defer func() { _ = os.Remove(stubPath) }()
	err := Preflight(e, PreflightArgs{
		Role: "reviewer", Project: project, Phase: phase, Repo: worktree,
		Runtime: runtime, PromptFile: stubPath,
	}, PreflightOptions{AllowUntracked: true, SkipHandoff: false, DBPath: dbPath})
	if err != nil {
		return mapPreflightRefusal(err)
	}
	return checkDiffSecrets(e, worktree, baseSHA, headSHA)
}

func diffManifests(e *Env, args ReviewArgs, repo, worktree, project, phase, branch, builderRunID, baseSHA, headSHA, testsPath, caller, callerSession, callerPane, model, effort, runtime, fallback, runID, session, planPath, specDest string, verifyField, guardInfo map[string]any, sinceRunID, sinceVerdict string) (map[string]any, map[string]any) {
	manifest := map[string]any{
		"kind": "diff", "role": "reviewer", "project": project, "phase": phase,
		"repo": repo, "worktree": worktree, "target": branch,
		"builder_run_id": builderRunID, "base_sha": baseSHA, "head_sha": headSHA,
		"tests_path": testsPath, "caller": caller, "caller_session": callerSession,
		"model": model, "effort": effort, "runtime": runtime, "run_id": runID,
		"session": session, "no_callback": noCallback(args.NoCallback, caller), "focus": args.Focus,
		"threat_model": threatModelFor(e, repo),
		"plan_path":    planPath, "spec_path": specDest,
		"dispatch_start": "", "verify": verifyField, "guard": guardInfo,
		"full_reason": args.Full,
	}
	if sinceRunID != "" {
		manifest["since_review_run_id"] = sinceRunID
		manifest["since_verdict"] = sinceVerdict
	}
	if fallback != "" {
		manifest["fallback"] = fallback
	}
	started := map[string]any{
		"phase": phase, "runtime": runtime, "kind": "diff", "target": branch,
		"caller": caller, "caller_session": callerSession, "model": model, "effort": effort,
		"session": session, "repo": repo, "builder_run_id": builderRunID,
	}
	if callerPane != "" {
		started["caller_pane"] = callerPane
	}
	return manifest, started
}
