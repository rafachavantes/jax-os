package flow

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// DocReviewTestMarker is the evidence-of-is written for a doc review.
const DocReviewTestMarker = "No test/build command was required by this handoff.\n"

// ReviewerPromptPreamble keeps reviewers answering with nothing but the report.
const ReviewerPromptPreamble = "Reply in English. Your entire reply MUST be the report described below, in the " +
	"contract's format with frontmatter first, and nothing else: no preamble, no " +
	"questions, no offers to edit. This is a read-only review, not a conversation.\n\n"

var threatModelHeadingRe = regexp.MustCompile(`(?im)^##[ \t]+Threat model\b.*$`)

var threatModelModeRe = regexp.MustCompile(`(?im)^[ \t]*mode:[ \t]*(\S+)[ \t]*$`)

var nextHeadingRe = regexp.MustCompile(`(?m)^##[ \t]`)

var threatModelLines = map[string]string{
	"internal-single-user": "threat-model: internal-single-user — hostile local writer out of scope; traversal, symlink escape and secrets in scope.",
	"public-app":           "threat-model: public-app — untrusted users reach this app; full OWASP scope.",
}

// ParseThreatModel extracts the `## Threat model` mode, or "".
func ParseThreatModel(text string) string {
	heading := threatModelHeadingRe.FindStringIndex(text)
	if heading == nil {
		return ""
	}
	tail := text[heading[1]:]
	block := tail
	if boundary := nextHeadingRe.FindStringIndex(tail); boundary != nil {
		block = tail[:boundary[0]]
	}
	mode := threatModelModeRe.FindStringSubmatch(block)
	if mode == nil {
		return ""
	}
	value := strings.ToLower(mode[1])
	if _, ok := threatModelLines[value]; !ok {
		return ""
	}
	return value
}

func threatModelFor(e *Env, repo string) string {
	raw, err := os.ReadFile(filepath.Join(repo, "AGENTS.md"))
	if err != nil {
		e.printErr("jaxflow: no threat model in AGENTS.md — reviewer gets no threat-model line\n")
		return ""
	}
	mode := ParseThreatModel(string(raw))
	if mode == "" {
		e.printErr("jaxflow: no threat model in AGENTS.md — reviewer gets no threat-model line\n")
	}
	return mode
}

// ReviewArgs carries every `review` flag.
type ReviewArgs struct {
	Spec       string
	Plan       string
	Diff       string
	Focus      string
	Model      string
	Effort     string
	Phase      string
	From       string
	NoCallback bool
	Since      string
	Full       string
	Reverify   bool
}

func canonicalizeTarget(raw, allowlistRoot string) (string, error) {
	resolved := ResolveLoose(raw)
	if !Contained(resolved, allowlistRoot) {
		return "", Refuse("path-outside-allowlist")
	}
	return resolved, nil
}

// DispatchReview dispatches a `--spec` or `--plan` document review.
func DispatchReview(e *Env, args ReviewArgs) (string, error) {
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
	kind := "plan"
	rawTarget := args.Plan
	if args.Spec != "" {
		kind = "spec"
		rawTarget = args.Spec
	}
	target, err := canonicalizeTarget(rawTarget, e.AllowlistRoot)
	if err != nil {
		return "", err
	}
	if IsSecretPath(target) {
		return "", Refuse("secret-detected: " + target)
	}
	project := SlugifyProject(filepath.Base(repo))
	phase := args.Phase
	if phase == "" {
		phase = strings.TrimSuffix(filepath.Base(target), filepath.Ext(target))
	}
	selected, err := SelectReviewer(e, caller, args.Model, args.Effort)
	if err != nil {
		return "", err
	}
	if err := CheckHubCaps(map[string]any{
		"phase": phase, "target": target, "model": selected.Model,
		"effort": selected.Effort, "repo": repo,
	}); err != nil {
		return "", err
	}
	preflightErr := Preflight(e, PreflightArgs{
		Role: "reviewer", Project: project, Phase: phase, Repo: repo, Runtime: selected.Runtime,
	}, PreflightOptions{AllowUntracked: true, SkipHandoff: true})
	if preflightErr != nil {
		return "", mapPreflightRefusal(preflightErr)
	}
	runID, session, paths, err := AllocRun(e, project, kind, repo)
	if err != nil {
		return "", mapPreflightRefusal(err)
	}
	callerSession, err := RequireCallerSession(e.get, caller)
	if err != nil {
		return "", err
	}
	callerPane := e.get("TMUX_PANE")
	startedPayload := map[string]any{
		"phase": phase, "runtime": selected.Runtime, "kind": kind, "target": target,
		"caller": caller, "caller_session": callerSession, "model": selected.Model,
		"effort": selected.Effort, "session": session, "repo": repo,
	}
	if callerPane != "" {
		startedPayload["caller_pane"] = callerPane
	}
	if err := CheckHubCaps(capsFromStarted(startedPayload)); err != nil {
		return "", err
	}
	if err := os.WriteFile(paths.Tests, []byte(DocReviewTestMarker), 0o644); err != nil {
		return "", Refuse("dispatch-failed", "hint: "+bound(err.Error(), 200))
	}
	manifest := map[string]any{
		"kind": kind, "role": "reviewer", "project": project, "phase": phase,
		"repo": repo, "target": target, "caller": caller,
		"caller_session": callerSession, "model": selected.Model, "effort": selected.Effort,
		"runtime": selected.Runtime, "run_id": runID, "session": session,
		"no_callback": noCallback(args.NoCallback, caller), "focus": args.Focus,
		"threat_model":   threatModelFor(e, repo),
		"dispatch_start": ISO8601(e.now()),
	}
	if selected.Fallback != "" {
		manifest["fallback"] = selected.Fallback
	}
	dispatched, err := dispatchRun(e, dispatchParams{
		Repo: repo, Project: project, Phase: phase, Kind: kind, Role: "reviewer",
		RunID: runID, Session: session, Manifest: manifest,
		ManifestDir: manifestDir(repo, runID), StartedPayload: startedPayload,
		CleanupPaths: []string{paths.Tests},
	})
	if err != nil {
		return "", err
	}
	if selected.Fallback != "" {
		e.printLine("reviewer_runtime: %s (fallback: %s)\n", selected.Runtime, selected.Fallback)
	}
	return dispatched, nil
}

func mapPreflightRefusal(err error) error {
	if refusal, ok := asRefusal(err); ok {
		if refusal.Code == "repo-not-git-toplevel" {
			return Refuse("not-a-git-toplevel")
		}
		if refusal.Code == "builder-branch-must-be-feat-phase" {
			return Refuse("builder-branch-must-be-feat-phase")
		}
		if refusal.Code == "reviewer-handoff-required" {
			return Refuse("reviewer-handoff-required")
		}
		if refusal.Code == "reviewer-handoff-malformed" {
			return Refuse("reviewer-handoff-malformed")
		}
		if strings.HasPrefix(refusal.Code, "reviewer-evidence-") || strings.HasPrefix(refusal.Code, "reviewer-head-") {
			return Refuse("reviewer-head-mismatch")
		}
		return refusal
	}
	return Refuse(bound(err.Error(), 200))
}
