package flow

import (
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	defaultReviewerClaudeModel  = "sonnet"
	defaultReviewerClaudeEffort = "xhigh"
	defaultReviewerCodexModel   = "gpt-5.6-luna"
	defaultReviewerCodexEffort  = "xhigh"
	defaultReviewerAgyModel     = "gemini-4-neon"
	defaultReviewerAgyEffort    = "high"
)

var projectRe = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,63}$`)

var phaseTokenRe = regexp.MustCompile(`^[A-Za-z0-9._-]{1,64}$`)

var diffLineRe = regexp.MustCompile(`^diff: ([0-9a-f]{40})\.\.([0-9a-f]{40})$`)

var builderRuntimes = map[string]bool{
	"opencode-builder": true, "opencode-grok": true, "opencode-deepseek": true,
}

var reviewerRuntimes = map[string]bool{"codex": true, "claude": true, "agy": true}

var reviewerEfforts = map[string]map[string]bool{
	"claude": {"low": true, "medium": true, "high": true, "xhigh": true, "max": true},
	"codex":  {"minimal": true, "low": true, "medium": true, "high": true, "xhigh": true},
	"agy":    {"low": true, "medium": true, "high": true, "xhigh": true},
}

// PreflightArgs carries the identity fields the shared preflight validates.
type PreflightArgs struct {
	Role       string
	Project    string
	Phase      string
	Repo       string
	Runtime    string
	PromptFile string
	Callback   string
}

// PreflightOptions toggles the caller-specific preflight checks.
type PreflightOptions struct {
	AllowUntracked    bool
	AllowTrackedDirty bool
	RequireFeatBranch bool
	SkipHandoff       bool
	SkipGit           bool
	DBPath            string
}

// DefaultBranch mirrors jaxflow_run._default_branch.
func DefaultBranch(e *Env, repo string) string {
	origin := e.run([]string{"git", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"}, repo)
	if origin.Code == 0 {
		if value := strings.TrimSpace(origin.Stdout); value != "" {
			parts := strings.Split(value, "/")
			return parts[len(parts)-1]
		}
	}
	for _, name := range []string{"main", "master"} {
		probe := e.run([]string{"git", "show-ref", "--verify", "--quiet", "refs/heads/" + name}, repo)
		if probe.Code == 0 {
			return name
		}
	}
	return "main"
}

// Preflight performs the repository/branch/role/evidence checks a dispatch needs.
func Preflight(e *Env, args PreflightArgs, opts PreflightOptions) error {
	repo, err := filepath.Abs(args.Repo)
	if err != nil {
		return Refuse("not-a-git-toplevel")
	}
	repo = ResolveLoose(repo)
	if !projectRe.MatchString(args.Project) {
		return Refuse("malformed-project")
	}
	if !phaseTokenRe.MatchString(args.Phase) {
		return Refuse("malformed-phase")
	}
	switch args.Role {
	case "builder":
		if !builderRuntimes[args.Runtime] {
			return Refuse("runtime-not-allowed")
		}
	case "reviewer":
		if !reviewerRuntimes[args.Runtime] {
			return Refuse("runtime-not-allowed")
		}
	default:
		return Refuse("role-not-allowed")
	}

	if !opts.SkipGit {
		top := e.run([]string{"git", "rev-parse", "--show-toplevel"}, repo)
		if top.Code != 0 || ResolveLoose(strings.TrimSpace(top.Stdout)) != repo {
			return Refuse("repo-not-git-toplevel")
		}
		status := e.run([]string{"git", "status", "--porcelain", "--untracked-files=all"}, repo)
		if status.Code != 0 {
			return Refuse("dirty-tree")
		}
		dirtyLines := nonEmptyLines(status.Stdout)
		if opts.AllowTrackedDirty {
			// Validated resume: tracked and untracked changes match the checkpoint fingerprint.
		} else if opts.AllowUntracked {
			for _, line := range dirtyLines {
				if !strings.HasPrefix(line, "??") {
					return Refuse("dirty-tracked-tree")
				}
			}
		} else if len(dirtyLines) > 0 {
			return Refuse("dirty-tree")
		}
		branch := strings.TrimSpace(e.run([]string{"git", "branch", "--show-current"}, repo).Stdout)
		if branch == "" {
			return Refuse("detached-head")
		}
		mainBranch := DefaultBranch(e, repo)
		if args.Role == "builder" {
			if branch == mainBranch || branch == "main" || branch == "master" {
				return Refuse("builder-on-default-branch")
			}
			if opts.RequireFeatBranch && branch != "feat/"+args.Phase {
				return Refuse("builder-branch-must-be-feat-phase")
			}
		}

		ignore := e.run([]string{"git", "check-ignore", "-q", ".local/probe"}, repo)
		if ignore.Code != 0 {
			e.printErr("warning: .local/ is not gitignored\n")
		}
	}

	if args.Callback != "" {
		panes := e.run([]string{"tmux", "list-panes", "-a", "-F", "#{session_name}:#{window_index}.#{pane_index}"}, repo)
		found := false
		if panes.Code == 0 {
			for _, line := range nonEmptyLines(panes.Stdout) {
				if line == args.Callback {
					found = true
					break
				}
			}
		}
		if !found {
			return Refuse("stale-callback")
		}
	}

	if args.Role == "reviewer" && !opts.SkipHandoff {
		if args.PromptFile == "" {
			return Refuse("reviewer-handoff-required")
		}
		raw, readErr := os.ReadFile(args.PromptFile)
		if readErr != nil {
			return Refuse("reviewer-handoff-malformed")
		}
		parsed, parseErr := ParseReviewerHandoff(string(raw))
		if parseErr != nil {
			return Refuse("reviewer-handoff-malformed")
		}
		reportsRoot := filepath.Join(repo, ".local", "reports")
		if _, evidenceErr := ValidateReviewerEvidence(parsed.TestOutput, reportsRoot); evidenceErr != nil {
			return Refuse(evidenceErr.Error())
		}
		dbPath := opts.DBPath
		if dbPath == "" {
			dbPath = e.DBPath
		}
		if !ReviewerHeadMatches(e, dbPath, parsed.BuilderRunID, parsed.HeadSHA, repo) {
			return Refuse("reviewer-head-mismatch")
		}
	}
	return nil
}

func nonEmptyLines(text string) []string {
	var out []string
	for _, line := range strings.Split(text, "\n") {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

// ReviewerHandoff is the grammar block a diff-review handoff must carry.
type ReviewerHandoff struct {
	BaseSHA      string
	HeadSHA      string
	TestOutput   string
	BuilderRunID string
}

// ParseReviewerHandoff parses the strict `diff:`/`paths:` grammar.
func ParseReviewerHandoff(text string) (ReviewerHandoff, error) {
	lines := strings.Split(text, "\n")
	var diffIndices, pathIndices []int
	for i, line := range lines {
		if strings.HasPrefix(line, "diff:") {
			diffIndices = append(diffIndices, i)
		}
		if line == "paths:" {
			pathIndices = append(pathIndices, i)
		}
	}
	if len(diffIndices) != 1 || len(pathIndices) != 1 {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	diffLine := lines[diffIndices[0]]
	if diffLine != strings.TrimLeft(diffLine, " \t") {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	matched := diffLineRe.FindStringSubmatch(diffLine)
	if matched == nil {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	var block []string
	for _, line := range lines[pathIndices[0]+1:] {
		if strings.HasPrefix(line, "  ") {
			block = append(block, line)
			continue
		}
		if strings.TrimSpace(line) == "" {
			continue
		}
		break
	}
	var tests []string
	for _, line := range block {
		if strings.HasPrefix(line, "  test-output:") {
			tests = append(tests, line)
		}
	}
	if len(tests) != 1 {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	var outside []string
	for _, line := range lines {
		if strings.Contains(line, "test-output:") && line != tests[0] {
			outside = append(outside, line)
		}
	}
	if len(outside) != 0 {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	path := ""
	if idx := strings.Index(tests[0], ": "); idx >= 0 {
		path = tests[0][idx+2:]
	}
	if !strings.HasPrefix(path, "/") || path != strings.TrimSpace(path) {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	name := filepath.Base(path)
	if !strings.HasSuffix(name, ".tests.txt") || name == ".tests.txt" {
		return ReviewerHandoff{}, fmt.Errorf("handoff malformed")
	}
	return ReviewerHandoff{
		BaseSHA:      matched[1],
		HeadSHA:      matched[2],
		TestOutput:   path,
		BuilderRunID: strings.TrimSuffix(name, ".tests.txt"),
	}, nil
}

// ValidateReviewerEvidence validates the build's recorded test-output file.
func ValidateReviewerEvidence(testOutput, reportsRoot string) (string, error) {
	info, err := os.Lstat(testOutput)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return "", Refuse("reviewer-evidence-invalid")
	}
	root := ResolveLoose(reportsRoot)
	resolved := ResolveLoose(testOutput)
	if !Contained(resolved, root) {
		return "", Refuse("reviewer-evidence-escapes")
	}
	if info.Size() == 0 {
		return "", Refuse("reviewer-evidence-empty")
	}
	return resolved, nil
}

// ReviewerHeadMatches is true when the builder finished at the expected head (or an
// ancestor of it, when repo is given).
func ReviewerHeadMatches(e *Env, dbPath, builderRunID, expectedHead, repo string) bool {
	if !core.RunIDRe.MatchString(builderRunID) || !isHexSHA(expectedHead) {
		return false
	}
	if _, err := os.Stat(dbPath); err != nil {
		return false
	}
	l, err := openRO(dbPath)
	if err != nil {
		return false
	}
	defer func() { _ = l.Close() }()
	var raw sql.NullString
	err = l.db.QueryRow(
		`SELECT f.payload FROM workflow_run_state r JOIN workflow_events f ON f.id = r.latest_finish_id
		 WHERE r.run_id = ? AND f.role = 'builder' ORDER BY f.id DESC LIMIT 1`,
		builderRunID,
	).Scan(&raw)
	if err != nil || !raw.Valid {
		return false
	}
	head := strValue(decodePayload(raw.String), "head_sha")
	if !isHexSHA(head) {
		return false
	}
	if head == expectedHead {
		return true
	}
	if repo == "" {
		return false
	}
	ancestor := e.run([]string{"git", "merge-base", "--is-ancestor", head, expectedHead}, repo)
	return ancestor.Code == 0
}
