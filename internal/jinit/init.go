package jinit

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

var (
	presets        = []string{"single-branch", "single-branch-pr", "dual-branch", "dual-branch-pr", "direct"}
	stagingPresets = map[string]struct{}{"dual-branch": {}, "dual-branch-pr": {}}
	stacks         = []string{"nextjs", "python", "other"}
	hookModes      = []string{"auto", "preserve"}
	threatModels   = []string{"internal-single-user", "public-app"}
	gitignoreBase  = []string{".local/", ".jax-os/", "AGENTS.md", "CLAUDE.md", ".env*"}
	stackGitignore = map[string][]string{
		"nextjs": {"node_modules/", ".next/"},
		"python": {".venv/", "__pycache__/"},
		"other":  {},
	}
	baselineDirs = []string{
		".local/docs/specs", ".local/docs/plans", ".local/reports", ".local/scratch", ".jax-os",
	}
	reservedTopLevel = map[string]struct{}{".local": {}, ".jax-os": {}}
	ghRemoteRe       = regexp.MustCompile(`^(?:git@github\.com:|https://github\.com/)([^/\s]+)/([^/\s]+?)(?:\.git)?/?$`)
)

// Result is one external command outcome.
type Result struct {
	Stdout string
	Stderr string
	Code   int
}

// Runner runs a command; errors mean it could not be started.
type Runner func(ctx context.Context, argv []string, cwd string) (Result, error)

// Options carries injectable seams used by tests.
type Options struct {
	LookupEnv     func(string) (string, bool)
	Run           Runner
	Now           func() time.Time
	AllowlistRoot string
	JaxosHome     string
	UserHome      string
	GithubEnabled func() bool
	Stdout        io.Writer
	Stderr        io.Writer
}

type options struct {
	lookup        func(string) (string, bool)
	run           Runner
	now           func() time.Time
	allowlistRoot string
	jaxosHome     string
	userHome      string
	githubEnabled func() bool
	stdout        io.Writer
	stderr        io.Writer
}

// Run executes one jax-init invocation and returns its exit code.
func Run(args []string, opts Options) int {
	o, err := newOptions(opts)
	if err != nil {
		fmt.Fprintln(os.Stderr, "jax-init:", err)
		return 2
	}
	p, err := parseArgs(args)
	if err != nil {
		_, _ = fmt.Fprintln(o.stderr, "jax-init:", err)
		return 2
	}
	st := &state{kept: []string{}}
	pathStr := p.path
	canonical := ""
	runErr := o.execute(p, st, &pathStr, &canonical)
	if runErr != nil {
		created, ran := renderPlan(st.plan, p.dryRun)
		var head any
		if canonical != "" && !p.noGit {
			if value, ok := o.currentHead(canonical, p.dryRun); ok {
				head = value
			}
		}
		code := refusalCode(runErr)
		_, _ = fmt.Fprintf(o.stderr, "refused: %s\n", code)
		emit(o.stdout, envelope{Path: pathStr, Created: created, Kept: st.kept, Ran: ran, Refused: code, Head: head})
		return 2
	}
	created, ran := renderPlan(st.plan, p.dryRun)
	var head any
	if !p.noGit {
		if value, ok := o.currentHead(canonical, p.dryRun); ok {
			head = value
		}
	}
	emit(o.stdout, envelope{Path: pathStr, Created: created, Kept: st.kept, Ran: ran, Refused: nil, Head: head})
	return 0
}

func (o *options) execute(p *parsed, st *state, pathStr, canonical *string) error {
	if !validName(p.name) {
		return &refusal{code: "invalid-name"}
	}
	if !validCommitSubject(p.subject) {
		return &refusal{code: "invalid-commit-subject"}
	}
	if p.profileSet || p.profile != "" {
		if p.preset != "direct" {
			return &refusal{code: "profile-requires-direct"}
		}
		if strings.TrimSpace(p.profile) == "" {
			return &refusal{code: "invalid-profile"}
		}
		if err := o.validateProfile(p.profile); err != nil {
			return err
		}
	}
	if p.noGit {
		if p.preset != "direct" {
			return &refusal{code: "no-git-requires-direct"}
		}
		if p.remote {
			return &refusal{code: "no-git-remote-conflict"}
		}
		if p.hooksSet || p.subjectSet {
			return &refusal{code: "no-git-git-flag-conflict"}
		}
	}
	resolved, err := resolvePath(p.path)
	if err != nil || !containsPath(resolved, o.allowlistRoot) {
		return &refusal{code: "path-outside-allowlist"}
	}
	*canonical = resolved
	*pathStr = resolved
	if p.noGit {
		if info, statErr := os.Lstat(resolved); statErr == nil && info.IsDir() {
			if _, err := os.Lstat(filepath.Join(resolved, ".git")); err == nil || !errors.Is(err, os.ErrNotExist) {
				return &refusal{code: "path-is-git-repo"}
			}
		}
		if hasGit, err := core.HasGitAncestor(filepath.Dir(resolved)); err != nil || hasGit {
			return &refusal{code: "path-nested-in-repo"}
		}
		class, err := o.classifyTarget(resolved, true)
		if err != nil {
			return err
		}
		switch class {
		case "B":
			return &refusal{code: "path-nested-in-repo"}
		case "C":
			return &refusal{code: "path-is-git-repo"}
		case "A", "D":
			return o.executeNoGit(resolved, class, p, st)
		default:
			return &refusal{code: "command-failed"}
		}
	}
	class, err := o.classifyTarget(resolved, false)
	if err != nil {
		return err
	}
	switch class {
	case "B":
		return &refusal{code: "path-nested-in-repo"}
	case "D":
		return &refusal{code: "path-not-empty"}
	}
	repoPending := p.dryRun && class == "A"
	adopted := false
	origin := ""
	if !repoPending && class == "C" {
		if _, err := o.validateGitCommonDir(resolved); err != nil {
			return err
		}
		adopted, err = o.probeRef(resolved, "HEAD")
		if err != nil {
			return err
		}
	}
	if adopted {
		if result, runErr := o.run(context.Background(), []string{"git", "remote", "get-url", "origin"}, resolved); runErr == nil && result.Code == 0 {
			origin = strings.TrimSpace(result.Stdout)
		}
		if p.remote && origin == "" {
			return &refusal{code: "remote-failed: origin-missing"}
		}
		if isPRPreset(p.preset) {
			if origin == "" {
				return &refusal{code: "remote-failed: origin-missing"}
			}
			if !ghRemoteRe.MatchString(origin) {
				return &refusal{code: "remote-failed: origin-not-github"}
			}
		}
		if err := o.validateAdoptionPaths(resolved); err != nil {
			return err
		}
		hookPlan, planErr := o.hookPlan(resolved, p.hooks)
		if planErr != nil {
			return planErr
		}
		if hookPlan.action == "install" {
			hooksDir, err := o.gitMetadataPath(resolved,
				[]string{"git", "rev-parse", "--git-path", "hooks"}, "git rev-parse --git-path hooks")
			if err != nil {
				return err
			}
			if _, err := o.commitMsgDestination(resolved, filepath.Join(hooksDir, "commit-msg")); err != nil {
				return err
			}
		}
	}
	if err := o.setupRepo(resolved, class, p.dryRun, st); err != nil {
		return err
	}
	branch := "main"
	if !repoPending {
		branch, err = o.readBranch(resolved)
		if err != nil {
			return err
		}
	}
	if class == "C" && branch == "HEAD" {
		return &refusal{code: "detached-head"}
	}
	if p.remote && class == "C" && branch != "main" && !adopted {
		return &refusal{code: "remote-failed: branch-not-main"}
	}
	account := ""
	if p.remote && !adopted {
		if !o.githubEnabled() {
			return &refusal{code: "github-integration-disabled"}
		}
		account, err = o.freshRemoteAccount(resolved, p.dryRun, st)
		if err != nil {
			return err
		}
	}
	if err := o.bootstrapBaseline(resolved, p.name, p.stack, branch, p.preset, p.dryRun, st, p.hooks, adopted); err != nil {
		return err
	}
	if adopted {
		if origin != "" {
			st.kept = append(st.kept, "origin: "+origin)
		}
	} else if err := o.bootstrapSequence(resolved, p.preset, repoPending, p.dryRun, p.subject, st); err != nil {
		return err
	}
	if p.remote && !adopted {
		if err := o.doRemote(resolved, p.preset, p.dryRun, account, *pathStr, st); err != nil {
			return err
		}
	}
	return nil
}

func isPRPreset(preset string) bool {
	return preset == "single-branch-pr" || preset == "dual-branch-pr"
}

func (o *options) currentHead(canonical string, dryRun bool) (string, bool) {
	if dryRun {
		return "", false
	}
	result, err := o.run(context.Background(), []string{"git", "rev-parse", "HEAD"}, canonical)
	if err != nil || result.Code != 0 {
		return "", false
	}
	value := strings.TrimSpace(result.Stdout)
	return value, value != ""
}

func execRun(ctx context.Context, argv []string, cwd string) (Result, error) {
	if len(argv) == 0 {
		return Result{}, errors.New("empty command")
	}
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	if cwd != "" {
		cmd.Dir = cwd
	}
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if err != nil {
		var exitErr *exec.ExitError
		if !errors.As(err, &exitErr) {
			return Result{}, err
		}
	}
	code := 0
	if cmd.ProcessState != nil {
		code = cmd.ProcessState.ExitCode()
	}
	return Result{Stdout: stdout.String(), Stderr: stderr.String(), Code: code}, nil
}
