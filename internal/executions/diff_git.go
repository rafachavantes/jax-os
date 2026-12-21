package executions

import (
	"context"
	"errors"
	"strings"

	"github.com/rafachavantes/jax-os/internal/host"
)

// --- Safe read-only Git command helpers -------------------------------------

func diffGitEnv(dirs *validatedGitDirs) []string {
	env := []string{
		"GIT_OPTIONAL_LOCKS=0",
		"GIT_TERMINAL_PROMPT=0",
		"GIT_NO_LAZY_FETCH=1",
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CONFIG_GLOBAL=/dev/null",
		"GIT_ATTR_NOSYSTEM=1",
	}
	if dirs != nil {
		env = append(env,
			"GIT_COMMON_DIR="+dirs.gitCommonDir,
			"GIT_OBJECT_DIRECTORY="+dirs.objectsDir,
		)
	}
	return env
}

func diffGitAgnosticCommand(maxBytes int64, args ...string) host.Command {
	return host.Command{
		Name:             "git",
		Args:             args,
		Timeout:          diffGitTimeout,
		MaxBytes:         maxBytes,
		LocaleC:          true,
		StripEnvPrefixes: []string{"GIT_"},
		Env:              diffGitEnv(nil),
	}
}

func diffGitCommand(dirs validatedGitDirs, maxBytes int64, args ...string) host.Command {
	fullArgs := make([]string, 0, 23+len(args))
	fullArgs = append(fullArgs,
		"--bare",
		"--git-dir="+dirs.gitDir,
		"--no-replace-objects",
		"-c", "core.quotePath=false",
		"-c", "core.fsmonitor=false",
		"-c", "core.untrackedCache=false",
		"-c", "core.hooksPath=/dev/null",
		"-c", "core.attributesFile=/dev/null",
		"-c", "diff.external=",
		"-c", "diff.textconv=",
		"-c", "diff.orderFile=/dev/null",
		"-c", "diff.renameLimit=1000",
		"-c", "core.autocrlf=false",
	)
	fullArgs = append(fullArgs, args...)
	return host.Command{
		Name:             "git",
		Args:             fullArgs,
		Timeout:          diffGitTimeout,
		MaxBytes:         maxBytes,
		LocaleC:          true,
		StripEnvPrefixes: []string{"GIT_"},
		Env:              diffGitEnv(&dirs),
	}
}

func isFatalRunnerErr(err error) bool {
	return errors.Is(err, host.ErrTimeout) ||
		errors.Is(err, host.ErrOutputCapExceeded) ||
		errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, context.Canceled)
}

func gitExecErr(err error) error {
	switch {
	case errors.Is(err, host.ErrTimeout), errors.Is(err, context.DeadlineExceeded):
		return errors.New("git command timed out")
	case errors.Is(err, context.Canceled):
		return errors.New("git command canceled")
	case errors.Is(err, host.ErrOutputCapExceeded):
		return errors.New("diff-output-too-large")
	default:
		return errors.New("git repository read failed")
	}
}

func (s *DiffService) validateRefFormats(ctx context.Context, q DiffQuery) error {
	if q.RunID != "" {
		return nil
	}
	if q.Branch != "" {
		res, err := s.runner.Run(ctx, diffGitAgnosticCommand(diffMetaMaxBytes, "check-ref-format", "refs/heads/"+q.Branch))
		if err != nil || res.ExitCode != 0 {
			if isFatalRunnerErr(err) || res.ExitCode != 1 {
				return gitExecErr(err)
			}
			return errInvalidParams
		}
	}
	if q.Base != "" {
		res, err := s.runner.Run(ctx, diffGitAgnosticCommand(diffMetaMaxBytes, "check-ref-format", "--allow-onelevel", q.Base))
		if err != nil || res.ExitCode != 0 {
			if isFatalRunnerErr(err) || res.ExitCode != 1 {
				return gitExecErr(err)
			}
			return errInvalidParams
		}
	}
	return nil
}

func (s *DiffService) checkAttrSourceSupport(ctx context.Context) (bool, error) {
	for {
		s.attrMu.Lock()
		if s.attrChecked {
			ok := s.attrOK
			s.attrMu.Unlock()
			return ok, nil
		}
		if s.attrFlight != nil {
			flight := s.attrFlight
			s.attrMu.Unlock()
			select {
			case <-flight.done:
				if flight.err != nil && ctx.Err() == nil && errors.Is(flight.rawErr, context.Canceled) {
					continue
				}
				return flight.ok, flight.err
			case <-ctx.Done():
				return false, gitExecErr(ctx.Err())
			}
		}
		if err := ctx.Err(); err != nil {
			s.attrMu.Unlock()
			return false, gitExecErr(err)
		}
		flight := &attrProbeFlight{done: make(chan struct{})}
		s.attrFlight = flight
		s.attrMu.Unlock()

		res, err := s.runner.Run(ctx, diffGitAgnosticCommand(diffMetaMaxBytes, "--attr-source="+diffEmptyTreeAttrSource, "--version"))
		var ok bool
		var retErr error
		var definitive bool
		switch {
		case err == nil && res.ExitCode == 0:
			ok = true
			definitive = true
		case !isFatalRunnerErr(err) && res.ExitCode == 129:
			ok = false
			definitive = true
		default:
			retErr = gitExecErr(err)
		}

		s.attrMu.Lock()
		if definitive {
			s.attrChecked = true
			s.attrOK = ok
		}
		flight.ok = ok
		flight.err = retErr
		flight.rawErr = err
		s.attrFlight = nil
		close(flight.done)
		s.attrMu.Unlock()
		return ok, retErr
	}
}

func (s *DiffService) gitSymbolicRef(ctx context.Context, gitDirs validatedGitDirs, ref string) (dest string, isSym bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "symbolic-ref", "--quiet", "--", ref))
	if runErr == nil && res.ExitCode == 0 {
		return strings.TrimSpace(res.Stdout), true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 1 && strings.TrimSpace(res.Stderr) == "" {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) gitShowRefVerify(ctx context.Context, gitDirs validatedGitDirs, ref string) (sha string, found bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "show-ref", "--verify", "--hash", "--", ref))
	if runErr == nil && res.ExitCode == 0 {
		out := strings.TrimSpace(res.Stdout)
		if !isLowerHex40(out) {
			return "", false, errors.New("unexpected git show-ref output")
		}
		return out, true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 128 && strings.Contains(res.Stderr, "not a valid ref") {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) gitRevParseHead(ctx context.Context, gitDirs validatedGitDirs) (sha string, found bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "rev-parse", "--verify", "--end-of-options", "HEAD"))
	if runErr == nil && res.ExitCode == 0 {
		out := strings.TrimSpace(res.Stdout)
		if !isLowerHex40(out) {
			return "", false, errors.New("unexpected git rev-parse output")
		}
		return out, true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 128 && strings.Contains(res.Stderr, "Needed a single revision") {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) verifyCommitObject(ctx context.Context, gitDirs validatedGitDirs, sha string) (bool, error) {
	if !isLowerHex40(sha) {
		return false, nil
	}
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "cat-file", "-t", sha))
	if runErr == nil && res.ExitCode == 0 {
		return strings.TrimSpace(res.Stdout) == "commit", nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 128 {
		stderr := strings.TrimSpace(res.Stderr)
		if stderr == "fatal: Not a valid object name "+sha || stderr == "fatal: git cat-file: could not get object info" {
			return false, nil
		}
	}
	return false, gitExecErr(runErr)
}

func (s *DiffService) gitMergeBase(ctx context.Context, gitDirs validatedGitDirs, baseSHA, headSHA string) (sha string, found bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "merge-base", baseSHA, headSHA))
	if runErr == nil && res.ExitCode == 0 {
		out := strings.TrimSpace(res.Stdout)
		if !isLowerHex40(out) {
			return "", false, errors.New("unexpected git merge-base output")
		}
		return out, true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 1 && strings.TrimSpace(res.Stderr) == "" {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) resolveExactRefCommit(ctx context.Context, gitDirs validatedGitDirs, fullRef, allowedSymrefPrefix string) (sha string, found bool, err error) {
	dest, isSym, err := s.gitSymbolicRef(ctx, gitDirs, fullRef)
	if err != nil {
		return "", false, err
	}
	targetRef := fullRef
	if isSym {
		if allowedSymrefPrefix == "" || !strings.HasPrefix(dest, allowedSymrefPrefix) {
			return "", false, nil
		}
		targetRef = dest
	}
	sha, found, err = s.gitShowRefVerify(ctx, gitDirs, targetRef)
	if err != nil || !found {
		return "", false, err
	}
	isCommit, err := s.verifyCommitObject(ctx, gitDirs, sha)
	if err != nil || !isCommit {
		return "", false, err
	}
	return sha, true, nil
}
