package host

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"strings"
	"time"
)

// Command describes one bounded external command.
type Command struct {
	Name             string
	Args             []string
	Dir              string
	Timeout          time.Duration
	MaxBytes         int64
	LocaleC          bool
	ReplaceEnv       bool
	StripEnvPrefixes []string
	Env              []string
}

// CommandResult carries captured output regardless of exit status, so callers
// can classify a failure from stderr (tmux's no-server message) or exit code.
type CommandResult struct {
	Stdout   string
	Stderr   string
	ExitCode int
}

var (
	ErrTimeout           = errors.New("command timed out")
	ErrOutputCapExceeded = errors.New("command output exceeded cap")
)

// CmdRunner is the injectable seam every collector uses instead of os/exec.
type CmdRunner interface {
	Run(ctx context.Context, cmd Command) (CommandResult, error)
}

// ExecRunner is the production runner: explicit timeout, per-stream byte cap
// and an optional C locale.
type ExecRunner struct{}

func (ExecRunner) Run(ctx context.Context, spec Command) (CommandResult, error) {
	runCtx := ctx
	cancel := func() {}
	if spec.Timeout > 0 {
		runCtx, cancel = context.WithTimeout(ctx, spec.Timeout)
	}
	defer cancel()

	cmd := exec.CommandContext(runCtx, spec.Name, spec.Args...)
	cmd.Dir = spec.Dir
	if spec.ReplaceEnv {
		// Guaranteed non-nil slice even when spec.Env is nil so os/exec never
		// falls back to inheriting os.Environ().
		env := make([]string, 0, len(spec.Env)+2)
		if len(spec.Env) > 0 {
			env = append(env, spec.Env...)
		}
		if spec.LocaleC {
			env = append(env, "LC_ALL=C", "LANG=C")
		}
		cmd.Env = env
	} else if len(spec.StripEnvPrefixes) > 0 || len(spec.Env) > 0 || spec.LocaleC {
		env := filterEnv(os.Environ(), spec.StripEnvPrefixes)
		if len(spec.Env) > 0 {
			env = append(env, spec.Env...)
		}
		if spec.LocaleC {
			env = append(env, "LC_ALL=C", "LANG=C")
		}
		cmd.Env = env
	}
	stdout := &cappedBuffer{max: spec.MaxBytes}
	stderr := &cappedBuffer{max: spec.MaxBytes}
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	// If a capped writer fails, WaitDelay bounds the wait for the child.
	cmd.WaitDelay = 250 * time.Millisecond

	err := cmd.Run()
	result := CommandResult{Stdout: stdout.String(), Stderr: stderr.String()}
	if cmd.ProcessState != nil {
		result.ExitCode = cmd.ProcessState.ExitCode()
	}
	switch {
	case stdout.overflow || stderr.overflow:
		return result, ErrOutputCapExceeded
	case errors.Is(runCtx.Err(), context.DeadlineExceeded):
		return result, ErrTimeout
	case ctx.Err() != nil:
		return result, ctx.Err()
	default:
		return result, err
	}
}

type errCapExceeded struct{}

func (errCapExceeded) Error() string { return ErrOutputCapExceeded.Error() }

var capErr = errCapExceeded{}

func (errCapExceeded) Is(target error) bool { return target == ErrOutputCapExceeded }

// cappedBuffer stores at most max bytes; a write beyond the cap fails so the
// exec copier stops and the runner reports ErrOutputCapExceeded.
type cappedBuffer struct {
	buf      bytes.Buffer
	max      int64
	overflow bool
}

func (b *cappedBuffer) Write(p []byte) (int, error) {
	if b.max <= 0 {
		return b.buf.Write(p)
	}
	remaining := b.max - int64(b.buf.Len())
	if remaining <= 0 {
		b.overflow = true
		return 0, capErr
	}
	if int64(len(p)) > remaining {
		n, _ := b.buf.Write(p[:remaining])
		b.overflow = true
		return n, capErr
	}
	return b.buf.Write(p)
}

func (b *cappedBuffer) String() string { return b.buf.String() }

func filterEnv(environ, stripPrefixes []string) []string {
	if len(stripPrefixes) == 0 {
		out := make([]string, len(environ))
		copy(out, environ)
		return out
	}
	out := make([]string, 0, len(environ))
	for _, entry := range environ {
		key := entry
		if idx := strings.IndexByte(entry, '='); idx >= 0 {
			key = entry[:idx]
		}
		drop := false
		for _, prefix := range stripPrefixes {
			if prefix != "" && strings.HasPrefix(key, prefix) {
				drop = true
				break
			}
		}
		if !drop {
			out = append(out, entry)
		}
	}
	return out
}
