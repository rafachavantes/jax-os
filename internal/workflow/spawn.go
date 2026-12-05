package workflow

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/files"
)

var (
	ErrDispatchInvalid = errors.New("invalid payload")
	ErrDispatchOutside = errors.New("outside allowlist")
)

// RejectedError is a deliberate jaxflow refusal (exit 2).
type RejectedError struct{ Message string }

func (e *RejectedError) Error() string { return e.Message }

const (
	CancelTimeout = 25 * time.Second
	ActionTimeout = 15 * time.Minute
)

// BuildDispatchArgv validates the dispatch payload and returns the exact argv.
func BuildDispatchArgv(body map[string]any, projectCWD string) ([]string, error) {
	if body == nil {
		return nil, ErrDispatchInvalid
	}
	command, _ := body["command"].(string)
	switch command {
	case "review":
		kind, _ := body["kind"].(string)
		if kind != "spec" && kind != "plan" && kind != "diff" {
			return nil, ErrDispatchInvalid
		}
		focus, hasFocus, ok := optionalFocus(body["focus"])
		if !ok {
			return nil, ErrDispatchInvalid
		}
		var target string
		if kind == "diff" {
			runID, _ := body["target"].(string)
			if !core.RunIDRe.MatchString(runID) {
				return nil, ErrDispatchInvalid
			}
			target = runID
		} else {
			raw, _ := body["target"].(string)
			if !validDocPath(raw) {
				return nil, ErrDispatchInvalid
			}
			resolved, err := files.ResolveWithin(projectCWD, raw)
			if err != nil {
				return nil, ErrDispatchOutside
			}
			target = resolved
		}
		argv := []string{"review", "--" + kind, target}
		if hasFocus {
			argv = append(argv, "--focus", focus)
		}
		return append(argv, "--from", "jaxos", "--no-callback"), nil
	case "build":
		plan, _ := body["plan"].(string)
		phase, _ := body["phase"].(string)
		branch, _ := body["branch"].(string)
		whitelist, _ := body["whitelist"].(string)
		verify, _ := body["verify"].(string)
		if !validDocPath(plan) || !validPhaseToken(phase) || !validRefName(branch) {
			return nil, ErrDispatchInvalid
		}
		if !validSingleLineCommand(whitelist, core.WorkflowLimitWhitelist) || !validSingleLineCommand(verify, core.WorkflowLimitVerify) {
			return nil, ErrDispatchInvalid
		}
		var build string
		hasBuild := false
		if raw, present := body["build"]; present {
			value, ok := raw.(string)
			if !ok || !validSingleLineCommand(value, core.WorkflowLimitBuild) {
				return nil, ErrDispatchInvalid
			}
			build = value
			hasBuild = true
		}
		profile := "default"
		if raw, present := body["profile"]; present {
			value, ok := raw.(string)
			if !ok || (value != "default" && value != "fallback") {
				return nil, ErrDispatchInvalid
			}
			profile = value
		}
		resolved, err := files.ResolveWithin(projectCWD, plan)
		if err != nil {
			return nil, ErrDispatchOutside
		}
		argv := []string{"build", "--plan", resolved, "--phase", phase, "--branch", branch, "--whitelist", whitelist, "--verify", verify}
		if hasBuild {
			argv = append(argv, "--build", build)
		}
		if profile == "fallback" {
			argv = append(argv, "--fallback")
		}
		return append(argv, "--from", "jaxos", "--no-callback"), nil
	}
	return nil, ErrDispatchInvalid
}

func validDocPath(value string) bool {
	return value != "" && len(value) <= 4096 && !strings.ContainsRune(value, '\x00') &&
		!strings.ContainsAny(value, "\n\r\t")
}

func validRefName(value string) bool {
	if value == "" || core.UTF16Len(value) > core.WorkflowLimitTarget {
		return false
	}
	for _, r := range value {
		if r == 0 || core.IsJSWhitespace(r) {
			return false
		}
	}
	return true
}

func validSingleLineCommand(value string, cap int) bool {
	if value == "" || core.UTF16Len(value) > cap {
		return false
	}
	if strings.TrimSpace(value) == "" || strings.ContainsAny(value, "\n\r\t\x00") {
		return false
	}
	return true
}

func validPhaseToken(value string) bool {
	return core.UTF16Len(value) <= core.WorkflowLimitPhase && tokenRe.MatchString(value)
}

func optionalFocus(raw any) (string, bool, bool) {
	if raw == nil {
		return "", false, true
	}
	value, ok := raw.(string)
	if !ok {
		return "", false, false
	}
	if value == "" && raw != nil {
		return "", false, false
	}
	if !validSingleLineCommand(value, core.WorkflowLimitFocus) {
		return "", false, false
	}
	return value, true, true
}

// SpawnOptions describes one bounded child process.
type SpawnOptions struct {
	Cwd     string
	Env     map[string]string
	Timeout time.Duration
}

// ChildResult carries the redacted, capped tails of a jaxflow invocation.
type ChildResult struct {
	OK         bool
	Code       string
	ExitCode   *int
	StdoutTail string
	StderrTail string
	DurationMs int64
}

type ChildRunner func(ctx context.Context, file string, args []string, opts SpawnOptions) ChildResult

// ChildDetails is the audit shape stored on every mutations row.
func ChildDetails(result ChildResult) map[string]any {
	return map[string]any{
		"exitCode": result.ExitCode, "stdoutTail": result.StdoutTail,
		"stderrTail": result.StderrTail, "durationMs": result.DurationMs,
	}
}

func LastLine(text string) string {
	lines := strings.Split(text, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(strings.TrimSuffix(lines[i], "\r"))
		if line != "" {
			return line
		}
	}
	return ""
}

func redactedTail(text string) string {
	redacted := core.RedactSecrets(text)
	runes := []rune(redacted)
	if len(runes) > core.WorkflowLimitChildTail {
		runes = runes[len(runes)-core.WorkflowLimitChildTail:]
	}
	return string(runes)
}

// ExecChildRunner is the production process runner.
func ExecChildRunner(ctx context.Context, file string, args []string, opts SpawnOptions) ChildResult {
	started := time.Now()
	runCtx := ctx
	cancel := func() {}
	if opts.Timeout > 0 {
		runCtx, cancel = context.WithTimeout(ctx, opts.Timeout)
	}
	defer cancel()
	cmd := exec.CommandContext(runCtx, file, args...)
	cmd.Dir = opts.Cwd
	if len(opts.Env) > 0 {
		env := os.Environ()
		for k, v := range opts.Env {
			env = append(env, k+"="+v)
		}
		cmd.Env = env
	}
	stdout := newRollingTailWriter(spawnTailCapBytes, false)
	stderr := newRollingTailWriter(spawnTailCapBytes, true)
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	cmd.WaitDelay = 250 * time.Millisecond
	err := cmd.Run()
	result := ChildResult{
		StdoutTail: redactedTail(stdout.String()),
		StderrTail: redactedTail(stderr.String()),
		DurationMs: time.Since(started).Milliseconds(),
	}
	if cmd.ProcessState != nil {
		code := cmd.ProcessState.ExitCode()
		result.ExitCode = &code
	}
	if err == nil {
		result.OK = true
		return result
	}
	if result.ExitCode != nil && *result.ExitCode == 2 {
		result.Code = stderr.FirstNonEmptyLine()
	}
	return result
}

const spawnTailCapBytes = 64 * 1024

type rollingTailWriter struct {
	max          int
	tail         []byte
	captureFirst bool
	firstDone    bool
	lineBuf      []byte
	firstLine    string
}

func newRollingTailWriter(max int, captureFirst bool) *rollingTailWriter {
	return &rollingTailWriter{max: max, captureFirst: captureFirst}
}

func (w *rollingTailWriter) Write(p []byte) (int, error) {
	if w.captureFirst && !w.firstDone {
		w.scanFirstLine(p)
	}
	if w.max <= 0 || len(p) == 0 {
		return len(p), nil
	}
	if len(p) >= w.max {
		w.tail = append(w.tail[:0], p[len(p)-w.max:]...)
		return len(p), nil
	}
	if excess := len(w.tail) + len(p) - w.max; excess > 0 {
		keep := len(w.tail) - excess
		copy(w.tail, w.tail[excess:])
		w.tail = w.tail[:keep]
	}
	w.tail = append(w.tail, p...)
	return len(p), nil
}

func (w *rollingTailWriter) scanFirstLine(p []byte) {
	rem := p
	for len(rem) > 0 && !w.firstDone {
		idx := bytes.IndexByte(rem, '\n')
		chunk := rem
		hasNewline := idx >= 0
		if hasNewline {
			chunk = rem[:idx]
		}
		if avail := core.WorkflowLimitChildTail - len(w.lineBuf); avail > 0 {
			if len(chunk) > avail {
				w.lineBuf = append(w.lineBuf, chunk[:avail]...)
			} else {
				w.lineBuf = append(w.lineBuf, chunk...)
			}
		}
		if !hasNewline {
			return
		}
		trimmed := strings.TrimSpace(strings.TrimSuffix(string(w.lineBuf), "\r"))
		if trimmed != "" {
			w.firstLine = trimmed
			w.firstDone = true
			w.lineBuf = nil
			return
		}
		w.lineBuf = w.lineBuf[:0]
		rem = rem[idx+1:]
	}
}

func (w *rollingTailWriter) String() string {
	return string(w.tail)
}

func (w *rollingTailWriter) FirstNonEmptyLine() string {
	if w.firstDone {
		return core.RedactSecrets(w.firstLine)
	}
	trimmed := strings.TrimSpace(strings.TrimSuffix(string(w.lineBuf), "\r"))
	if trimmed == "" {
		return ""
	}
	return core.RedactSecrets(trimmed)
}

func runJaxflow(ctx context.Context, runner ChildRunner, executable string, argv []string, opts SpawnOptions) (ChildResult, error) {
	if runner == nil {
		runner = ExecChildRunner
	}
	if strings.TrimSpace(executable) == "" {
		return ChildResult{}, errors.New("jaxflow executable unavailable")
	}
	exe, err := core.AbsPreserveBase(executable)
	if err != nil {
		return ChildResult{}, err
	}
	if core.IsReservedWorkflowBasename(exe) {
		return ChildResult{}, fmt.Errorf("jaxflow executable is a reserved CLI basename: %s", filepath.Base(exe))
	}
	args := argv
	if filepath.Base(exe) != "jaxflow" {
		args = append([]string{"flow"}, argv...)
	}
	return runner(ctx, exe, args, opts), nil
}

// RunJaxflowCancel runs the repo-independent cancel verb.
func RunJaxflowCancel(ctx context.Context, runner ChildRunner, executable, runID string) (ChildResult, error) {
	result, err := runJaxflow(ctx, runner, executable, []string{"cancel", runID}, SpawnOptions{Timeout: CancelTimeout})
	if err != nil {
		return result, err
	}
	if result.OK {
		return result, nil
	}
	if result.Code != "" {
		return result, &RejectedError{Message: result.Code}
	}
	return result, fmt.Errorf("jaxflow cancel did not exit 0")
}

// RunJaxflowDispatch runs the review/build verb in the project checkout.
func RunJaxflowDispatch(ctx context.Context, runner ChildRunner, executable, projectCWD string, argv []string) (ChildResult, error) {
	result, err := runJaxflow(ctx, runner, executable, argv, SpawnOptions{
		Cwd: projectCWD, Env: map[string]string{"JAXOS_CALLER_SESSION": "jaxos"}, Timeout: ActionTimeout,
	})
	if err != nil {
		return result, err
	}
	if result.OK {
		return result, nil
	}
	if result.Code != "" {
		return result, &RejectedError{Message: result.Code}
	}
	return result, fmt.Errorf("jaxflow dispatch did not exit 0")
}
