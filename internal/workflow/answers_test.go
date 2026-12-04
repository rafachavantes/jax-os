package workflow

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

type tmuxRunner struct {
	commands []string
	args     [][]string
	command  string
}

func (r *tmuxRunner) Run(_ context.Context, cmd host.Command) (host.CommandResult, error) {
	if cmd.Name == "tmux" && len(cmd.Args) >= 3 && cmd.Args[0] == "list-panes" {
		line := "%1\t123\t456\t789\t0\t" + r.command + "\tsess\ttitle"
		return host.CommandResult{Stdout: line + "\n"}, nil
	}
	r.commands = append(r.commands, cmd.Name)
	r.args = append(r.args, cmd.Args)
	return host.CommandResult{}, nil
}

func TestBuildAnswerActions(t *testing.T) {
	shapes := []core.QuestionShape{{OptionCount: 2}, {OptionCount: 3, MultiSelect: true}, {OptionCount: 2}}
	answers := []core.QuestionAnswer{
		{QuestionNumber: 1, Kind: "options", Values: []int{2}},
		{QuestionNumber: 2, Kind: "options", Values: []int{1, 3}},
		{QuestionNumber: 3, Kind: "text", Value: "note"},
	}
	actions := BuildAnswerActions(answers, shapes)
	var keys []string
	for _, action := range actions {
		if action.Kind == "key" {
			keys = append(keys, action.Key)
		} else {
			keys = append(keys, "literal:"+action.Value)
		}
	}
	got := strings.Join(keys, ",")
	want := "Down,Enter,Space,Down,Down,Space,Down,Down,Enter,Down,Down,literal:note,Enter,Enter"
	if got != want {
		t.Fatalf("actions = %s", got)
	}
}

func TestInjectStructuredAnswerSequenceAndGuard(t *testing.T) {
	pauseCount := 0
	runner := &tmuxRunner{command: "claude"}
	err := InjectStructuredAnswer(context.Background(), "%1", "123:456", []core.QuestionShape{{OptionCount: 2}},
		[]core.QuestionAnswer{{QuestionNumber: 1, Kind: "options", Values: []int{2}}},
		AnswerInjectOptions{Runner: runner, Pause: func(time.Duration) { pauseCount++ }})
	if err != nil {
		t.Fatal(err)
	}
	if len(runner.args) != 2 {
		t.Fatalf("send-keys calls = %d", len(runner.args))
	}
	if got := strings.Join(runner.args[0], " "); got != "send-keys -t %1 Down" {
		t.Fatalf("first = %s", got)
	}
	if got := strings.Join(runner.args[1], " "); got != "send-keys -t %1 Enter" {
		t.Fatalf("second = %s", got)
	}
	if pauseCount != 2 {
		t.Fatalf("pauses = %d", pauseCount)
	}

	runner = &tmuxRunner{command: "claude"}
	err = InjectStructuredAnswer(context.Background(), "%1", "123:456", []core.QuestionShape{{OptionCount: 1}},
		[]core.QuestionAnswer{{QuestionNumber: 1, Kind: "options", Values: []int{1}}},
		AnswerInjectOptions{Runner: runner, CommandGuard: IsAgyCommand})
	if err == nil || err.Error() != "pane target is not live" || len(runner.args) != 0 {
		t.Fatalf("err = %v calls = %d", err, len(runner.args))
	}
}

func TestInjectFreeformTmuxNormalizesNewlines(t *testing.T) {
	runner := &tmuxRunner{command: "agy"}
	err := InjectFreeformTmux(context.Background(), "%1", "line one\r\nline two\nthree", "123:456", AnswerInjectOptions{
		Runner: runner, CommandGuard: IsAgyCommand, Pause: func(time.Duration) {},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(runner.args) != 2 {
		t.Fatalf("calls = %d", len(runner.args))
	}
	if got := runner.args[0][5]; got != "line one line two three" {
		t.Fatalf("literal = %q", got)
	}
	if got := runner.args[1][3]; got != "Enter" {
		t.Fatalf("enter = %q", got)
	}
}

func TestAnswerWatcherAndWriteLine(t *testing.T) {
	home := t.TempDir()
	sessionID := "0191f0aa-dddd-7000-8000-00000000000a"
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	if IsAnswerWatcherAlive(home, sessionID, 7, now) {
		t.Fatal("missing marker must be dead")
	}
	dir := filepath.Join(home, "callbacks", sessionID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	armed := filepath.Join(dir, "answer-7.armed")
	if err := os.WriteFile(armed, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if !IsAnswerWatcherAlive(home, sessionID, 7, now) {
		t.Fatal("fresh marker must be alive")
	}
	old := now.Add(-(WatchDeadlineSeconds + 1) * time.Second)
	if err := os.Chtimes(armed, old, old); err != nil {
		t.Fatal(err)
	}
	if IsAnswerWatcherAlive(home, sessionID, 7, now) {
		t.Fatal("stale marker must be dead")
	}
	if IsAnswerWatcherAlive(home, "not-a-uuid", 7, now) {
		t.Fatal("non-uuid must be dead")
	}
	if err := WriteAnswerLine(home, sessionID, 7, "ship it"); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "answer-7.answer"))
	if err != nil || string(raw) != "ship it" {
		t.Fatalf("answer = %q err=%v", raw, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "answer-7.answer.tmp")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("tmp file left: %v", err)
	}
	if err := WriteAnswerLine(home, "bad", 7, "x"); err == nil {
		t.Fatal("invalid session must be refused")
	}
}

func TestBuildDispatchArgv(t *testing.T) {
	project := t.TempDir()
	if err := os.WriteFile(filepath.Join(project, "spec.md"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	argv, err := BuildDispatchArgv(map[string]any{"command": "review", "kind": "spec", "target": "spec.md", "focus": "security"}, project)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"review", "--spec", filepath.Join(project, "spec.md"), "--focus", "security", "--from", "jaxos", "--no-callback"}
	if strings.Join(argv, "\x00") != strings.Join(want, "\x00") {
		t.Fatalf("argv = %v", argv)
	}
	dispatch, err := BuildDispatchArgv(map[string]any{"command": "review", "kind": "diff", "target": "aaaaaaaaaaaa"}, project)
	if err != nil || dispatch[2] != "aaaaaaaaaaaa" {
		t.Fatalf("diff = %v err=%v", dispatch, err)
	}
	if _, err := BuildDispatchArgv(map[string]any{"command": "review", "kind": "spec", "target": "../escape.md"}, project); !errors.Is(err, ErrDispatchOutside) {
		t.Fatalf("escape err = %v", err)
	}
	if _, err := BuildDispatchArgv(map[string]any{"command": "review", "kind": "diff", "target": "not-a-run"}, project); !errors.Is(err, ErrDispatchInvalid) {
		t.Fatalf("invalid err = %v", err)
	}
	build, err := BuildDispatchArgv(map[string]any{
		"command": "build", "plan": "spec.md", "phase": "wave2c", "branch": "feat/x",
		"whitelist": "internal/", "verify": "go test ./...", "build": "go build ./...", "profile": "fallback",
	}, project)
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(build, " ")
	if !strings.Contains(joined, "--fallback") || !strings.Contains(joined, "--from jaxos --no-callback") || !strings.Contains(joined, "--build go build ./...") {
		t.Fatalf("build argv = %s", joined)
	}
	if _, err := BuildDispatchArgv(map[string]any{
		"command": "build", "plan": "spec.md", "phase": "wave2c", "branch": "feat/x",
		"whitelist": "internal/", "verify": "go test ./...", "extra": "x",
	}, project); err != nil {
		// unknown top-level keys are tolerated by the TS builder too; this asserts only no panic.
		t.Log("unknown key tolerated")
	}
	if _, err := BuildDispatchArgv(map[string]any{
		"command": "build", "plan": "spec.md", "phase": "wave 2c", "branch": "feat/x",
		"whitelist": "internal/", "verify": "go test ./...",
	}, project); !errors.Is(err, ErrDispatchInvalid) {
		t.Fatalf("bad phase err = %v", err)
	}
}

func TestRunJaxflowClassificationAndEnv(t *testing.T) {
	repo := t.TempDir()
	var captured SpawnOptions
	var capturedArgs []string
	runner := func(_ context.Context, file string, args []string, opts SpawnOptions) ChildResult {
		captured = opts
		capturedArgs = args
		code := 0
		return ChildResult{OK: true, ExitCode: &code, StdoutTail: "abc123abc123\n"}
	}
	result, err := RunJaxflowDispatch(context.Background(), runner, repo, "/project", []string{"build", "--plan", "p"})
	if err != nil || !result.OK {
		t.Fatalf("result = %#v err=%v", result, err)
	}
	if captured.Env["JAXOS_CALLER_SESSION"] != "jaxos" || captured.Cwd != "/project" || captured.Timeout != ActionTimeout {
		t.Fatalf("opts = %#v", captured)
	}
	if !strings.HasSuffix(capturedArgs[0], filepath.Join("scripts", "jaxflow.py")) {
		t.Fatalf("args = %v", capturedArgs)
	}
	if LastLine(result.StdoutTail) != "abc123abc123" {
		t.Fatalf("last line = %q", LastLine(result.StdoutTail))
	}

	rejected := func(_ context.Context, _ string, _ []string, _ SpawnOptions) ChildResult {
		code := 2
		return ChildResult{ExitCode: &code, Code: "merge: branch-invalid"}
	}
	_, err = RunJaxflowCancel(context.Background(), rejected, repo, "aaaaaaaaaaaa")
	var rejection *RejectedError
	if !errors.As(err, &rejection) || rejection.Message != "merge: branch-invalid" {
		t.Fatalf("err = %v", err)
	}

	generic := func(_ context.Context, _ string, _ []string, _ SpawnOptions) ChildResult {
		code := 1
		return ChildResult{ExitCode: &code}
	}
	if _, err := RunJaxflowCancel(context.Background(), generic, repo, "aaaaaaaaaaaa"); err == nil {
		t.Fatal("non-zero exit must error")
	}
}
