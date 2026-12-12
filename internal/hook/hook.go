// Package hook implements the tmux-gated Claude/Codex/Antigravity event
// translator that legacy scripts/jaxflow_hook.py provided. It imports only
// the standard library, golang.org/x/sys/unix, internal/core, and
// internal/workflow so every fast-exit path stays under the 5 ms budget.
package hook

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

// Result is the captured outcome of one external command.
type Result struct {
	Stdout string
	Stderr string
	Code   int
}

// Runner runs one external command and captures its output. A non-zero exit
// is a Result, not an error; errors are reserved for failures to start.
type Runner func(ctx context.Context, argv []string, cwd string) (Result, error)

// Poster delivers one JSON payload and returns the decoded object body.
type Poster func(url string, payload map[string]any) (map[string]any, error)

// Options carries the injectable seams used by tests.
type Options struct {
	LookupEnv        func(string) (string, bool)
	Run              Runner
	Post             Poster
	Now              func() time.Time
	Stdin            io.Reader
	Stdout           io.Writer
	Stderr           io.Writer
	PollInterval     time.Duration
	WatchDeadline    time.Duration
	Home             string
	AgySocketPath    string
	TelemetryTimeout time.Duration
	Kick             func()
	ReadProcStat     func(int) (*host.ProcStat, error)
	Getppid          func() int
	ObserveAgyStatus func(context.Context, []byte, time.Time) error
}

type options struct {
	lookup           func(string) (string, bool)
	run              Runner
	post             Poster
	customPost       bool
	now              func() time.Time
	stdin            io.Reader
	stdout           io.Writer
	stderr           io.Writer
	pollInterval     time.Duration
	watchDeadline    time.Duration
	home             string
	agySocketPath    string
	telemetryTimeout time.Duration
	wroteStdout      bool
	kick             func()
	readProcStat     func(int) (*host.ProcStat, error)
	getppid          func() int
	observeAgyStatus func(context.Context, []byte, time.Time) error
}

func newOptions(o Options) *options {
	opt := &options{
		lookup:           o.LookupEnv,
		run:              o.Run,
		post:             o.Post,
		customPost:       o.Post != nil,
		now:              o.Now,
		stdin:            o.Stdin,
		stdout:           o.Stdout,
		stderr:           o.Stderr,
		pollInterval:     o.PollInterval,
		watchDeadline:    o.WatchDeadline,
		kick:             o.Kick,
		home:             o.Home,
		agySocketPath:    o.AgySocketPath,
		telemetryTimeout: o.TelemetryTimeout,
		readProcStat:     o.ReadProcStat,
		getppid:          o.Getppid,
		observeAgyStatus: o.ObserveAgyStatus,
	}
	if opt.lookup == nil {
		opt.lookup = os.LookupEnv
	}
	if opt.run == nil {
		opt.run = execRun
	}
	if opt.post == nil {
		opt.post = httpPost
	}
	if opt.now == nil {
		opt.now = time.Now
	}
	if opt.stdin == nil {
		opt.stdin = os.Stdin
	}
	if opt.stdout == nil {
		opt.stdout = os.Stdout
	}
	if opt.stderr == nil {
		opt.stderr = os.Stderr
	}
	if opt.pollInterval <= 0 {
		opt.pollInterval = 5 * time.Second
	}
	if opt.watchDeadline <= 0 {
		opt.watchDeadline = 14280 * time.Second
	}
	if opt.home == "" {
		if v, ok := opt.lookup("JAXOS_HOME"); ok && v != "" {
			opt.home = v
		} else if userHome, err := os.UserHomeDir(); err == nil {
			opt.home = filepath.Join(userHome, ".jax-os")
		}
	}
	if opt.telemetryTimeout <= 0 {
		opt.telemetryTimeout = 4 * time.Second
	}
	if opt.agySocketPath == "" && opt.home != "" {
		opt.agySocketPath = filepath.Join(opt.home, workflow.AgySocketName)
	}
	if opt.kick == nil {
		opt.kick = func() { defaultKick(opt) }
	}
	if opt.readProcStat == nil {
		opt.readProcStat = host.ReadProcStat
	}
	if opt.getppid == nil {
		opt.getppid = os.Getppid
	}
	if opt.observeAgyStatus == nil {
		opt.observeAgyStatus = func(ctx context.Context, raw []byte, observedAt time.Time) error {
			return observeAgyStatus(ctx, raw, observedAt, opt)
		}
	}
	return opt
}

// Run dispatches one hook invocation and returns the process exit code.
func Run(args []string, opts Options) int {
	o := newOptions(opts)
	if len(args) > 0 && args[0] == agyStatuslineMode {
		return runAgyStatusline(args[1:], o)
	}
	mode := ""
	if len(args) > 0 && isMode(args[0]) {
		mode = args[0]
	}
	if isAgyMode(mode) {
		defer func() {
			if !o.wroteStdout {
				_, _ = fmt.Fprintln(o.stdout, "{}")
			}
		}()
	}
	code, err := runInner(args, o)
	if err != nil {
		_, _ = fmt.Fprintln(o.stderr, "jaxflow-hook: "+boundError(err))
		return 0
	}
	return code
}

func runInner(args []string, o *options) (int, error) {
	if v, ok := o.lookup("JAXFLOW_ONESHOT"); ok && isTruthy(v) {
		return 0, nil
	}
	if len(args) == 0 || !isMode(args[0]) {
		_, _ = fmt.Fprintln(o.stderr, "jaxflow-hook: unknown mode")
		return 0, nil
	}
	mode := args[0]
	if mode == "claude-callback" {
		return claudeCallback(o)
	}
	return handleEvent(mode, o)
}

func handleEvent(mode string, o *options) (int, error) {
	raw, err := io.ReadAll(o.stdin)
	if err != nil {
		return 0, err
	}
	payload := map[string]any{}
	if strings.TrimSpace(string(raw)) != "" {
		if err := json.Unmarshal(raw, &payload); err != nil {
			return 0, err
		}
		if payload == nil {
			return 0, errors.New("payload is not an object")
		}
	}
	switch {
	case isCodexMode(mode):
		return codexEvent(mode, payload, o)
	case isAgyMode(mode):
		return agyEvent(mode, payload, o)
	default:
		return claudeEvent(mode, payload, o)
	}
}

func codexEvent(mode string, payload map[string]any, o *options) (int, error) {
	if stringField(payload, "cwd") == "" {
		return 0, nil
	}
	sessionID := stringField(payload, "session_id")
	if !uuidRe().MatchString(sessionID) {
		_, _ = fmt.Fprintln(o.stderr, "jaxflow-hook: codex session_id missing or not a canonical uuid")
		return 0, nil
	}
	if isToolused(mode) {
		if stringField(payload, "tool_name") == "" {
			return 0, nil
		}
		claimed, err := claimToolBucket(sessionID, o.now(), filepath.Join(o.home, "hook-throttle"))
		if err != nil {
			return 0, err
		}
		if !claimed {
			return 0, nil
		}
	}
	project := projectFromCwd(stringField(payload, "cwd"), o.run)
	if project == "" {
		return 0, nil
	}
	event := eventFromInput(mode, project, "", "", payload, o.run)
	if event == nil {
		return 0, nil
	}
	if _, err := o.post(eventsURL(o), event); err != nil {
		return 0, err
	}
	return 0, nil
}

func (o *options) postWithContext(ctx context.Context, url string, payload map[string]any) (map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !o.customPost {
		return httpPostWithContext(ctx, url, payload)
	}
	return o.post(url, payload)
}

func agyEvent(mode string, payload map[string]any, o *options) (int, error) {
	telemetryCtx, cancel := context.WithTimeout(context.Background(), o.telemetryTimeout)
	defer cancel()

	telemetryErr := agyTelemetry(telemetryCtx, mode, payload, o)
	if telemetryErr != nil {
		if mode != "agy-userprompt" {
			return 0, telemetryErr
		}
		_, _ = fmt.Fprintln(o.stderr, "jaxflow-hook: "+boundError(telemetryErr))
	}
	if mode == "agy-userprompt" {
		drainAgyCallbacks(payload, o)
	}
	return 0, nil
}

func agyTelemetry(telemetryCtx context.Context, mode string, payload map[string]any, o *options) error {
	if v, _ := o.lookup("TMUX"); v == "" {
		return nil
	}
	pane, _ := o.lookup("TMUX_PANE")
	if pane == "" {
		return nil
	}
	if !uuidRe().MatchString(stringField(payload, "conversationId")) {
		return nil
	}
	if mode == "agy-userprompt" {
		if inv, ok := payload["invocationNum"]; ok && inv != nil && !isNumberOne(inv) {
			return nil
		}
	}
	if agyToolGate(mode, payload) {
		return nil
	}
	if isToolused(mode) {
		claimed, err := claimToolBucket(pane, o.now(), filepath.Join(o.home, "hook-throttle"))
		if err != nil {
			return err
		}
		if !claimed {
			return nil
		}
	}
	boundedRun := func(_ context.Context, argv []string, cwd string) (Result, error) {
		if err := telemetryCtx.Err(); err != nil {
			return Result{}, err
		}
		return o.run(telemetryCtx, argv, cwd)
	}
	project := projectFromCwd(stringField(payload, "cwd"), boundedRun)
	if project == "" {
		return nil
	}
	session, incarnation := resolveIdentity(pane, boundedRun)
	event := eventFromInput(mode, project, pane, session, payload, boundedRun)
	if event == nil {
		return nil
	}
	if incarnation != "" {
		event["tmux_incarnation"] = incarnation
	}
	if session != "" && (mode == "agy-userprompt" || mode == "agy-stop") {
		_, _ = o.postWithContext(telemetryCtx, sessionsURL(o), map[string]any{
			"project": project, "session": session, "pane": pane,
			"role": event["role"], "tmux_incarnation": incarnation,
		})
	}
	if _, err := o.postWithContext(telemetryCtx, eventsURL(o), event); err != nil {
		return err
	}
	if mode == "agy-stop" && hasMessageTail(event) {
		o.kick()
	}
	return nil
}

func claudeEvent(mode string, payload map[string]any, o *options) (int, error) {
	if v, _ := o.lookup("TMUX"); v == "" {
		return 0, nil
	}
	pane, _ := o.lookup("TMUX_PANE")
	if pane == "" {
		return 0, nil
	}
	if skipClaudeGate(mode, payload) {
		return 0, nil
	}
	if isToolused(mode) {
		claimed, err := claimToolBucket(pane, o.now(), filepath.Join(o.home, "hook-throttle"))
		if err != nil {
			return 0, err
		}
		if !claimed {
			return 0, nil
		}
	}
	project := projectFromCwd(stringField(payload, "cwd"), o.run)
	if project == "" {
		return 0, nil
	}
	session, incarnation := resolveIdentity(pane, o.run)
	event := eventFromInput(mode, project, pane, session, payload, o.run)
	if event == nil {
		return 0, nil
	}
	if incarnation != "" {
		event["tmux_incarnation"] = incarnation
	}
	if session != "" && (mode == "claude-userprompt" || mode == "claude-stop") {
		_, _ = o.post(sessionsURL(o), map[string]any{
			"project": project, "session": session, "pane": pane,
			"role": event["role"], "tmux_incarnation": incarnation,
		})
	}
	response, err := o.post(eventsURL(o), event)
	if err != nil {
		return 0, err
	}
	if mode == "claude-stop" && hasMessageTail(event) {
		o.kick()
	}
	if mode != "claude-stop" {
		return 0, nil
	}
	harness, _ := event["harness_session"].(string)
	eventPayload, _ := event["payload"].(map[string]any)
	eventID, hasID := responseEventID(response)
	if !uuidRe().MatchString(harness) || !hasID || !shouldArmAnswerWatcher(eventPayload) {
		return 0, nil
	}
	sessionDir := filepath.Join(o.home, "callbacks", harness)
	if err := os.MkdirAll(sessionDir, 0o755); err != nil {
		return 0, err
	}
	if err := os.WriteFile(filepath.Join(sessionDir, fmt.Sprintf("answer-%d.armed", eventID)), nil, 0o644); err != nil {
		return 0, err
	}
	return watchForAnswer(sessionDir, eventID, o)
}

func skipClaudeGate(mode string, payload map[string]any) bool {
	switch mode {
	case "claude-pretool", "claude-posttool":
		return stringField(payload, "tool_name") != "AskUserQuestion" || stringField(payload, "tool_use_id") == ""
	case "claude-notification":
		return stringField(payload, "notification_type") != "agent_needs_input"
	case "claude-toolused":
		return stringField(payload, "tool_name") == ""
	}
	return false
}

func agyToolGate(mode string, payload map[string]any) bool {
	toolCall := objectField(payload, "toolCall")
	name := stringField(toolCall, "name")
	id := stringField(toolCall, "id")
	switch mode {
	case "agy-pretool", "agy-posttool":
		return name != "ask_question" || id == ""
	case "agy-toolused":
		return name == "" || name == "ask_question"
	}
	return false
}
