package hook

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const testUUID = "11111111-1111-1111-1111-111111111111"

type envMap map[string]string

func (e envMap) lookup(key string) (string, bool) {
	value, ok := e[key]
	return value, ok
}

type runCall struct {
	argv []string
	cwd  string
}

func testRunner(t *testing.T, top, session string) (Runner, *[]runCall) {
	t.Helper()
	calls := &[]runCall{}
	runner := func(_ context.Context, argv []string, cwd string) (Result, error) {
		*calls = append(*calls, runCall{argv: argv, cwd: cwd})
		joined := strings.Join(argv, " ")
		switch {
		case argv[0] == "git" && strings.Contains(joined, "--path-format=absolute"):
			return Result{Stdout: top + "/.git\n" + top + "/.git\n"}, nil
		case argv[0] == "git" && strings.Contains(joined, "--show-toplevel"):
			return Result{Stdout: top + "\n"}, nil
		case argv[0] == "git" && strings.Contains(joined, "rev-parse --verify"):
			return Result{Stdout: "0123456789abcdef0123456789abcdef01234567\n"}, nil
		case argv[0] == "tmux":
			if session == "" {
				return Result{Code: 1}, nil
			}
			return Result{Stdout: session + " 123 456\n"}, nil
		}
		return Result{}, nil
	}
	return runner, calls
}

type postCall struct {
	url     string
	payload map[string]any
}

func testPoster(response map[string]any) (Poster, *[]postCall) {
	calls := &[]postCall{}
	poster := func(url string, payload map[string]any) (map[string]any, error) {
		*calls = append(*calls, postCall{url: url, payload: payload})
		return response, nil
	}
	return poster, calls
}

func baseOptions(t *testing.T, env envMap) Options {
	t.Helper()
	return Options{
		LookupEnv:     env.lookup,
		Home:          t.TempDir(),
		Stdout:        &bytes.Buffer{},
		Stderr:        &bytes.Buffer{},
		Now:           func() time.Time { return time.Unix(1700000000, 0) },
		PollInterval:  time.Millisecond,
		WatchDeadline: 5 * time.Millisecond,
	}
}

func runHook(t *testing.T, opts Options, stdin string, args ...string) (int, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	stdout := opts.Stdout.(*bytes.Buffer)
	stderr := opts.Stderr.(*bytes.Buffer)
	opts.Stdin = strings.NewReader(stdin)
	return Run(args, opts), stdout, stderr
}

func TestEveryModePostsItsEvent(t *testing.T) {
	top := "/repos/app"
	modes := map[string]map[string]any{
		"claude-pretool": {
			"tool_name": "AskUserQuestion", "tool_use_id": "tool-1",
			"tool_input": map[string]any{"questions": []any{map[string]any{"question": "q?"}}},
		},
		"claude-posttool":      {"tool_name": "AskUserQuestion", "tool_use_id": "tool-1"},
		"claude-notification":  {"notification_type": "agent_needs_input"},
		"claude-stop":          {"session_id": testUUID, "last_assistant_message": "working on it"},
		"claude-userprompt":    {},
		"claude-toolused":      {"tool_name": "Bash"},
		"claude-subagentstart": {"agent_id": "a1", "agent_type": "explore"},
		"claude-subagentstop":  {"agent_id": "a1"},
		"codex-stop":           {"session_id": testUUID, "last_assistant_message": "codex done"},
		"codex-permission":     {"session_id": testUUID},
		"codex-userprompt":     {"session_id": testUUID},
		"codex-toolused":       {"session_id": testUUID, "tool_name": "shell"},
		"codex-subagentstart":  {"session_id": testUUID, "agent_id": "a1", "agent_type": "explore"},
		"codex-subagentstop":   {"session_id": testUUID, "agent_id": "a1"},
		"agy-pretool": {
			"conversationId": testUUID,
			"toolCall": map[string]any{
				"id": "call-1", "name": "ask_question",
				"args": map[string]any{"questions": []any{map[string]any{
					"question": "q?", "options": []any{"yes"},
				}}},
			},
		},
		"agy-posttool": {
			"conversationId": testUUID,
			"toolCall":       map[string]any{"id": "call-1", "name": "ask_question"},
		},
		"agy-toolused":   {"conversationId": testUUID, "toolCall": map[string]any{"name": "bash"}},
		"agy-userprompt": {"conversationId": testUUID},
		"agy-stop":       {"conversationId": testUUID, "transcriptPath": "/nonexistent/transcript"},
	}
	expectedType := map[string]string{
		"claude-pretool": "question", "claude-posttool": "question-resolved",
		"claude-notification": "attention-needed", "claude-stop": "turn-stopped",
		"claude-userprompt": "turn-started", "claude-toolused": "tool-used",
		"claude-subagentstart": "subagent-started", "claude-subagentstop": "subagent-stopped",
		"codex-stop": "turn-stopped", "codex-permission": "attention-needed",
		"codex-userprompt": "turn-started", "codex-toolused": "tool-used",
		"codex-subagentstart": "subagent-started", "codex-subagentstop": "subagent-stopped",
		"agy-pretool": "question", "agy-posttool": "question-resolved",
		"agy-toolused": "tool-used", "agy-userprompt": "turn-started", "agy-stop": "turn-stopped",
	}
	for mode, payload := range modes {
		payload["cwd"] = top
		t.Run(mode, func(t *testing.T) {
			env := envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%1"}
			opts := baseOptions(t, env)
			runner, _ := testRunner(t, top, "sess-lead")
			opts.Run = runner
			poster, calls := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 42}})
			opts.Post = poster
			body, _ := jsonMarshal(payload)
			code, _, stderr := runHook(t, opts, body, mode)
			if code != 0 {
				t.Fatalf("exit = %d, stderr = %s", code, stderr.String())
			}
			if len(*calls) == 0 {
				t.Fatal("no post")
			}
			event := (*calls)[len(*calls)-1]
			if !strings.HasSuffix(event.url, "/api/workflow/events") {
				t.Fatalf("url = %s", event.url)
			}
			if got := event.payload["type"]; got != expectedType[mode] {
				t.Fatalf("type = %v, want %s", got, expectedType[mode])
			}
			if got := event.payload["emitter"]; got != mode {
				t.Fatalf("emitter = %v", got)
			}
			if got := event.payload["project"]; got != "app" {
				t.Fatalf("project = %v", got)
			}
		})
	}
}

func TestEventsURLPrecedence(t *testing.T) {
	top := "/repos/app"
	cases := []struct {
		name     string
		env      envMap
		wantURL  string
		sessions string
	}{
		{
			name:     "events override wins",
			env:      envMap{"TMUX": "x", "TMUX_PANE": "%1", "JAXFLOW_EVENTS_URL": "http://events.test/e", "JAXOS_API_URL": "http://api.test"},
			wantURL:  "http://events.test/e",
			sessions: "http://api.test/api/workflow/sessions",
		},
		{
			name:     "api base",
			env:      envMap{"TMUX": "x", "TMUX_PANE": "%1", "JAXOS_API_URL": "http://api.test"},
			wantURL:  "http://api.test/api/workflow/events",
			sessions: "http://api.test/api/workflow/sessions",
		},
		{
			name:     "port default",
			env:      envMap{"TMUX": "x", "TMUX_PANE": "%1", "PORT": "4321"},
			wantURL:  "http://127.0.0.1:4321/api/workflow/events",
			sessions: "http://127.0.0.1:4321/api/workflow/sessions",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := baseOptions(t, tc.env)
			runner, _ := testRunner(t, top, "sess-lead")
			opts.Run = runner
			poster, calls := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 1}})
			opts.Post = poster
			body, _ := jsonMarshal(map[string]any{"cwd": top, "session_id": testUUID})
			code, _, _ := runHook(t, opts, body, "claude-userprompt")
			if code != 0 {
				t.Fatalf("exit = %d", code)
			}
			if len(*calls) != 2 {
				t.Fatalf("posts = %d", len(*calls))
			}
			if (*calls)[0].url != tc.sessions {
				t.Fatalf("sessions url = %s, want %s", (*calls)[0].url, tc.sessions)
			}
			if (*calls)[1].url != tc.wantURL {
				t.Fatalf("events url = %s, want %s", (*calls)[1].url, tc.wantURL)
			}
		})
	}
}

func TestAgyAlwaysPrintsEmptyObject(t *testing.T) {
	cases := []struct {
		name    string
		env     envMap
		args    []string
		stdin   string
		post    Poster
		wantErr string
	}{
		{name: "oneshot", env: envMap{"JAXFLOW_ONESHOT": "1"}, args: []string{"agy-stop"}},
		{name: "missing tmux", env: envMap{}, args: []string{"agy-stop"}},
		{name: "bad conversation", env: envMap{"TMUX": "x", "TMUX_PANE": "%1"}, args: []string{"agy-stop"}, stdin: `{"cwd":"/repos/app","conversationId":"nope"}`},
		{name: "second invocation", env: envMap{"TMUX": "x", "TMUX_PANE": "%1"}, args: []string{"agy-userprompt"}, stdin: `{"cwd":"/repos/app","conversationId":"` + testUUID + `","invocationNum":2}`},
		{
			name:  "post error",
			env:   envMap{"TMUX": "x", "TMUX_PANE": "%1"},
			args:  []string{"agy-userprompt"},
			stdin: `{"cwd":"/repos/app","conversationId":"` + testUUID + `"}`,
			post:  func(string, map[string]any) (map[string]any, error) { return nil, errors.New("boom") },
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := baseOptions(t, tc.env)
			runner, _ := testRunner(t, "/repos/app", "sess-lead")
			opts.Run = runner
			if tc.post != nil {
				opts.Post = tc.post
			} else {
				poster, _ := testPoster(map[string]any{"ok": true})
				opts.Post = poster
			}
			code, stdout, _ := runHook(t, opts, tc.stdin, tc.args...)
			if code != 0 {
				t.Fatalf("exit = %d", code)
			}
			if stdout.String() != "{}\n" {
				t.Fatalf("stdout = %q", stdout.String())
			}
		})
	}
}

func TestUnknownModeMessage(t *testing.T) {
	opts := baseOptions(t, envMap{})
	code, _, stderr := runHook(t, opts, "", "not-a-mode")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if !strings.Contains(stderr.String(), "unknown mode") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func TestCapsuleDurationBounds(t *testing.T) {
	cases := []struct {
		tag     string
		status  string
		minutes int
		tail    bool
	}{
		{"0m", "", 0, true},
		{"1m", "waiting", 1, false},
		{"480m", "waiting", 480, false},
		{"481m", "", 0, true},
		{"8h", "waiting", 480, false},
		{"9h", "", 0, true},
	}
	for _, tc := range cases {
		payload, _ := classifyTurnStopped("[JAXFLOW: waiting ~" + tc.tag + "] hello")
		if tc.tail {
			if _, ok := payload["message_tail"]; !ok {
				t.Fatalf("%s: expected message_tail, got %v", tc.tag, payload)
			}
			continue
		}
		if payload["capsule_status"] != tc.status {
			t.Fatalf("%s: status = %v", tc.tag, payload["capsule_status"])
		}
		if int(payload["capsule_minutes"].(int)) != tc.minutes {
			t.Fatalf("%s: minutes = %v", tc.tag, payload["capsule_minutes"])
		}
		if payload["excerpt"] != "hello" {
			t.Fatalf("%s: excerpt = %v", tc.tag, payload["excerpt"])
		}
	}
}

func TestMergeQuestionOverridesCapsuleAndLastWins(t *testing.T) {
	payload := map[string]any{
		"cwd":                    "/repos/app",
		"last_assistant_message": "[JAXFLOW: done] posso mergear `feat/a` em `main`?\nmay i merge `feat/b` into `release`?",
	}
	runner, _ := testRunner(t, "/repos/app", "")
	got, source := stopPayload("codex-stop", payload, runner)
	if source != "deterministic" || got["capsule_rule"] != "merge-question" {
		t.Fatalf("payload = %v, source = %s", got, source)
	}
	if got["merge_branch"] != "feat/b" || got["merge_target"] != "release" {
		t.Fatalf("merge = %v -> %v", got["merge_branch"], got["merge_target"])
	}
	if got["merge_head_sha"] != "0123456789abcdef0123456789abcdef01234567" {
		t.Fatalf("sha = %v", got["merge_head_sha"])
	}
	if got["merge_ask"] != 1 {
		t.Fatalf("merge_ask = %v", got["merge_ask"])
	}
}

func TestNoMergeQuestionKeepsCapsuleAndAddsZero(t *testing.T) {
	payload := map[string]any{"last_assistant_message": "[JAXFLOW: needs_input] waiting"}
	runner, _ := testRunner(t, "/repos/app", "")
	got, _ := stopPayload("claude-stop", payload, runner)
	if got["capsule_status"] != "needs_input" || got["merge_ask"] != 0 {
		t.Fatalf("payload = %v", got)
	}
	if _, ok := got["merge_branch"]; ok {
		t.Fatalf("unexpected merge_branch")
	}
}

func TestRedactionRunsBeforeTailSlice(t *testing.T) {
	secret := "supersecretvalue123"
	message := strings.Repeat("a", 1990) + " api_key=" + secret
	payload, _ := classifyTurnStopped(message)
	tail, ok := payload["message_tail"].(string)
	if !ok {
		t.Fatalf("payload = %v", payload)
	}
	if strings.Contains(tail, secret) {
		t.Fatal("secret survived")
	}
	if len([]rune(tail)) > 2000 {
		t.Fatalf("tail runes = %d", len([]rune(tail)))
	}
}

func TestThrottleOnePerBucketAndSweep(t *testing.T) {
	root := t.TempDir()
	now := time.Unix(1700000000, 0)
	first, err := claimToolBucket("pane-1", now, root)
	if err != nil || !first {
		t.Fatalf("first = %v, %v", first, err)
	}
	second, err := claimToolBucket("pane-1", now, root)
	if err != nil || second {
		t.Fatalf("second = %v, %v", second, err)
	}
	other, err := claimToolBucket("pane-2", now, root)
	if err != nil || !other {
		t.Fatalf("other = %v, %v", other, err)
	}
	old := filepath.Join(root, "old-1")
	if err := os.WriteFile(old, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := claimToolBucket("pane-3", now, root); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Fatalf("old marker survived: %v", err)
	}
}

func TestThrottleConcurrentClaimOnlyOneWins(t *testing.T) {
	root := t.TempDir()
	now := time.Unix(1700000000, 0)
	var wg sync.WaitGroup
	results := make(chan bool, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ok, err := claimToolBucket("pane", now, root)
			if err != nil {
				t.Error(err)
			}
			results <- ok
		}()
	}
	wg.Wait()
	close(results)
	wins := 0
	for result := range results {
		if result {
			wins++
		}
	}
	if wins != 1 {
		t.Fatalf("wins = %d", wins)
	}
}

func jsonMarshal(value any) (string, error) {
	raw, err := json.Marshal(value)
	return string(raw), err
}

func TestClaudeRequiresTmuxButCodexDoesNot(t *testing.T) {
	top := "/repos/app"
	body, _ := jsonMarshal(map[string]any{"cwd": top, "session_id": testUUID, "tool_name": "Bash"})
	opts := baseOptions(t, envMap{})
	runner, _ := testRunner(t, top, "sess")
	opts.Run = runner
	poster, calls := testPoster(map[string]any{"ok": true})
	opts.Post = poster
	code, _, _ := runHook(t, opts, body, "claude-toolused")
	if code != 0 || len(*calls) != 0 {
		t.Fatalf("claude without tmux posted: %d %v", code, *calls)
	}
	code, _, _ = runHook(t, opts, body, "codex-toolused")
	if code != 0 || len(*calls) != 1 {
		t.Fatalf("codex without tmux = %d, posts = %d", code, len(*calls))
	}
}

func TestSessionRegistrationFailureKeepsEventPost(t *testing.T) {
	top := "/repos/app"
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, top, "sess-lead")
	opts.Run = runner
	var urls []string
	opts.Post = func(url string, payload map[string]any) (map[string]any, error) {
		urls = append(urls, url)
		if strings.HasSuffix(url, "/sessions") {
			return nil, errors.New("sessions down")
		}
		return map[string]any{"ok": true}, nil
	}
	body, _ := jsonMarshal(map[string]any{"cwd": top, "session_id": testUUID})
	code, _, _ := runHook(t, opts, body, "claude-userprompt")
	if code != 0 || len(urls) != 2 || !strings.HasSuffix(urls[1], "/events") {
		t.Fatalf("code = %d, urls = %v", code, urls)
	}
}

func TestOneshotSuppressesEveryMode(t *testing.T) {
	top := "/repos/app"
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1", "JAXFLOW_ONESHOT": "1"})
	runner, calls := testRunner(t, top, "sess")
	opts.Run = runner
	poster, posts := testPoster(map[string]any{"ok": true})
	opts.Post = poster
	body, _ := jsonMarshal(map[string]any{"cwd": top, "session_id": testUUID, "tool_name": "Bash"})
	for _, mode := range []string{"claude-pretool", "codex-stop", "agy-stop"} {
		if code, _, _ := runHook(t, opts, body, mode); code != 0 {
			t.Fatalf("%s exit = %d", mode, code)
		}
	}
	if len(*posts) != 0 || len(*calls) != 0 {
		t.Fatalf("oneshot did work: posts=%d runs=%d", len(*posts), len(*calls))
	}
}

func TestClassifierKickOnlyForTextStops(t *testing.T) {
	top := "/repos/app"
	for _, tc := range []struct {
		mode string
		msg  string
		want int
	}{
		{"claude-stop", "just talking", 1},
		{"claude-stop", "[JAXFLOW: done] finished", 0},
	} {
		opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
		runner, _ := testRunner(t, top, "sess")
		opts.Run = runner
		poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 9}})
		opts.Post = poster
		kicked := 0
		opts.Kick = func() { kicked++ }
		body, _ := jsonMarshal(map[string]any{"cwd": top, "session_id": testUUID, "last_assistant_message": tc.msg})
		_, _, _ = runHook(t, opts, body, tc.mode)
		if kicked != tc.want {
			t.Fatalf("%q kicked = %d, want %d", tc.msg, kicked, tc.want)
		}
	}
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1", "JAXFLOW_NO_CLASSIFY_KICK": "1"})
	runner, calls := testRunner(t, top, "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 9}})
	opts.Post = poster
	body, _ := jsonMarshal(map[string]any{"cwd": top, "session_id": testUUID, "last_assistant_message": "text"})
	_, _, _ = runHook(t, opts, body, "claude-stop")
	for _, call := range *calls {
		if call.argv[0] == "systemctl" {
			t.Fatalf("classifier kicked despite disable: %v", call.argv)
		}
	}
}

func TestAgyStopKicksOnMessageTail(t *testing.T) {
	top := "/repos/app"
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, top, "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true})
	opts.Post = poster
	kicked := 0
	opts.Kick = func() { kicked++ }
	body, _ := jsonMarshal(map[string]any{
		"cwd": top, "conversationId": testUUID, "transcriptPath": "/nonexistent",
	})
	_, _, _ = runHook(t, opts, body, "agy-stop")
	if kicked != 0 {
		t.Fatalf("empty agy-stop kicked = %d", kicked)
	}
}
