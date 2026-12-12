package hook

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

type agyStatusPost struct {
	method string
	header http.Header
	body   core.AgyStatusObservation
	raw    map[string]any
}

func newAgyStatusCollector(t *testing.T) (*httptest.Server, *[]agyStatusPost) {
	t.Helper()
	posts := &[]agyStatusPost{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var decoded core.AgyStatusObservation
		_ = json.Unmarshal(body, &decoded)
		var asMap map[string]any
		_ = json.Unmarshal(body, &asMap)
		*posts = append(*posts, agyStatusPost{method: r.Method, header: r.Header.Clone(), body: decoded, raw: asMap})
		_, _ = w.Write([]byte(`{"ok":true,"data":{"accepted":true}}`))
	}))
	t.Cleanup(server.Close)
	return server, posts
}

func agyStatusEnv(apiURL string) envMap {
	return envMap{
		"TMUX":          "/tmp/tmux-1000/default,123,0",
		"TMUX_PANE":     "%3",
		"JAXOS_API_URL": apiURL,
	}
}

func agyStatusOptions(t *testing.T, apiURL string, stat *host.ProcStat, readErr error) Options {
	t.Helper()
	opts := baseOptions(t, agyStatusEnv(apiURL))
	opts.Getppid = func() int { return 100 }
	opts.ReadProcStat = func(int) (*host.ProcStat, error) {
		if readErr != nil {
			return nil, readErr
		}
		clone := *stat
		return &clone, nil
	}
	opts.Run, _ = testRunner(t, "/home/rafa/repos/app", "agent")
	return opts
}

func validAgyProcStat() *host.ProcStat {
	return &host.ProcStat{PID: 100, Comm: "agy", State: "S", StartTime: 200}
}

func agyStatusSample(t *testing.T, document map[string]any) string {
	t.Helper()
	encoded, err := json.Marshal(document)
	if err != nil {
		t.Fatal(err)
	}
	return string(encoded)
}

func agyStatusRun(raw string, opts Options) error {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	o := newOptions(opts)
	return observeAgyStatus(ctx, []byte(raw), o.now(), o)
}

func subagentStatuses(statuses ...string) []any {
	entries := make([]any, 0, len(statuses))
	for _, status := range statuses {
		entries = append(entries, map[string]any{"status": status})
	}
	return entries
}

func TestAgyStatusLineDelegatePassthrough(t *testing.T) {
	input := "{\"first\":1}\n\n"
	stdout, stderr := &bytes.Buffer{}, &bytes.Buffer{}
	opts := Options{
		LookupEnv: func(string) (string, bool) { return "", false },
		Stdin:     strings.NewReader(input),
		Stdout:    stdout,
		Stderr:    stderr,
		ObserveAgyStatus: func(context.Context, []byte, time.Time) error {
			return errors.New("observer down")
		},
	}
	code := Run([]string{"agy-statusline", "--", "cat; printf 'delegate stderr\\n' >&2; exit 7"}, opts)
	if code != 7 {
		t.Fatalf("code = %d", code)
	}
	if stdout.String() != input {
		t.Fatalf("stdout = %q", stdout.String())
	}
	if stderr.String() != "delegate stderr\n" {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

func TestAgyStatusLineOversizedInputSkipsObserver(t *testing.T) {
	input := strings.Repeat("a", (1<<20)+10)
	stdout := &bytes.Buffer{}
	observed := 0
	opts := Options{
		LookupEnv: func(string) (string, bool) { return "", false },
		Stdin:     strings.NewReader(input),
		Stdout:    stdout,
		Stderr:    &bytes.Buffer{},
		ObserveAgyStatus: func(context.Context, []byte, time.Time) error {
			observed++
			return nil
		},
	}
	code := Run([]string{"agy-statusline", "--", "cat"}, opts)
	if code != 0 || stdout.Len() != len(input) || observed != 0 {
		t.Fatalf("code = %d, stdout = %d bytes, observed = %d", code, stdout.Len(), observed)
	}
}

func TestAgyStatusLineRejectsMalformedArguments(t *testing.T) {
	opts := baseOptions(t, envMap{})
	code, stdout, stderr := runHook(t, opts, "{}", "agy-statusline", "--", "echo", "unquoted")
	if code != 2 || stdout.Len() != 0 || !strings.Contains(stderr.String(), "usage:") {
		t.Fatalf("code = %d, stdout = %q, stderr = %q", code, stdout, stderr)
	}
}

func TestAgyStatusLineDelegateSignal(t *testing.T) {
	opts := baseOptions(t, envMap{})
	code, stdout, stderr := runHook(t, opts, "{}", "agy-statusline", "--",
		"printf 'out'; printf 'err' >&2; kill -TERM $$")
	if code != 143 || stdout.String() != "out" || stderr.String() != "err" {
		t.Fatalf("code = %d, stdout = %q, stderr = %q", code, stdout, stderr)
	}
}

func TestAgyStatusLineDelegateThatIgnoresStdin(t *testing.T) {
	stdout := &bytes.Buffer{}
	opts := Options{
		LookupEnv:        func(string) (string, bool) { return "", false },
		Stdin:            strings.NewReader("ignored\n"),
		Stdout:           stdout,
		Stderr:           &bytes.Buffer{},
		ObserveAgyStatus: func(context.Context, []byte, time.Time) error { return nil },
	}
	code := Run([]string{"agy-statusline", "--", "printf 'done\\n'; exit 3"}, opts)
	if code != 3 || stdout.String() != "done\n" {
		t.Fatalf("code = %d, stdout = %q", code, stdout.String())
	}
}

func TestAgyStatusLineWithoutDelegateDrainsInput(t *testing.T) {
	stdout := &bytes.Buffer{}
	var observed []byte
	opts := Options{
		LookupEnv: func(string) (string, bool) { return "", false },
		Stdin:     strings.NewReader("payload"),
		Stdout:    stdout,
		Stderr:    &bytes.Buffer{},
		ObserveAgyStatus: func(_ context.Context, raw []byte, _ time.Time) error {
			observed = append([]byte(nil), raw...)
			return nil
		},
	}
	code := Run([]string{"agy-statusline"}, opts)
	if code != 0 || stdout.Len() != 0 || string(observed) != "payload" {
		t.Fatalf("code = %d, stdout = %q, observed = %q", code, stdout.String(), observed)
	}
}

func TestAgyStatusLineObserverPublishesCounts(t *testing.T) {
	server, posts := newAgyStatusCollector(t)
	opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
	receivedAt := opts.Now()
	clock := receivedAt
	opts.Now = func() time.Time { return clock }
	run := opts.Run
	opts.Run = func(ctx context.Context, args []string, cwd string) (Result, error) {
		if _, ok := ctx.Deadline(); !ok {
			t.Error("observer command has no deadline")
		}
		clock = receivedAt.Add(time.Second)
		return run(ctx, args, cwd)
	}
	sequence := [][]string{
		{"done"},
		{"running", "running"},
		{"running"},
		{},
	}
	for step, statuses := range sequence {
		clock = receivedAt
		raw := agyStatusSample(t, map[string]any{
			"conversation_id": testUUID,
			"cwd":             "/home/rafa/repos/app",
			"workspace":       map[string]any{"project_dir": "/home/rafa/repos/elsewhere"},
			"subagents":       subagentStatuses(statuses...),
		})
		if err := agyStatusRun(raw, opts); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
	}
	want := []int{0, 2, 1, 0}
	if len(*posts) != len(want) {
		t.Fatalf("posts = %d", len(*posts))
	}
	for i, post := range *posts {
		if post.method != http.MethodPost {
			t.Fatalf("post %d method = %s", i, post.method)
		}
		if post.header.Get("Content-Type") != "application/json" {
			t.Fatalf("post %d content-type = %q", i, post.header.Get("Content-Type"))
		}
		if post.header.Get("Origin") != "" || post.header.Get("Sec-Fetch-Site") != "" {
			t.Fatalf("post %d carried a browser header: %v", i, post.header)
		}
		if post.body.RunningCount != want[i] {
			t.Fatalf("post %d count = %d", i, post.body.RunningCount)
		}
		if post.body.Project != "app" || post.body.Pane != "%3" || post.body.TmuxIncarnation != "123:456" {
			t.Fatalf("post %d identity = %+v", i, post.body)
		}
		if post.body.PID != 100 || post.body.StartTime != 200 {
			t.Fatalf("post %d producer = %d/%d", i, post.body.PID, post.body.StartTime)
		}
		if post.body.ConversationID != testUUID {
			t.Fatalf("post %d conversation = %q", i, post.body.ConversationID)
		}
		if !post.body.ObservedAt.Equal(receivedAt) {
			t.Fatalf("post %d observed_at = %s", i, post.body.ObservedAt)
		}
	}
	if len((*posts)[0].raw) != 8 {
		t.Fatalf("unexpected request fields: %v", (*posts)[0].raw)
	}
	for _, key := range []string{"project", "pane", "tmux_incarnation", "pid", "start_time", "conversation_id", "running_count", "observed_at"} {
		if _, ok := (*posts)[0].raw[key]; !ok {
			t.Fatalf("missing request field %q", key)
		}
	}
}

func TestAgyStatusLineObserverNullSubagentsIsZero(t *testing.T) {
	server, posts := newAgyStatusCollector(t)
	opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
	raw := agyStatusSample(t, map[string]any{
		"conversation_id": testUUID,
		"cwd":             "/home/rafa/repos/app",
		"subagents":       nil,
	})
	if err := agyStatusRun(raw, opts); err != nil {
		t.Fatal(err)
	}
	if len(*posts) != 1 || (*posts)[0].body.RunningCount != 0 {
		t.Fatalf("posts = %+v", *posts)
	}
}

func TestAgyStatusLineObserverStartupClear(t *testing.T) {
	server, posts := newAgyStatusCollector(t)
	opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
	raw := agyStatusSample(t, map[string]any{
		"conversation_id": "",
		"cwd":             "/home/rafa/repos/app",
		"subagents":       subagentStatuses("running"),
	})
	if err := agyStatusRun(raw, opts); err != nil {
		t.Fatal(err)
	}
	if len(*posts) != 1 {
		t.Fatalf("posts = %d", len(*posts))
	}
	post := (*posts)[0].body
	if post.Project != "" || post.ConversationID != "" || post.RunningCount != 0 {
		t.Fatalf("startup clear = %+v", post)
	}
}

func TestAgyStatusLineObserverSkipsInvalidSamples(t *testing.T) {
	cases := map[string]map[string]any{
		"missing conversation": {"cwd": "/home/rafa/repos/app", "subagents": subagentStatuses("running")},
		"non-string conversation": {
			"conversation_id": 3, "cwd": "/home/rafa/repos/app", "subagents": subagentStatuses("running"),
		},
		"invalid conversation": {
			"conversation_id": "nope", "cwd": "/home/rafa/repos/app", "subagents": subagentStatuses("running"),
		},
		"missing subagents": {"conversation_id": testUUID, "cwd": "/home/rafa/repos/app"},
		"entry without status": {
			"conversation_id": testUUID, "cwd": "/home/rafa/repos/app", "subagents": []any{map[string]any{"other": "x"}},
		},
		"entry not an object": {
			"conversation_id": testUUID, "cwd": "/home/rafa/repos/app", "subagents": []any{"running"},
		},
	}
	for name, document := range cases {
		t.Run(name, func(t *testing.T) {
			server, posts := newAgyStatusCollector(t)
			opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
			if err := agyStatusRun(agyStatusSample(t, document), opts); err != nil {
				t.Fatal(err)
			}
			if len(*posts) != 0 {
				t.Fatalf("posts = %+v", *posts)
			}
		})
	}
}

func TestAgyStatusLineObserverSkipsInvalidEnvironment(t *testing.T) {
	server, posts := newAgyStatusCollector(t)
	sample := agyStatusSample(t, map[string]any{
		"conversation_id": testUUID,
		"cwd":             "/home/rafa/repos/app",
		"subagents":       subagentStatuses("running"),
	})
	cases := map[string]Options{
		"malformed document": {LookupEnv: agyStatusEnv(server.URL).lookup},
		"wrong parent command": func() Options {
			opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
			opts.ReadProcStat = func(int) (*host.ProcStat, error) {
				return &host.ProcStat{PID: 100, Comm: "bash", State: "S", StartTime: 200}, nil
			}
			return opts
		}(),
		"zombie parent": func() Options {
			opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
			opts.ReadProcStat = func(int) (*host.ProcStat, error) {
				return &host.ProcStat{PID: 100, Comm: "agy", State: "Z", StartTime: 200}, nil
			}
			return opts
		}(),
		"pid mismatch": func() Options {
			opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
			opts.ReadProcStat = func(int) (*host.ProcStat, error) {
				return &host.ProcStat{PID: 999, Comm: "agy", State: "S", StartTime: 200}, nil
			}
			return opts
		}(),
		"proc read error": agyStatusOptions(t, server.URL, validAgyProcStat(), errors.New("boom")),
		"missing tmux": func() Options {
			opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
			opts.LookupEnv = envMap{"TMUX_PANE": "%3", "JAXOS_API_URL": server.URL}.lookup
			return opts
		}(),
		"tmux unavailable": func() Options {
			opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
			opts.Run = func(context.Context, []string, string) (Result, error) { return Result{Code: 1}, nil }
			return opts
		}(),
		"external base url": agyStatusOptions(t, "http://example.com:3100", validAgyProcStat(), nil),
	}
	for name, opts := range cases {
		t.Run(name, func(t *testing.T) {
			raw := sample
			if name == "malformed document" {
				raw = "{"
			}
			if err := agyStatusRun(raw, opts); err != nil {
				t.Fatal(err)
			}
			if len(*posts) != 0 {
				t.Fatalf("posts = %+v", *posts)
			}
		})
	}
}

func TestAgyStatusLineObserverDeclinesRedirect(t *testing.T) {
	var targetHits int
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetHits++
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer target.Close()
	source := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", target.URL+"/collect")
		w.WriteHeader(http.StatusTemporaryRedirect)
	}))
	defer source.Close()
	opts := agyStatusOptions(t, source.URL, validAgyProcStat(), nil)
	raw := agyStatusSample(t, map[string]any{
		"conversation_id": testUUID,
		"cwd":             "/home/rafa/repos/app",
		"subagents":       subagentStatuses("running"),
	})
	if err := agyStatusRun(raw, opts); err != nil {
		t.Fatal(err)
	}
	if targetHits != 0 {
		t.Fatalf("redirect target received %d requests", targetHits)
	}
}

func TestAgyStatusLineObserverDeadline(t *testing.T) {
	received, release := make(chan struct{}, 1), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		received <- struct{}{}
		<-release
	}))
	defer server.Close()
	defer close(release)
	opts := agyStatusOptions(t, server.URL, validAgyProcStat(), nil)
	opts.Stdin = strings.NewReader(`{"conversation_id":""}`)
	done := make(chan int, 1)
	go func() { done <- Run([]string{"agy-statusline", "--", "printf 'delegate'; exit 7"}, opts) }()
	select {
	case code := <-done:
		if code != 7 || opts.Stdout.(*bytes.Buffer).String() != "delegate" || len(received) != 1 {
			t.Fatalf("code = %d, stdout = %q, requests = %d", code, opts.Stdout, len(received))
		}
	case <-time.After(time.Second):
		t.Fatal("delegate waited for the blocked endpoint")
	}
}
