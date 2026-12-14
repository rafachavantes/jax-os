package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	httpBaselineFixtureVersion = 1
	httpBaselineTrials         = 20
	baselineHTTPThreadID       = "11111111-2222-3333-4444-555555555555"
)

const baselineWaitTimeout = 10 * time.Second

type baselineRoute struct {
	path       string
	label      string
	collectors []string
	holdKind   string
}

var httpBaselineRoutes = []baselineRoute{
	{path: "/api/mission/hub", label: "hub", collectors: []string{"tmux-panes", "codex-snapshot"}, holdKind: "tmux-panes"},
	{path: "/api/mission/worktrees", label: "worktrees", collectors: []string{"git-worktree"}, holdKind: "git-worktree"},
	{path: "/api/mission/prs", label: "prs", collectors: []string{"git-remote", "gh-viewer", "gh-pr-list"}, holdKind: "gh-pr-list"},
}

var httpBaselineModes = []string{"cold", "warm", "overlap-cold"}

func newFileTestEnv(t *testing.T, mutate func(*Options)) (*testEnv, string) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "jaxos.db")
	var fileHandle *db.DbHandle
	env := newTestEnv(t, func(opts *Options) {
		h, err := db.OpenFile(context.Background(), dbPath)
		if err != nil {
			t.Fatalf("OpenFile: %v", err)
		}
		t.Cleanup(func() { _ = h.Close() })
		fileHandle = h
		opts.DB = h
		opts.LookupEnv = func(string) (string, bool) { return "", false }
		if mutate != nil {
			mutate(opts)
		}
	})
	env.handle = fileHandle
	return env, dbPath
}

func newLoopbackClient() *http.Client {
	return &http.Client{
		Timeout: 5 * time.Second,
		Transport: &http.Transport{
			Proxy:              nil,
			DisableCompression: true,
			DisableKeepAlives:  true,
		},
	}
}

type httpResult struct {
	latency time.Duration
	status  int
	body    []byte
	err     error
}

func timedRequest(ctx context.Context, client *http.Client, method, target, body string, headers map[string]string) httpResult {
	var reader io.Reader
	if body != "" {
		reader = strings.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, target, reader)
	if err != nil {
		return httpResult{err: err}
	}
	for key, value := range headers {
		req.Header.Set(key, value)
	}
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return httpResult{latency: time.Since(start), err: err}
	}
	data, readErr := io.ReadAll(resp.Body)
	elapsed := time.Since(start)
	_ = resp.Body.Close()
	return httpResult{latency: elapsed, status: resp.StatusCode, body: data, err: readErr}
}

type stubCounter struct {
	mu    sync.Mutex
	calls int64
	total time.Duration
}

func (c *stubCounter) add(duration time.Duration) {
	c.mu.Lock()
	c.calls++
	c.total += duration
	c.mu.Unlock()
}

func (c *stubCounter) snapshot() (int64, time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls, c.total
}

func newStubCounters() map[string]*stubCounter {
	counters := make(map[string]*stubCounter)
	for _, name := range []string{"tmux-panes", "codex-snapshot", "git-worktree", "git-remote", "gh-viewer", "gh-pr-list"} {
		counters[name] = &stubCounter{}
	}
	return counters
}

type collectorHold struct {
	kind    string
	entered chan struct{}
	release chan struct{}
	once    sync.Once
}

func newCollectorHold(kind string) *collectorHold {
	return &collectorHold{kind: kind, entered: make(chan struct{}), release: make(chan struct{})}
}

func (h *collectorHold) hit(ctx context.Context, kind string) {
	if h == nil || h.kind != kind {
		return
	}
	h.once.Do(func() { close(h.entered) })
	select {
	case <-h.release:
	case <-ctx.Done():
	}
}

func (h *collectorHold) unlock() func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			if h != nil {
				close(h.release)
			}
		})
	}
}

type httpFixture struct {
	env      *testEnv
	dbPath   string
	root     string
	server   *httptest.Server
	client   *http.Client
	counters map[string]*stubCounter
}

func baselineRunnerResponse(cmd host.Command) (string, host.CommandResult, error) {
	switch {
	case cmd.Name == "git" && len(cmd.Args) >= 4 && cmd.Args[2] == "worktree" && cmd.Args[3] == "list":
		return "git-worktree", host.CommandResult{Stdout: "worktree " + cmd.Args[1] + "\nbranch refs/heads/main\n"}, nil
	case cmd.Name == "git" && len(cmd.Args) >= 5 && cmd.Args[2] == "remote" && cmd.Args[3] == "get-url" && cmd.Args[4] == "origin":
		return "git-remote", host.CommandResult{Stdout: "git@github.com:o/r.git\n"}, nil
	case cmd.Name == "gh" && len(cmd.Args) >= 1 && cmd.Args[0] == "api":
		return "gh-viewer", host.CommandResult{Stdout: "viewer\n"}, nil
	case cmd.Name == "gh" && len(cmd.Args) >= 1 && cmd.Args[0] == "pr":
		return "gh-pr-list", host.CommandResult{Stdout: onePrJSON}, nil
	default:
		return "", host.CommandResult{}, fmt.Errorf("unexpected command: %s %v", cmd.Name, cmd.Args)
	}
}

func newHTTPFixture(t *testing.T, hold *collectorHold, entries chan<- struct{}) *httpFixture {
	t.Helper()
	counters := newStubCounters()
	livePane := host.LivePane{
		Pane: "%1", Incarnation: "10:20", SessionName: "agent", CurrentCommand: "codex",
		PaneTitle: "work | proj | " + baselineHTTPThreadID,
	}
	owner := "proj"
	snapshot := &core.CodexSnapshot{
		Ok:              true,
		LoadedThreadIDs: []string{baselineHTTPThreadID},
		Threads: []core.CodexThread{{
			ThreadID: baselineHTTPThreadID, Owner: &owner, Source: "cli", Status: "active",
		}},
	}
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		start := time.Now()
		kind, result, err := baselineRunnerResponse(cmd)
		if err != nil {
			return host.CommandResult{}, err
		}
		counters[kind].add(time.Since(start))
		hold.hit(context.Background(), kind)
		return result, nil
	}}
	env, dbPath := newFileTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return true }
		opts.WorkflowCodexPresent = func() bool { return true }
		opts.WorkflowCodexSnapshot = func(context.Context) (*core.CodexSnapshot, error) {
			start := time.Now()
			counters["codex-snapshot"].add(time.Since(start))
			hold.hit(context.Background(), "codex-snapshot")
			return snapshot, nil
		}
		opts.WorkflowTmuxPanes = func(ctx context.Context) ([]host.LivePane, error) {
			start := time.Now()
			panes := []host.LivePane{livePane}
			counters["tmux-panes"].add(time.Since(start))
			hold.hit(ctx, "tmux-panes")
			return panes, nil
		}
	})
	root := filepath.Join(env.userHome, "repos")
	writeProjectStatus(t, root, "proj")
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":true,"agents":{"codex":true}}}`, root))
	thread := baselineHTTPThreadID
	if _, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "proj", Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "codex-userprompt", HarnessSession: &thread, Payload: map[string]any{},
	}, true, true, env.now); err != nil {
		t.Fatal(err)
	}
	handler := env.srv.Handler()
	if entries != nil {
		handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case entries <- struct{}{}:
			default:
			}
			env.srv.Handler().ServeHTTP(w, r)
		})
	}
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	if !strings.HasPrefix(server.URL, "http://127.0.0.1:") {
		t.Fatalf("test server is not loopback: %s", server.URL)
	}
	client := newLoopbackClient()
	t.Cleanup(client.CloseIdleConnections)
	if env.handle.Path() == "" || env.handle.Path() != dbPath {
		t.Fatalf("file path = %q, dbPath = %q", env.handle.Path(), dbPath)
	}
	info, err := os.Stat(dbPath)
	if err != nil || info.Size() == 0 {
		t.Fatalf("db file stat = %v, %v", info, err)
	}
	return &httpFixture{
		env: env, dbPath: dbPath, root: root, server: server, client: client, counters: counters,
	}
}

func (f *httpFixture) collectorSnapshot() map[string]stubSnapshot {
	out := make(map[string]stubSnapshot, len(f.counters))
	for name, counter := range f.counters {
		calls, total := counter.snapshot()
		out[name] = stubSnapshot{Calls: calls, Duration: total}
	}
	return out
}

type stubSnapshot struct {
	Calls    int64
	Duration time.Duration
}

func classifyRouteResponse(route baselineRoute, result httpResult) (string, error) {
	if result.err != nil {
		if timeout, ok := result.err.(interface{ Timeout() bool }); ok && timeout.Timeout() {
			return "timeout", nil
		}
		return "client_error", nil
	}
	if result.status != http.StatusOK {
		return "http_status", nil
	}
	var body map[string]any
	if err := json.Unmarshal(result.body, &body); err != nil {
		return "decode_error", nil
	}
	if body["ok"] != true {
		return "not_ok", nil
	}
	data, ok := body["data"].(map[string]any)
	if !ok {
		return "", fmt.Errorf("data is not an object")
	}
	switch route.path {
	case "/api/mission/hub":
		if data["tmuxSource"] != "ok" || data["codexSource"] != "ok" {
			return "", fmt.Errorf("sources tmux=%v codex=%v", data["tmuxSource"], data["codexSource"])
		}
		byProject, ok := data["byProject"].(map[string]any)
		if !ok {
			return "", fmt.Errorf("byProject missing")
		}
		proj, ok := byProject["proj"].(map[string]any)
		if !ok {
			return "", fmt.Errorf("project proj missing")
		}
		sessions, ok := proj["codexSessions"].([]any)
		if !ok || len(sessions) != 1 {
			return "", fmt.Errorf("codexSessions = %v", proj["codexSessions"])
		}
		session, ok := sessions[0].(map[string]any)
		if !ok || session["threadId"] != baselineHTTPThreadID || session["status"] != "active" {
			return "", fmt.Errorf("codex session = %v", sessions[0])
		}
		terminal, ok := session["terminal"].(map[string]any)
		if !ok || terminal["pane"] != "%1" || terminal["tmuxIncarnation"] != "10:20" {
			return "", fmt.Errorf("codex terminal = %v", session["terminal"])
		}
	case "/api/mission/worktrees":
		proj, ok := data["proj"].(map[string]any)
		if !ok || proj["ok"] != true || proj["count"] != float64(0) {
			return "", fmt.Errorf("worktree result = %v", data["proj"])
		}
	case "/api/mission/prs":
		proj, ok := data["proj"].(map[string]any)
		if !ok || proj["ok"] != true {
			return "", fmt.Errorf("pr result = %v", data["proj"])
		}
		prs, ok := proj["prs"].([]any)
		if !ok || len(prs) != 1 {
			return "", fmt.Errorf("prs = %v", proj["prs"])
		}
		pr, ok := prs[0].(map[string]any)
		if !ok || pr["number"] != float64(1) || pr["title"] != "Fix" {
			return "", fmt.Errorf("pr = %v", prs[0])
		}
	}
	return "", nil
}

func requireRouteResponse(t *testing.T, route baselineRoute, result httpResult, what string) {
	t.Helper()
	category, err := classifyRouteResponse(route, result)
	if err != nil {
		t.Fatalf("%s response: %v", what, err)
	}
	if category != "" {
		t.Fatalf("%s response failed: %s", what, category)
	}
}

func TestFixtureHTTP(t *testing.T) {
	for _, route := range httpBaselineRoutes {
		for _, mode := range httpBaselineModes {
			t.Run(route.label+"/"+mode, func(t *testing.T) {
				sample, err := runHTTPTrial(t, route, mode, 1)
				if err != nil {
					t.Fatal(err)
				}
				if !sample.Success {
					t.Fatalf("sample = %+v", sample)
				}
				wantClients, wantCalls := 1, int64(1)
				switch mode {
				case "warm":
					wantCalls = 0
				case "overlap-cold":
					wantClients = 2
				}
				if sample.ClientCount != wantClients {
					t.Fatalf("client count = %d, want %d", sample.ClientCount, wantClients)
				}
				if err := assertCollectorCalls(sample.CollectorCalls, route.collectors, wantCalls); err != nil {
					t.Fatal(err)
				}
				if sample.Statuses[0] != http.StatusOK || sample.BodyBytes[0] <= 0 {
					t.Fatalf("first response = status %d bytes %d", sample.Statuses[0], sample.BodyBytes[0])
				}
				if wantClients == 1 {
					if sample.Statuses[1] != 0 || sample.BodyBytes[1] != 0 || sample.ClientLatencyUS[1] != 0 {
						t.Fatalf("unused second slot = %+v", sample)
					}
					if sample.DurationUS != sample.ClientLatencyUS[0] {
						t.Fatalf("duration = %d, latency = %d", sample.DurationUS, sample.ClientLatencyUS[0])
					}
				} else {
					if sample.Statuses[1] != http.StatusOK || sample.BodyBytes[1] <= 0 {
						t.Fatalf("second response = status %d bytes %d", sample.Statuses[1], sample.BodyBytes[1])
					}
					slowest := sample.ClientLatencyUS[0]
					if sample.ClientLatencyUS[1] > slowest {
						slowest = sample.ClientLatencyUS[1]
					}
					if sample.DurationUS != slowest {
						t.Fatalf("duration = %d, slowest latency = %d", sample.DurationUS, slowest)
					}
				}
			})
		}
	}

	t.Run("overlap cancellation", func(t *testing.T) {
		route := httpBaselineRoutes[1]
		start := time.Now()
		sample, err := runHTTPTrial(t, route, "overlap-cold", 1, httpTrialOptions{
			onHeld: func(cancel context.CancelFunc) { cancel() },
		})
		if err != nil {
			t.Fatal(err)
		}
		if elapsed := time.Since(start); elapsed > 5*time.Second {
			t.Fatalf("canceled trial took %v", elapsed)
		}
		if sample.Success || sample.FailureCategory == "" {
			t.Fatalf("canceled sample = %+v", sample)
		}
		if sample.ClientCount != 1 || sample.Statuses[1] != 0 || sample.BodyBytes[1] != 0 || sample.ClientLatencyUS[1] != 0 {
			t.Fatalf("canceled sample = %+v", sample)
		}
		if sample.DurationUS != sample.ClientLatencyUS[0] {
			t.Fatalf("duration = %d, latency = %d", sample.DurationUS, sample.ClientLatencyUS[0])
		}
	})

	t.Run("forced route failure", func(t *testing.T) {
		route := httpBaselineRoutes[1]
		sample, err := runHTTPTrial(t, route, "cold", 1, httpTrialOptions{
			prepare: func(fixture *httpFixture) error { return os.RemoveAll(fixture.root) },
		})
		if err != nil {
			t.Fatal(err)
		}
		if sample.Success || sample.FailureCategory != "not_ok" {
			t.Fatalf("failed sample = %+v", sample)
		}
		if sample.ClientCount != 1 || sample.Statuses[0] != http.StatusOK || sample.BodyBytes[0] <= 0 {
			t.Fatalf("failed sample = %+v", sample)
		}
		if sample.Statuses[1] != 0 || sample.BodyBytes[1] != 0 || sample.ClientLatencyUS[1] != 0 {
			t.Fatalf("unused second slot = %+v", sample)
		}
		if sample.DurationUS != sample.ClientLatencyUS[0] {
			t.Fatalf("duration = %d, latency = %d", sample.DurationUS, sample.ClientLatencyUS[0])
		}
	})

	t.Run("hub caches", func(t *testing.T) {
		route := httpBaselineRoutes[0]
		fixture := newHTTPFixture(t, nil, nil)
		first := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route.path, "", nil)
		requireRouteResponse(t, route, first, "first")
		before := fixture.collectorSnapshot()
		second := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route.path, "", nil)
		requireRouteResponse(t, route, second, "second")
		after := fixture.collectorSnapshot()
		if after["tmux-panes"].Calls != before["tmux-panes"].Calls || after["codex-snapshot"].Calls != before["codex-snapshot"].Calls {
			t.Fatalf("data cache hit repeated collectors: %v -> %v", before, after)
		}

		runID := "1234567890ab"
		if _, err := db.InsertWorkflowEvent(context.Background(), fixture.env.handle.Writer(), core.IngressEvent{
			RunID: &runID, Project: "proj", Role: "builder", Type: "run-started",
			Source: "deterministic", Emitter: "wrapper",
			Payload: map[string]any{"phase": "p1", "runtime": "claude", "kind": "build", "target": "feat/changed", "repo": "repo"},
		}, true, true, fixture.env.now); err != nil {
			t.Fatal(err)
		}
		fixture.env.srv.hubDataCache.Invalidate("hub")
		third := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route.path, "", nil)
		requireRouteResponse(t, route, third, "third")
		if !strings.Contains(string(third.body), `"runId":"1234567890ab"`) {
			t.Fatalf("data-only invalidation did not refresh projection: %s", third.body)
		}
		afterThird := fixture.collectorSnapshot()
		if afterThird["tmux-panes"].Calls != before["tmux-panes"].Calls || afterThird["codex-snapshot"].Calls != before["codex-snapshot"].Calls {
			t.Fatalf("live cache was not reused during data-only refresh: %v -> %v", before, afterThird)
		}

		fixture.env.srv.hubLiveCache.Invalidate("hub")
		fourth := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route.path, "", nil)
		requireRouteResponse(t, route, fourth, "fourth")
		afterFourth := fixture.collectorSnapshot()
		if afterFourth["tmux-panes"].Calls != before["tmux-panes"].Calls || afterFourth["codex-snapshot"].Calls != before["codex-snapshot"].Calls {
			t.Fatalf("data cache was not reused during live-only invalidation: %v -> %v", before, afterFourth)
		}
	})
}

func waitFor[T any](ch <-chan T, timeout time.Duration) (T, bool) {
	select {
	case value := <-ch:
		return value, true
	case <-time.After(timeout):
		var zero T
		return zero, false
	}
}

func drainChannel(ch <-chan struct{}) {
	for {
		select {
		case <-ch:
		default:
			return
		}
	}
}

type httpSample struct {
	Condition       string           `json:"condition"`
	Route           string           `json:"route"`
	Mode            string           `json:"mode"`
	Trial           int              `json:"trial"`
	FixtureVersion  int              `json:"fixture_version"`
	DurationUS      int64            `json:"duration_us"`
	ClientLatencyUS [2]int64         `json:"client_latency_us"`
	Statuses        [2]int           `json:"statuses"`
	BodyBytes       [2]int           `json:"body_bytes"`
	Success         bool             `json:"success"`
	FailureCategory string           `json:"failure_category,omitempty"`
	CacheState      string           `json:"cache_state"`
	ClientCount     int              `json:"client_count"`
	Provider        string           `json:"provider"`
	CollectorCalls  map[string]int64 `json:"collector_calls"`
	CollectorUS     map[string]int64 `json:"collector_us"`
}

func collectorDelta(before, after map[string]stubSnapshot, names []string) (map[string]int64, map[string]int64, error) {
	calls := make(map[string]int64, len(names))
	durations := make(map[string]int64, len(names))
	for _, name := range names {
		b := before[name]
		a := after[name]
		if a.Calls < b.Calls || a.Duration < b.Duration {
			return nil, nil, fmt.Errorf("collector %s moved backwards", name)
		}
		calls[name] = a.Calls - b.Calls
		durations[name] = (a.Duration - b.Duration).Microseconds()
	}
	return calls, durations, nil
}

func assertCollectorCalls(calls map[string]int64, names []string, want int64) error {
	for _, name := range names {
		if calls[name] != want {
			return fmt.Errorf("collector %s calls = %d, want %d", name, calls[name], want)
		}
	}
	return nil
}

func TestCollectorDelta(t *testing.T) {
	before := map[string]stubSnapshot{"c": {Calls: 1, Duration: 500 * time.Microsecond}}
	after := map[string]stubSnapshot{"c": {Calls: 2, Duration: 2 * time.Millisecond}}
	calls, durations, err := collectorDelta(before, after, []string{"c"})
	if err != nil {
		t.Fatal(err)
	}
	if calls["c"] != 1 || durations["c"] != 1500 {
		t.Fatalf("delta = calls %d duration %d, want 1 and 1500", calls["c"], durations["c"])
	}
	before = map[string]stubSnapshot{"c": {Duration: 400 * time.Nanosecond}}
	after = map[string]stubSnapshot{"c": {Duration: 900 * time.Nanosecond}}
	if _, durations, err = collectorDelta(before, after, []string{"c"}); err != nil {
		t.Fatal(err)
	}
	if durations["c"] != 0 {
		t.Fatalf("sub-microsecond delta = %d, want 0", durations["c"])
	}
}

func recordHTTPResult(sample *httpSample, index int, result httpResult) {
	sample.ClientLatencyUS[index] = result.latency.Microseconds()
	sample.Statuses[index] = result.status
	sample.BodyBytes[index] = len(result.body)
}

func maxLatencyUS(a, b int64) int64 {
	if b > a {
		return b
	}
	return a
}

type httpTrialOptions struct {
	prepare func(*httpFixture) error
	onHeld  func(context.CancelFunc)
}

func runHTTPTrial(t *testing.T, route baselineRoute, mode string, trial int, options ...httpTrialOptions) (httpSample, error) {
	t.Helper()
	var opts httpTrialOptions
	if len(options) > 0 {
		opts = options[0]
	}
	sample := httpSample{
		Condition:      route.label + "-" + mode,
		Route:          route.path,
		Mode:           mode,
		Trial:          trial,
		FixtureVersion: httpBaselineFixtureVersion,
		CacheState:     mode,
		Provider:       "stubbed",
	}

	var (
		fixture *httpFixture
		hold    *collectorHold
		unlock  func()
		entries chan struct{}
	)
	switch mode {
	case "cold", "warm":
		fixture = newHTTPFixture(t, nil, nil)
	case "overlap-cold":
		hold = newCollectorHold(route.holdKind)
		unlock = hold.unlock()
		defer unlock()
		entries = make(chan struct{}, 8)
		fixture = newHTTPFixture(t, hold, entries)
	default:
		return sample, fmt.Errorf("unknown mode %s", mode)
	}
	if opts.prepare != nil {
		if err := opts.prepare(fixture); err != nil {
			return sample, err
		}
	}
	target := fixture.server.URL + route.path

	if mode == "warm" {
		prime := timedRequest(context.Background(), fixture.client, http.MethodGet, target, "", nil)
		category, err := classifyRouteResponse(route, prime)
		if err != nil {
			return sample, fmt.Errorf("prime response: %w", err)
		}
		if category != "" {
			return sample, fmt.Errorf("prime failed: %s", category)
		}
	}
	before := fixture.collectorSnapshot()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var (
		first     httpResult
		second    httpResult
		hasSecond bool
	)
	switch mode {
	case "cold", "warm":
		sample.ClientCount = 1
		first = timedRequest(ctx, fixture.client, http.MethodGet, target, "", nil)
		recordHTTPResult(&sample, 0, first)
		sample.DurationUS = first.latency.Microseconds()
	case "overlap-cold":
		results := make(chan httpResult, 2)
		sample.ClientCount = 1
		go func() {
			results <- timedRequest(ctx, fixture.client, http.MethodGet, target, "", nil)
		}()
		if _, ok := waitFor(hold.entered, baselineWaitTimeout); !ok {
			unlock()
			cancel()
			if res, ok := waitFor(results, baselineWaitTimeout); ok {
				recordHTTPResult(&sample, 0, res)
				sample.DurationUS = res.latency.Microseconds()
			}
			return sample, fmt.Errorf("timed out waiting for held collector")
		}
		drainChannel(entries)
		if opts.onHeld != nil {
			opts.onHeld(cancel)
		}
		if ctx.Err() != nil {
			unlock()
			res, ok := waitFor(results, baselineWaitTimeout)
			if !ok {
				return sample, fmt.Errorf("canceled overlap request did not settle")
			}
			first = res
			recordHTTPResult(&sample, 0, first)
			sample.DurationUS = first.latency.Microseconds()
		} else {
			secondClient := newLoopbackClient()
			t.Cleanup(secondClient.CloseIdleConnections)
			sample.ClientCount = 2
			go func() {
				results <- timedRequest(ctx, secondClient, http.MethodGet, target, "", nil)
			}()
			if _, ok := waitFor(entries, baselineWaitTimeout); !ok {
				unlock()
				cancel()
				if res, ok := waitFor(results, baselineWaitTimeout); ok {
					recordHTTPResult(&sample, 0, res)
				}
				return sample, fmt.Errorf("timed out waiting for overlapping request")
			}
			unlock()
			firstRes, ok := waitFor(results, baselineWaitTimeout)
			if !ok {
				return sample, fmt.Errorf("first overlap request did not settle")
			}
			secondRes, ok := waitFor(results, baselineWaitTimeout)
			if !ok {
				return sample, fmt.Errorf("second overlap request did not settle")
			}
			first, second, hasSecond = firstRes, secondRes, true
			recordHTTPResult(&sample, 0, first)
			recordHTTPResult(&sample, 1, second)
			sample.DurationUS = maxLatencyUS(first.latency.Microseconds(), second.latency.Microseconds())
		}
	}

	after := fixture.collectorSnapshot()
	deltaCalls, deltaDur, err := collectorDelta(before, after, route.collectors)
	if err != nil {
		return sample, err
	}
	sample.CollectorCalls = deltaCalls
	sample.CollectorUS = deltaDur

	firstCategory, firstErr := classifyRouteResponse(route, first)
	if firstCategory != "" {
		sample.FailureCategory = firstCategory
		sample.Success = false
		return sample, nil
	}
	if firstErr != nil {
		return sample, fmt.Errorf("first response: %w", firstErr)
	}
	if hasSecond {
		secondCategory, secondErr := classifyRouteResponse(route, second)
		if secondCategory != "" {
			sample.FailureCategory = secondCategory
			sample.Success = false
			return sample, nil
		}
		if secondErr != nil {
			return sample, fmt.Errorf("second response: %w", secondErr)
		}
	}
	expectedCalls := int64(1)
	switch mode {
	case "warm":
		expectedCalls = 0
	case "overlap-cold":
		expectedCalls = 1
	}
	if err := assertCollectorCalls(deltaCalls, route.collectors, expectedCalls); err != nil {
		return sample, err
	}
	sample.Success = true
	return sample, nil
}

type baselineSample interface {
	baselineSuccess() bool
}

func (s httpSample) baselineSuccess() bool     { return s.Success }
func (s deliverySample) baselineSuccess() bool { return s.Success }

func runBaselineTrials[T baselineSample](t *testing.T, trials int, run func(*testing.T, int) (T, error)) {
	t.Helper()
	measured := 0
	for trial := 0; trial <= trials; trial++ {
		ok := t.Run(fmt.Sprintf("trial-%02d", trial), func(t *testing.T) {
			sample, fixtureErr := run(t, trial)
			if fixtureErr != nil {
				t.Fatal(fixtureErr)
			}
			if trial == 0 && !sample.baselineSuccess() {
				t.Fatal("fixture warm-up failed")
			}
			if trial > 0 {
				encoded, err := json.Marshal(sample)
				if err != nil {
					t.Fatal(err)
				}
				if len(encoded) == 0 {
					t.Fatal("empty sample output")
				}
				t.Logf("BASELINE %s", encoded)
				measured++
			}
		})
		if !ok {
			break
		}
	}
	if measured != trials {
		t.Fatalf("reported %d measured samples, want %d", measured, trials)
	}
}

func TestBaselineTrialCleanup(t *testing.T) {
	active := false
	runBaselineTrials(t, 1, func(t *testing.T, trial int) (httpSample, error) {
		if active {
			return httpSample{}, fmt.Errorf("trial %d started before cleanup", trial)
		}
		active = true
		t.Cleanup(func() { active = false })
		return httpSample{Success: true}, nil
	})
}

func TestBaselineHTTP(t *testing.T) {
	if os.Getenv("JAXOS_BASELINE") != "1" {
		t.Skip("set JAXOS_BASELINE=1 to run baseline HTTP workloads")
	}
	for _, route := range httpBaselineRoutes {
		for _, mode := range httpBaselineModes {
			condition := route.label + "-" + mode
			t.Run(condition, func(t *testing.T) {
				runBaselineTrials(t, httpBaselineTrials, func(t *testing.T, trial int) (httpSample, error) {
					return runHTTPTrial(t, route, mode, trial)
				})
			})
		}
	}
}
