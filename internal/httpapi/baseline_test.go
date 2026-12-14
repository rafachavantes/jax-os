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

var httpBaselineRoutes = []string{"/api/mission/hub", "/api/mission/worktrees", "/api/mission/prs"}

func routeLabel(route string) string {
	switch route {
	case "/api/mission/hub":
		return "hub"
	case "/api/mission/worktrees":
		return "worktrees"
	case "/api/mission/prs":
		return "prs"
	}
	return route
}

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
			Proxy:               nil,
			DisableCompression:  true,
			MaxIdleConnsPerHost: 4,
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

func routeCollectors(route string) []string {
	switch route {
	case "/api/mission/hub":
		return []string{"tmux-panes", "codex-snapshot"}
	case "/api/mission/worktrees":
		return []string{"git-worktree"}
	case "/api/mission/prs":
		return []string{"git-remote", "gh-viewer", "gh-pr-list"}
	}
	return nil
}

func routeHoldKind(route string) string {
	switch route {
	case "/api/mission/hub":
		return "tmux-panes"
	case "/api/mission/worktrees":
		return "git-worktree"
	case "/api/mission/prs":
		return "gh-pr-list"
	}
	return ""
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
	if ctx == nil {
		<-h.release
		return
	}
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
		hold.hit(nil, kind)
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

func verifyRouteResponse(route string, result httpResult) error {
	if result.err != nil {
		return fmt.Errorf("client error")
	}
	if result.status != http.StatusOK {
		return fmt.Errorf("status = %d", result.status)
	}
	var body map[string]any
	if err := json.Unmarshal(result.body, &body); err != nil {
		return fmt.Errorf("decode body: %w", err)
	}
	if body["ok"] != true {
		return fmt.Errorf("ok = %v", body["ok"])
	}
	data, ok := body["data"].(map[string]any)
	if !ok {
		return fmt.Errorf("data is not an object")
	}
	switch route {
	case "/api/mission/hub":
		if data["tmuxSource"] != "ok" || data["codexSource"] != "ok" {
			return fmt.Errorf("sources tmux=%v codex=%v", data["tmuxSource"], data["codexSource"])
		}
		byProject, ok := data["byProject"].(map[string]any)
		if !ok {
			return fmt.Errorf("byProject missing")
		}
		proj, ok := byProject["proj"].(map[string]any)
		if !ok {
			return fmt.Errorf("project proj missing")
		}
		sessions, ok := proj["codexSessions"].([]any)
		if !ok || len(sessions) != 1 {
			return fmt.Errorf("codexSessions = %v", proj["codexSessions"])
		}
		session := sessions[0].(map[string]any)
		if session["threadId"] != baselineHTTPThreadID || session["status"] != "active" {
			return fmt.Errorf("codex session = %v", session)
		}
		terminal, ok := session["terminal"].(map[string]any)
		if !ok || terminal["pane"] != "%1" || terminal["tmuxIncarnation"] != "10:20" {
			return fmt.Errorf("codex terminal = %v", session["terminal"])
		}
	case "/api/mission/worktrees":
		proj, ok := data["proj"].(map[string]any)
		if !ok || proj["ok"] != true || proj["count"] != float64(0) {
			return fmt.Errorf("worktree result = %v", data["proj"])
		}
	case "/api/mission/prs":
		proj, ok := data["proj"].(map[string]any)
		if !ok || proj["ok"] != true {
			return fmt.Errorf("pr result = %v", data["proj"])
		}
		prs, ok := proj["prs"].([]any)
		if !ok || len(prs) != 1 {
			return fmt.Errorf("prs = %v", proj["prs"])
		}
		pr := prs[0].(map[string]any)
		if pr["number"] != float64(1) || pr["title"] != "Fix" {
			return fmt.Errorf("pr = %v", pr)
		}
	}
	return nil
}

func TestFixtureHTTP(t *testing.T) {
	for _, route := range httpBaselineRoutes {
		t.Run(routeLabel(route), func(t *testing.T) {
			fixture := newHTTPFixture(t, nil, nil)
			if fixture.env.handle.Path() == "" || fixture.env.handle.Path() != fixture.dbPath {
				t.Fatalf("file path = %q, dbPath = %q", fixture.env.handle.Path(), fixture.dbPath)
			}
			info, err := os.Stat(fixture.dbPath)
			if err != nil || info.Size() == 0 {
				t.Fatalf("db file stat = %v, %v", info, err)
			}

			cold := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route, "", nil)
			if err := verifyRouteResponse(route, cold); err != nil {
				t.Fatalf("cold response: %v", err)
			}
			for _, name := range routeCollectors(route) {
				calls, _ := fixture.counters[name].snapshot()
				if calls != 1 {
					t.Fatalf("cold %s calls = %d, want 1", name, calls)
				}
			}

			before := fixture.collectorSnapshot()
			warm := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route, "", nil)
			if err := verifyRouteResponse(route, warm); err != nil {
				t.Fatalf("warm response: %v", err)
			}
			after := fixture.collectorSnapshot()
			for _, name := range routeCollectors(route) {
				if after[name].Calls != before[name].Calls {
					t.Fatalf("warm %s repeated expensive collector: %d -> %d", name, before[name].Calls, after[name].Calls)
				}
			}

			hold := newCollectorHold(routeHoldKind(route))
			unlock := hold.unlock()
			t.Cleanup(unlock)
			entries := make(chan struct{}, 8)
			overlap := newHTTPFixture(t, hold, entries)
			results := make(chan httpResult, 2)
			go func() {
				results <- timedRequest(context.Background(), overlap.client, http.MethodGet, overlap.server.URL+route, "", nil)
			}()
			waitSignal(t, "held collector", hold.entered)
			drainChannel(entries)
			go func() {
				results <- timedRequest(context.Background(), overlap.client, http.MethodGet, overlap.server.URL+route, "", nil)
			}()
			waitSignal(t, "second request", entries)
			unlock()
			first := <-results
			second := <-results
			if err := verifyRouteResponse(route, first); err != nil {
				t.Fatalf("overlap first response: %v", err)
			}
			if err := verifyRouteResponse(route, second); err != nil {
				t.Fatalf("overlap second response: %v", err)
			}
			for _, name := range routeCollectors(route) {
				calls, _ := overlap.counters[name].snapshot()
				if calls != 1 {
					t.Fatalf("overlap %s calls = %d, want 1 shared call", name, calls)
				}
			}
		})
	}

	t.Run("hub caches", func(t *testing.T) {
		fixture := newHTTPFixture(t, nil, nil)
		first := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+"/api/mission/hub", "", nil)
		if err := verifyRouteResponse("/api/mission/hub", first); err != nil {
			t.Fatal(err)
		}
		before := fixture.collectorSnapshot()
		second := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+"/api/mission/hub", "", nil)
		if err := verifyRouteResponse("/api/mission/hub", second); err != nil {
			t.Fatal(err)
		}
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
		third := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+"/api/mission/hub", "", nil)
		if err := verifyRouteResponse("/api/mission/hub", third); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(third.body), `"runId":"1234567890ab"`) {
			t.Fatalf("data-only invalidation did not refresh projection: %s", third.body)
		}
		afterThird := fixture.collectorSnapshot()
		if afterThird["tmux-panes"].Calls != before["tmux-panes"].Calls || afterThird["codex-snapshot"].Calls != before["codex-snapshot"].Calls {
			t.Fatalf("live cache was not reused during data-only refresh: %v -> %v", before, afterThird)
		}

		fixture.env.srv.hubLiveCache.Invalidate("hub")
		fourth := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+"/api/mission/hub", "", nil)
		if err := verifyRouteResponse("/api/mission/hub", fourth); err != nil {
			t.Fatal(err)
		}
		afterFourth := fixture.collectorSnapshot()
		if afterFourth["tmux-panes"].Calls != before["tmux-panes"].Calls || afterFourth["codex-snapshot"].Calls != before["codex-snapshot"].Calls {
			t.Fatalf("data cache was not reused during live-only invalidation: %v -> %v", before, afterFourth)
		}
	})
}

func waitSignal(t *testing.T, what string, ch <-chan struct{}) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(10 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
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

type httpPairResult struct {
	first  httpResult
	second httpResult
	start  time.Time
	end    time.Time
	err    error
}

func runConcurrentGET(ctx context.Context, firstURL, secondURL string, firstClient, secondClient *http.Client) httpPairResult {
	out := make(chan httpResult, 2)
	start := time.Now()
	go func() { out <- timedRequest(ctx, firstClient, http.MethodGet, firstURL, "", nil) }()
	go func() { out <- timedRequest(ctx, secondClient, http.MethodGet, secondURL, "", nil) }()
	first := <-out
	second := <-out
	return httpPairResult{first: first, second: second, start: start, end: time.Now()}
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

func failureCategory(result httpResult) string {
	if result.err != nil {
		if timeout, ok := result.err.(interface{ Timeout() bool }); ok && timeout.Timeout() {
			return "timeout"
		}
		return "client_error"
	}
	if result.status != http.StatusOK {
		return "http_status"
	}
	var decoded map[string]any
	if err := json.Unmarshal(result.body, &decoded); err != nil {
		return "decode_error"
	}
	if decoded["ok"] != true {
		return "not_ok"
	}
	return ""
}

func applyPairResult(sample *httpSample, pair httpPairResult) {
	sample.ClientLatencyUS = [2]int64{pair.first.latency.Microseconds(), pair.second.latency.Microseconds()}
	sample.Statuses = [2]int{pair.first.status, pair.second.status}
	sample.BodyBytes = [2]int{len(pair.first.body), len(pair.second.body)}
	sample.DurationUS = pair.end.Sub(pair.start).Microseconds()
}

func runHTTPTrial(t *testing.T, route, mode string, trial int) (httpSample, error) {
	t.Helper()
	sample := httpSample{
		Condition:      routeLabel(route) + "-" + mode,
		Route:          route,
		Mode:           mode,
		Trial:          trial,
		FixtureVersion: httpBaselineFixtureVersion,
		CacheState:     mode,
		ClientCount:    2,
		Provider:       "stubbed",
	}
	names := routeCollectors(route)

	var beforeCounts map[string]stubSnapshot
	var fixture *httpFixture
	var other *httpFixture
	var hold *collectorHold
	var unlock func()
	var entries chan struct{}
	cleanup := func() {}
	switch mode {
	case "cold":
		fixture = newHTTPFixture(t, nil, nil)
		other = newHTTPFixture(t, nil, nil)
		beforeCounts = map[string]stubSnapshot{}
		for _, name := range names {
			beforeCounts[name] = stubSnapshot{}
		}
	case "warm":
		fixture = newHTTPFixture(t, nil, nil)
		prime := timedRequest(context.Background(), fixture.client, http.MethodGet, fixture.server.URL+route, "", nil)
		if category := failureCategory(prime); category != "" {
			return sample, fmt.Errorf("prime failed: %s", category)
		}
		if err := verifyRouteResponse(route, prime); err != nil {
			return sample, fmt.Errorf("prime response: %w", err)
		}
		beforeCounts = fixture.collectorSnapshot()
	case "overlap-cold":
		hold = newCollectorHold(routeHoldKind(route))
		unlock = hold.unlock()
		cleanup = unlock
		entries = make(chan struct{}, 8)
		fixture = newHTTPFixture(t, hold, entries)
		beforeCounts = fixture.collectorSnapshot()
	default:
		return sample, fmt.Errorf("unknown mode %s", mode)
	}
	defer cleanup()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var pair httpPairResult
	switch mode {
	case "cold":
		pair = runConcurrentGET(ctx, fixture.server.URL+route, other.server.URL+route, fixture.client, other.client)
	case "warm":
		pair = runConcurrentGET(ctx, fixture.server.URL+route, fixture.server.URL+route, fixture.client, fixture.client)
	case "overlap-cold":
		results := make(chan httpResult, 2)
		start := time.Now()
		go func() {
			results <- timedRequest(ctx, fixture.client, http.MethodGet, fixture.server.URL+route, "", nil)
		}()
		select {
		case <-hold.entered:
		case <-time.After(10 * time.Second):
			unlock()
			cancel()
			<-results
			return sample, fmt.Errorf("timed out waiting for held collector")
		}
		drainChannel(entries)
		go func() {
			results <- timedRequest(ctx, fixture.client, http.MethodGet, fixture.server.URL+route, "", nil)
		}()
		select {
		case <-entries:
		case <-time.After(10 * time.Second):
			unlock()
			cancel()
			first := <-results
			second := <-results
			_ = first
			_ = second
			return sample, fmt.Errorf("timed out waiting for overlapping request")
		}
		unlock()
		first := <-results
		second := <-results
		pair = httpPairResult{first: first, second: second, start: start, end: time.Now()}
	}
	applyPairResult(&sample, pair)

	var afterCounts map[string]stubSnapshot
	if mode == "cold" {
		afterCounts = make(map[string]stubSnapshot, len(names))
		for _, name := range names {
			aCalls, aDuration := fixture.counters[name].snapshot()
			bCalls, bDuration := other.counters[name].snapshot()
			afterCounts[name] = stubSnapshot{Calls: aCalls + bCalls, Duration: aDuration + bDuration}
		}
	} else {
		afterCounts = fixture.collectorSnapshot()
	}
	deltaCalls, deltaDur, err := collectorDelta(beforeCounts, afterCounts, names)
	if err != nil {
		return sample, err
	}
	sample.CollectorCalls = deltaCalls
	sample.CollectorUS = deltaDur

	firstCategory := failureCategory(pair.first)
	secondCategory := failureCategory(pair.second)
	if firstCategory != "" || secondCategory != "" {
		sample.Success = false
		if firstCategory != "" {
			sample.FailureCategory = firstCategory
		} else {
			sample.FailureCategory = secondCategory
		}
		return sample, nil
	}
	if err := verifyRouteResponse(route, pair.first); err != nil {
		return sample, fmt.Errorf("first response: %w", err)
	}
	if err := verifyRouteResponse(route, pair.second); err != nil {
		return sample, fmt.Errorf("second response: %w", err)
	}
	expectedCalls := int64(1)
	if mode == "warm" {
		expectedCalls = 0
	} else if mode == "cold" {
		expectedCalls = 2
	}
	if err := assertCollectorCalls(deltaCalls, names, expectedCalls); err != nil {
		return sample, err
	}
	sample.Success = true
	return sample, nil
}

func TestBaselineHTTP(t *testing.T) {
	if os.Getenv("JAXOS_BASELINE") != "1" {
		t.Skip("set JAXOS_BASELINE=1 to run baseline HTTP workloads")
	}
	for _, route := range httpBaselineRoutes {
		for _, mode := range []string{"cold", "warm", "overlap-cold"} {
			condition := routeLabel(route) + "-" + mode
			t.Run(condition, func(t *testing.T) {
				measured := 0
				for trial := 0; trial <= httpBaselineTrials; trial++ {
					ok := t.Run(fmt.Sprintf("trial-%02d", trial), func(t *testing.T) {
						sample, fixtureErr := runHTTPTrial(t, route, mode, trial)
						if fixtureErr != nil {
							t.Fatal(fixtureErr)
						}
						if trial == 0 && !sample.Success {
							t.Fatal("fixture warm-up failed")
						}
						if trial > 0 {
							encoded, err := json.Marshal(sample)
							if err != nil {
								t.Fatal(err)
							}
							t.Logf("BASELINE %s", encoded)
							measured++
						}
					})
					if !ok {
						break
					}
				}
				if measured != httpBaselineTrials {
					t.Fatalf("reported %d measured samples, want %d", measured, httpBaselineTrials)
				}
			})
		}
	}
}
