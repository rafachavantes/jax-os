package update

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{now: time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

type checkerFixture struct {
	t        *testing.T
	clock    *fakeClock
	mu       sync.Mutex
	settings core.GeneralSettings
	tools    map[string]string
	versions map[string]string
	verErrs  map[string]error
	runHook  func(ctx context.Context, path string) (string, error)

	jaxosVersion string
	upstreamHits map[string]*atomic.Int32
	runCalls     atomic.Int32
	server       *httptest.Server
	routes       map[string]http.HandlerFunc
}

func allAgents() core.AgentIntegrations {
	return core.AgentIntegrations{Claude: true, Codex: true, Opencode: true, Agy: true}
}

func newCheckerFixture(t *testing.T, agents core.AgentIntegrations, jaxosVersion string) *checkerFixture {
	t.Helper()
	f := &checkerFixture{
		t:            t,
		clock:        newFakeClock(),
		settings:     core.GeneralSettings{Integrations: core.Integrations{Agents: agents}},
		tools:        map[string]string{},
		versions:     map[string]string{},
		verErrs:      map[string]error{},
		upstreamHits: map[string]*atomic.Int32{},
		routes:       map[string]http.HandlerFunc{},
	}
	for _, path := range []string{"/jaxos", "/opencode", "/claude", "/codex"} {
		f.upstreamHits[path] = &atomic.Int32{}
	}
	f.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		counter, ok := f.upstreamHits[r.URL.Path]
		if ok {
			counter.Add(1)
		}
		f.mu.Lock()
		route := f.routes[r.URL.Path]
		f.mu.Unlock()
		if route == nil {
			http.NotFound(w, r)
			return
		}
		route(w, r)
	}))
	t.Cleanup(f.server.Close)
	f.jaxosVersion = jaxosVersion
	return f
}

func (f *checkerFixture) setRoute(path string, handler http.HandlerFunc) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.routes[path] = handler
}

func (f *checkerFixture) setSettings(agents core.AgentIntegrations) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.settings = core.GeneralSettings{Integrations: core.Integrations{Agents: agents}}
}

func jsonRoute(body string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}
}

func statusRoute(status int, body string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}
}

func (f *checkerFixture) checker(overrides func(*CheckerOptions)) *Checker {
	opts := CheckerOptions{
		JaxosVersion: f.jaxosVersion,
		ReadSettings: func() (core.GeneralSettings, error) {
			f.mu.Lock()
			defer f.mu.Unlock()
			return f.settings, nil
		},
		ResolveTool: func(name string) string {
			f.mu.Lock()
			defer f.mu.Unlock()
			return f.tools[name]
		},
		RunVersion: func(ctx context.Context, path string) (string, error) {
			f.runCalls.Add(1)
			if f.runHook != nil {
				return f.runHook(ctx, path)
			}
			f.mu.Lock()
			defer f.mu.Unlock()
			if err := f.verErrs[path]; err != nil {
				return "", err
			}
			return f.versions[path], nil
		},
		GitHubClient:       NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil),
		NPMClient:          NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil),
		JaxosReleaseURL:    f.server.URL + "/jaxos",
		OpencodeReleaseURL: f.server.URL + "/opencode",
		ClaudeNPMURL:       f.server.URL + "/claude",
		CodexNPMURL:        f.server.URL + "/codex",
		Now:                f.clock.Now,
		CacheTTL:           6 * time.Hour,
		Cooldown:           30 * time.Second,
		ProbeTimeout:       2 * time.Second,
		FlightTimeout:      3 * time.Second,
	}
	if overrides != nil {
		overrides(&opts)
	}
	return NewChecker(opts)
}

func itemByID(t *testing.T, snap *UpdateSnapshot, id string) UpdateItem {
	t.Helper()
	if snap == nil {
		t.Fatal("nil snapshot")
	}
	if id == "jaxos" {
		return snap.Jaxos
	}
	for _, item := range snap.Agents {
		if item.ID == id {
			return item
		}
	}
	t.Fatalf("item %q missing from snapshot: %+v", id, snap.Agents)
	return UpdateItem{}
}

func strPtr(value string) *string { return &value }

func TestCheckerAllStatuses(t *testing.T) {
	f := newCheckerFixture(t, allAgents(), "v0.1.0")
	f.tools = map[string]string{"claude": "/bin/claude", "codex": "/bin/codex", "opencode": "/bin/opencode", "agy": "/bin/agy"}
	f.versions = map[string]string{
		"/bin/claude":   "2.1.339 (Claude Code)",
		"/bin/codex":    "codex-cli 0.174.0",
		"/bin/opencode": "1.18.34",
		"/bin/agy":      "1.5.25",
	}
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.2.0"}`))
	f.setRoute("/opencode", jsonRoute(`{"tag_name":"v1.18.35"}`))
	f.setRoute("/claude", jsonRoute(`{"version":"2.1.337"}`))
	f.setRoute("/codex", jsonRoute(`{"version":"0.174.0"}`))

	snap, err := f.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if snap.Throttled {
		t.Fatal("Get returned throttled")
	}
	jaxos := itemByID(t, snap, "jaxos")
	if jaxos.Status != StatusUpdateAvailable || jaxos.CurrentVersion == nil || *jaxos.CurrentVersion != "0.1.0" ||
		jaxos.LatestVersion == nil || *jaxos.LatestVersion != "0.2.0" {
		t.Fatalf("jaxos = %+v", jaxos)
	}
	if jaxos.UpdateCommand != "jaxos update" || jaxos.ReleaseURL == nil || !strings.Contains(*jaxos.ReleaseURL, "v0.2.0") {
		t.Fatalf("jaxos command/release = %+v", jaxos)
	}
	claude := itemByID(t, snap, "claude")
	if claude.Status != StatusUpToDate || *claude.CurrentVersion != "2.1.339" || *claude.LatestVersion != "2.1.337" {
		t.Fatalf("claude = %+v", claude)
	}
	if codex := itemByID(t, snap, "codex"); codex.Status != StatusUpToDate {
		t.Fatalf("codex = %+v", codex)
	}
	if opencode := itemByID(t, snap, "opencode"); opencode.Status != StatusUpdateAvailable || *opencode.LatestVersion != "1.18.35" {
		t.Fatalf("opencode = %+v", opencode)
	}
	agy := itemByID(t, snap, "agy")
	if agy.Status != StatusLocalOnly || agy.CurrentVersion == nil || *agy.CurrentVersion != "1.5.25" || agy.LatestVersion != nil {
		t.Fatalf("agy = %+v", agy)
	}
	if snap.UpdatesAvailable != 2 {
		t.Fatalf("updatesAvailable = %d", snap.UpdatesAvailable)
	}
	if len(snap.Agents) != 4 {
		t.Fatalf("agents = %+v", snap.Agents)
	}
}

func TestCheckerDevStatus(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "dev")
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.2.0"}`))
	snap, err := f.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	jaxos := snap.Jaxos
	if jaxos.Status != StatusDev || jaxos.LatestVersion == nil || *jaxos.LatestVersion != "0.2.0" ||
		jaxos.CurrentVersion == nil || *jaxos.CurrentVersion != "dev" {
		t.Fatalf("dev with upstream = %+v", jaxos)
	}

	g := newCheckerFixture(t, core.AgentIntegrations{}, "dev")
	g.setRoute("/jaxos", statusRoute(http.StatusNotFound, `{}`))
	snap, err = g.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	jaxos = snap.Jaxos
	if jaxos.Status != StatusDev || jaxos.LatestVersion != nil || jaxos.Error == nil {
		t.Fatalf("dev with upstream failure = %+v", jaxos)
	}
}

func TestCheckerNotInstalledSkipsUpstream(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{Claude: true}, "v0.1.0")
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.1.0"}`))
	f.setRoute("/claude", jsonRoute(`{"version":"2.1.337"}`))
	snap, err := f.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	claude := itemByID(t, snap, "claude")
	if claude.Status != StatusNotInstalled || claude.CurrentVersion != nil || claude.LatestVersion != nil {
		t.Fatalf("claude = %+v", claude)
	}
	if hits := f.upstreamHits["/claude"].Load(); hits != 0 {
		t.Fatalf("not-installed claude probed upstream %d times", hits)
	}
}

func TestCheckerUnavailable(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{Claude: true}, "v0.1.0")
	f.setRoute("/jaxos", statusRoute(http.StatusInternalServerError, `{}`))
	f.tools = map[string]string{"claude": "/bin/claude"}
	f.verErrs = map[string]error{"/bin/claude": errors.New("boom")}
	snap, err := f.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if jaxos := snap.Jaxos; jaxos.Status != StatusUnavailable || jaxos.LatestVersion != nil || jaxos.Error == nil {
		t.Fatalf("jaxos = %+v", jaxos)
	}
	if claude := itemByID(t, snap, "claude"); claude.Status != StatusUnavailable || claude.CurrentVersion != nil || claude.Error == nil {
		t.Fatalf("claude = %+v", claude)
	}
}

func TestCheckerDisabledAgentsZeroProbes(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	f.tools = map[string]string{"claude": "/bin/claude", "codex": "/bin/codex", "opencode": "/bin/opencode", "agy": "/bin/agy"}
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.1.0"}`))
	snap, err := f.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(snap.Agents) != 0 {
		t.Fatalf("agents = %+v", snap.Agents)
	}
	if f.runCalls.Load() != 0 {
		t.Fatalf("local probes = %d", f.runCalls.Load())
	}
	for _, path := range []string{"/claude", "/codex", "/opencode"} {
		if hits := f.upstreamHits[path].Load(); hits != 0 {
			t.Fatalf("%s hits = %d", path, hits)
		}
	}
}

func TestCheckerGetCachedCold(t *testing.T) {
	f := newCheckerFixture(t, allAgents(), "v0.1.0")
	f.tools = map[string]string{"claude": "/bin/claude"}
	snap, err := f.checker(nil).GetCached(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if snap != nil {
		t.Fatalf("cold cache = %+v", snap)
	}
	if f.runCalls.Load() != 0 {
		t.Fatalf("local probes = %d", f.runCalls.Load())
	}
	total := int32(0)
	for _, counter := range f.upstreamHits {
		total += counter.Load()
	}
	if total != 0 {
		t.Fatalf("upstream calls = %d", total)
	}
}

func TestCheckerCacheTTL(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.2.0"}`))
	c := f.checker(nil)
	ctx := context.Background()
	if _, err := c.Get(ctx); err != nil {
		t.Fatal(err)
	}
	f.clock.Advance(6 * time.Hour)
	if snap, err := c.GetCached(ctx); err != nil || snap == nil {
		t.Fatalf("cache at +6h = %+v, %v", snap, err)
	}
	if hits := f.upstreamHits["/jaxos"].Load(); hits != 1 {
		t.Fatalf("hits at +6h = %d", hits)
	}
	f.clock.Advance(time.Second)
	if snap, err := c.GetCached(ctx); err != nil || snap != nil {
		t.Fatalf("expired cache = %+v, %v", snap, err)
	}
	if _, err := c.Get(ctx); err != nil {
		t.Fatal(err)
	}
	if hits := f.upstreamHits["/jaxos"].Load(); hits != 2 {
		t.Fatalf("hits after refresh = %d", hits)
	}
}

func TestCheckerForceCheckDeduplicates(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	gate := make(chan struct{})
	f.setRoute("/jaxos", func(w http.ResponseWriter, r *http.Request) {
		<-gate
		_, _ = w.Write([]byte(`{"tag_name":"v0.2.0"}`))
	})
	c := f.checker(nil)
	results := make(chan *UpdateSnapshot, 2)
	errs := make(chan error, 2)
	for i := 0; i < 2; i++ {
		go func() {
			snap, err := c.ForceCheck(context.Background())
			results <- snap
			errs <- err
		}()
	}
	deadline := time.Now().Add(2 * time.Second)
	for f.upstreamHits["/jaxos"].Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	close(gate)
	for i := 0; i < 2; i++ {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
		if snap := <-results; snap == nil || snap.Throttled {
			t.Fatalf("snapshot = %+v", snap)
		}
	}
	if hits := f.upstreamHits["/jaxos"].Load(); hits != 1 {
		t.Fatalf("upstream hits = %d", hits)
	}
}

func TestCheckerForceCheckCooldown(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.2.0"}`))
	c := f.checker(nil)
	ctx := context.Background()
	if _, err := c.ForceCheck(ctx); err != nil {
		t.Fatal(err)
	}
	throttled, err := c.ForceCheck(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if !throttled.Throttled {
		t.Fatalf("second ForceCheck not throttled: %+v", throttled)
	}
	if hits := f.upstreamHits["/jaxos"].Load(); hits != 1 {
		t.Fatalf("cooldown hit upstream: %d", hits)
	}
	cached, err := c.Get(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if cached.Throttled {
		t.Fatalf("cached entry was mutated: %+v", cached)
	}
	f.clock.Advance(30 * time.Second)
	fresh, err := c.ForceCheck(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if fresh.Throttled {
		t.Fatalf("cooldown did not expire: %+v", fresh)
	}
	if hits := f.upstreamHits["/jaxos"].Load(); hits != 2 {
		t.Fatalf("hits after cooldown = %d", hits)
	}
}

func TestCheckerMaskToggleDuringCooldown(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	f.tools = map[string]string{"claude": "/bin/claude"}
	f.versions = map[string]string{"/bin/claude": "2.1.339"}
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.2.0"}`))
	f.setRoute("/claude", jsonRoute(`{"version":"2.1.337"}`))
	c := f.checker(nil)
	ctx := context.Background()
	if _, err := c.ForceCheck(ctx); err != nil {
		t.Fatal(err)
	}
	f.setSettings(core.AgentIntegrations{Claude: true})
	snap, err := c.ForceCheck(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Throttled {
		t.Fatalf("new mask was throttled: %+v", snap)
	}
	if len(snap.Agents) != 1 || snap.Agents[0].ID != "claude" {
		t.Fatalf("agents = %+v", snap.Agents)
	}
}

func TestCheckerABAObservedDuringCooldown(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	f.tools = map[string]string{"claude": "/bin/claude"}
	f.versions = map[string]string{"/bin/claude": "2.1.339"}
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.2.0"}`))
	f.setRoute("/claude", jsonRoute(`{"version":"2.1.337"}`))
	c := f.checker(nil)
	ctx := context.Background()
	if _, err := c.ForceCheck(ctx); err != nil {
		t.Fatal(err)
	}
	f.setSettings(core.AgentIntegrations{Claude: true})
	if _, err := c.GetCached(ctx); err != nil {
		t.Fatal(err)
	}
	f.setSettings(core.AgentIntegrations{})
	if _, err := c.GetCached(ctx); err != nil {
		t.Fatal(err)
	}
	snap, err := c.ForceCheck(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Throttled {
		t.Fatalf("A->B->A kept stale cooldown: %+v", snap)
	}
}

func TestCheckerSupersededFlightDiscarded(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	gate1 := make(chan struct{})
	gate2 := make(chan struct{})
	var requests atomic.Int32
	f.setRoute("/jaxos", func(w http.ResponseWriter, r *http.Request) {
		if requests.Add(1) == 1 {
			<-gate1
			_, _ = w.Write([]byte(`{"tag_name":"v0.1.0"}`))
			return
		}
		<-gate2
		_, _ = w.Write([]byte(`{"tag_name":"v0.2.0"}`))
	})
	c := f.checker(nil)
	ctx := context.Background()
	firstDone := make(chan *UpdateSnapshot, 1)
	go func() {
		snap, _ := c.ForceCheck(ctx)
		firstDone <- snap
	}()
	deadline := time.Now().Add(2 * time.Second)
	for requests.Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	f.setSettings(core.AgentIntegrations{Claude: true})
	if _, err := c.GetCached(ctx); err != nil {
		t.Fatal(err)
	}
	f.setSettings(core.AgentIntegrations{})
	secondDone := make(chan *UpdateSnapshot, 1)
	go func() {
		snap, _ := c.ForceCheck(ctx)
		secondDone <- snap
	}()
	for requests.Load() < 2 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if requests.Load() != 2 {
		t.Fatalf("second ForceCheck joined the superseded flight (requests = %d)", requests.Load())
	}
	close(gate1)
	<-firstDone
	if snap, err := c.GetCached(ctx); err != nil || snap != nil {
		t.Fatalf("superseded flight wrote cache: %+v, %v", snap, err)
	}
	close(gate2)
	<-secondDone
	snap, err := c.GetCached(ctx)
	if err != nil || snap == nil {
		t.Fatalf("current flight missing: %+v, %v", snap, err)
	}
	if snap.Jaxos.LatestVersion == nil || *snap.Jaxos.LatestVersion != "0.2.0" {
		t.Fatalf("snapshot = %+v", snap.Jaxos)
	}
}

func TestCheckerDetachedFlightSurvivesInitiatorCancel(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "v0.1.0")
	gate := make(chan struct{})
	f.setRoute("/jaxos", func(w http.ResponseWriter, r *http.Request) {
		<-gate
		_, _ = w.Write([]byte(`{"tag_name":"v0.2.0"}`))
	})
	c := f.checker(nil)
	ctx, cancel := context.WithCancel(context.Background())
	initiator := make(chan error, 1)
	go func() {
		_, err := c.Get(ctx)
		initiator <- err
	}()
	deadline := time.Now().Add(2 * time.Second)
	for f.upstreamHits["/jaxos"].Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	joiner := make(chan *UpdateSnapshot, 1)
	go func() {
		snap, _ := c.Get(context.Background())
		joiner <- snap
	}()
	time.Sleep(10 * time.Millisecond)
	cancel()
	if err := <-initiator; !errors.Is(err, context.Canceled) {
		t.Fatalf("initiator err = %v", err)
	}
	close(gate)
	snap := <-joiner
	if snap == nil || snap.Jaxos.Status != StatusUpdateAvailable {
		t.Fatalf("joiner snapshot = %+v", snap)
	}
	cached, err := c.GetCached(context.Background())
	if err != nil || cached == nil {
		t.Fatalf("cached after detached flight = %+v, %v", cached, err)
	}
}

func TestCheckerPerProbeTimeoutDegradesSingleItem(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{Claude: true, Codex: true}, "v0.1.0")
	f.tools = map[string]string{"claude": "/bin/claude", "codex": "/bin/codex"}
	f.runHook = func(ctx context.Context, path string) (string, error) {
		if path == "/bin/claude" {
			<-ctx.Done()
			return "", ctx.Err()
		}
		return "codex-cli 0.174.0", nil
	}
	f.setRoute("/jaxos", jsonRoute(`{"tag_name":"v0.1.0"}`))
	f.setRoute("/codex", jsonRoute(`{"version":"0.174.0"}`))
	c := f.checker(func(o *CheckerOptions) { o.ProbeTimeout = 50 * time.Millisecond })
	snap, err := c.Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if claude := itemByID(t, snap, "claude"); claude.Status != StatusUnavailable {
		t.Fatalf("claude = %+v", claude)
	}
	if codex := itemByID(t, snap, "codex"); codex.Status != StatusUpToDate {
		t.Fatalf("codex = %+v", codex)
	}
}

func TestCheckerSignedRedirectSanitized(t *testing.T) {
	f := newCheckerFixture(t, core.AgentIntegrations{}, "dev")
	f.setRoute("/jaxos", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "://bad?sig=TOPSECRET")
		w.WriteHeader(http.StatusFound)
	})
	snap, err := f.checker(nil).Get(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	jaxos := snap.Jaxos
	if jaxos.Status != StatusDev || jaxos.Error == nil || strings.Contains(*jaxos.Error, "TOPSECRET") {
		t.Fatalf("jaxos = %+v", jaxos)
	}
}
