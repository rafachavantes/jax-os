package httpapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/update"
)

type updatesFixture struct {
	t           *testing.T
	jaxosVer    string
	settings    core.GeneralSettings
	tools       map[string]string
	versions    map[string]string
	settingsErr error
	route       http.HandlerFunc
	gate        chan struct{}

	upstream *httptest.Server
	hits     atomic.Int32
	runCalls atomic.Int32
}

func newUpdatesFixture(t *testing.T) *updatesFixture {
	t.Helper()
	f := &updatesFixture{
		t:        t,
		jaxosVer: "v0.1.0",
		tools:    map[string]string{},
		versions: map[string]string{},
	}
	f.upstream = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.hits.Add(1)
		if f.gate != nil {
			<-f.gate
		}
		if f.route != nil {
			f.route(w, r)
			return
		}
		if r.URL.Path == "/claude" {
			_, _ = w.Write([]byte(`{"version":"2.1.337"}`))
			return
		}
		_, _ = w.Write([]byte(`{"tag_name":"v0.2.0"}`))
	}))
	t.Cleanup(f.upstream.Close)
	return f
}

func (f *updatesFixture) checkerOptions() update.CheckerOptions {
	client := update.NewSafeHTTPClient(2*time.Second, update.Policy(false, []string{"127.0.0.1"}), nil)
	return update.CheckerOptions{
		JaxosVersion: f.jaxosVer,
		ReadSettings: func() (core.GeneralSettings, error) {
			if f.settingsErr != nil {
				return core.GeneralSettings{}, f.settingsErr
			}
			return f.settings, nil
		},
		ResolveTool: func(name string) string { return f.tools[name] },
		RunVersion: func(context.Context, string) (string, error) {
			f.runCalls.Add(1)
			return f.versions["default"], nil
		},
		GitHubClient:       client,
		NPMClient:          client,
		JaxosReleaseURL:    f.upstream.URL + "/jaxos",
		OpencodeReleaseURL: f.upstream.URL + "/opencode",
		ClaudeNPMURL:       f.upstream.URL + "/claude",
		CodexNPMURL:        f.upstream.URL + "/codex",
		CacheTTL:           6 * time.Hour,
		Cooldown:           30 * time.Second,
		ProbeTimeout:       2 * time.Second,
		FlightTimeout:      3 * time.Second,
	}
}

func (f *updatesFixture) handler() http.Handler {
	server := New(Options{
		JaxosHome:     f.t.TempDir(),
		UserHome:      f.t.TempDir(),
		UpdateChecker: update.NewChecker(f.checkerOptions()),
	})
	return server.Handler()
}

type updatesEnvelope struct {
	OK    bool            `json:"ok"`
	Data  json.RawMessage `json:"data"`
	Error string          `json:"error"`
}

func serveUpdatesRequest(t *testing.T, handler http.Handler, method, target string) (*httptest.ResponseRecorder, updatesEnvelope) {
	t.Helper()
	req := httptest.NewRequest(method, target, nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	var envelope updatesEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &envelope); err != nil {
		t.Fatalf("decode %s: %v (%s)", target, err, rec.Body.String())
	}
	return rec, envelope
}

func TestUpdatesGetReturnsSnapshot(t *testing.T) {
	f := newUpdatesFixture(t)
	handler := f.handler()
	rec, envelope := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates")
	if rec.Code != http.StatusOK || !envelope.OK {
		t.Fatalf("status = %d, envelope = %+v", rec.Code, envelope)
	}
	var snapshot update.UpdateSnapshot
	if err := json.Unmarshal(envelope.Data, &snapshot); err != nil {
		t.Fatalf("snapshot: %v", err)
	}
	if snapshot.Throttled || snapshot.UpdatesAvailable != 1 ||
		snapshot.Jaxos.Status != update.StatusUpdateAvailable {
		t.Fatalf("snapshot = %+v", snapshot)
	}
}

func TestUpdatesCachedColdAndWarm(t *testing.T) {
	f := newUpdatesFixture(t)
	handler := f.handler()
	_, cold := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates?cached=1")
	if !cold.OK || strings.TrimSpace(string(cold.Data)) != "null" {
		t.Fatalf("cold = %+v data = %s", cold, cold.Data)
	}
	if f.hits.Load() != 0 || f.runCalls.Load() != 0 {
		t.Fatalf("cold cache probed: hits=%d run=%d", f.hits.Load(), f.runCalls.Load())
	}
	serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates")
	_, warm := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates?cached=1")
	if !warm.OK || strings.TrimSpace(string(warm.Data)) == "null" {
		t.Fatalf("warm = %+v data = %s", warm, warm.Data)
	}
}

func TestUpdatesCheckCooldownAndMaskChange(t *testing.T) {
	f := newUpdatesFixture(t)
	handler := f.handler()
	_, first := serveUpdatesRequest(t, handler, http.MethodPost, "/api/updates/check")
	var snapshot update.UpdateSnapshot
	if err := json.Unmarshal(first.Data, &snapshot); err != nil {
		t.Fatal(err)
	}
	if !first.OK || snapshot.Throttled {
		t.Fatalf("first = %+v", first)
	}
	_, second := serveUpdatesRequest(t, handler, http.MethodPost, "/api/updates/check")
	snapshot = update.UpdateSnapshot{}
	if err := json.Unmarshal(second.Data, &snapshot); err != nil {
		t.Fatal(err)
	}
	if !snapshot.Throttled {
		t.Fatalf("cooldown not applied: %+v", snapshot)
	}
	if f.hits.Load() != 1 {
		t.Fatalf("cooldown hit upstream: %d", f.hits.Load())
	}

	f.settings.Integrations.Agents.Claude = true
	f.tools["claude"] = "/bin/claude"
	f.versions["default"] = "2.1.339 (Claude Code)"
	_, toggled := serveUpdatesRequest(t, handler, http.MethodPost, "/api/updates/check")
	snapshot = update.UpdateSnapshot{}
	if err := json.Unmarshal(toggled.Data, &snapshot); err != nil {
		t.Fatal(err)
	}
	if snapshot.Throttled || len(snapshot.Agents) != 1 {
		t.Fatalf("mask change = %+v", snapshot)
	}

	f.settings.Integrations.Agents.Claude = false
	_, back := serveUpdatesRequest(t, handler, http.MethodPost, "/api/updates/check")
	snapshot = update.UpdateSnapshot{}
	if err := json.Unmarshal(back.Data, &snapshot); err != nil {
		t.Fatal(err)
	}
	if snapshot.Throttled {
		t.Fatalf("A->B->A kept stale cooldown: %+v", snapshot)
	}
}

func TestUpdatesDevBuildWithUpstreamFailure(t *testing.T) {
	f := newUpdatesFixture(t)
	f.jaxosVer = "dev"
	f.route = func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{}`))
	}
	handler := f.handler()
	_, envelope := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates")
	if !envelope.OK {
		t.Fatalf("envelope = %+v", envelope)
	}
	var snapshot update.UpdateSnapshot
	if err := json.Unmarshal(envelope.Data, &snapshot); err != nil {
		t.Fatal(err)
	}
	if snapshot.Jaxos.Status != update.StatusDev || snapshot.Jaxos.LatestVersion != nil || snapshot.Jaxos.Error == nil {
		t.Fatalf("jaxos = %+v", snapshot.Jaxos)
	}
}

func TestUpdatesRequestCancellation(t *testing.T) {
	f := newUpdatesFixture(t)
	f.gate = make(chan struct{})
	handler := f.handler()

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodGet, "/api/updates", nil).WithContext(ctx)
	rec := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		handler.ServeHTTP(rec, req)
		close(done)
	}()
	deadline := time.Now().Add(2 * time.Second)
	for f.hits.Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}

	joinReq := httptest.NewRequest(http.MethodGet, "/api/updates", nil)
	joinRec := httptest.NewRecorder()
	joinDone := make(chan struct{})
	go func() {
		handler.ServeHTTP(joinRec, joinReq)
		close(joinDone)
	}()
	time.Sleep(10 * time.Millisecond)
	cancel()
	<-done

	var canceled updatesEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &canceled); err != nil {
		t.Fatal(err)
	}
	if canceled.OK || canceled.Error != "request-canceled" {
		t.Fatalf("canceled = %+v (%s)", canceled, rec.Body.String())
	}
	close(f.gate)
	<-joinDone
	var joined updatesEnvelope
	if err := json.Unmarshal(joinRec.Body.Bytes(), &joined); err != nil {
		t.Fatal(err)
	}
	if !joined.OK {
		t.Fatalf("joiner = %+v", joined)
	}
	_, cachedAfter := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates?cached=1")
	if strings.TrimSpace(string(cachedAfter.Data)) == "null" {
		t.Fatalf("flight was not cached: %+v", cachedAfter)
	}
}

func TestUpdatesSignedRedirectSanitized(t *testing.T) {
	f := newUpdatesFixture(t)
	f.jaxosVer = "dev"
	f.route = func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "://bad?sig=TOPSECRET")
		w.WriteHeader(http.StatusFound)
	}
	handler := f.handler()
	rec, envelope := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates")
	if !envelope.OK || strings.Contains(rec.Body.String(), "TOPSECRET") {
		t.Fatalf("body = %s", rec.Body.String())
	}
}

func TestUpdatesSettingsUnreadable(t *testing.T) {
	f := newUpdatesFixture(t)
	f.settingsErr = core.ErrSettingsUnreadable
	handler := f.handler()
	_, envelope := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates")
	if envelope.OK || envelope.Error != "settings-unreadable" {
		t.Fatalf("envelope = %+v", envelope)
	}
}

func TestUpdatesVersionProbeWaitDelayDoesNotHangFlight(t *testing.T) {
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "grandchild.pid")
	wrapper := filepath.Join(dir, "claude-wrapper.sh")
	script := "#!/bin/sh\nsleep 30 &\nprintf '%s\\n' \"$!\" > '" + pidFile + "'\nexec sleep 30\n"
	if err := os.WriteFile(wrapper, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		raw, err := os.ReadFile(pidFile)
		if err != nil {
			return
		}
		if pid, err := strconv.Atoi(strings.TrimSpace(string(raw))); err == nil && pid > 0 {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
	})

	f := newUpdatesFixture(t)
	f.settings.Integrations.Agents.Claude = true
	f.tools["claude"] = wrapper
	opts := f.checkerOptions()
	opts.RunVersion = runVersionProbe
	opts.ProbeTimeout = 200 * time.Millisecond
	opts.FlightTimeout = 2 * time.Second
	server := New(Options{
		JaxosHome:     t.TempDir(),
		UserHome:      t.TempDir(),
		UpdateChecker: update.NewChecker(opts),
	})
	handler := server.Handler()

	start := time.Now()
	rec, envelope := serveUpdatesRequest(t, handler, http.MethodGet, "/api/updates")
	elapsed := time.Since(start)
	if rec.Code != http.StatusOK || !envelope.OK {
		t.Fatalf("status = %d, envelope = %+v", rec.Code, envelope)
	}
	if elapsed > 3*time.Second {
		t.Fatalf("version probe hung shared flight for %v", elapsed)
	}
	var snapshot update.UpdateSnapshot
	if err := json.Unmarshal(envelope.Data, &snapshot); err != nil {
		t.Fatalf("snapshot: %v", err)
	}
	if len(snapshot.Agents) != 1 || snapshot.Agents[0].Status != update.StatusUnavailable ||
		snapshot.Agents[0].Error == nil || *snapshot.Agents[0].Error != "version-probe-failed" {
		t.Fatalf("agents = %+v", snapshot.Agents)
	}
	// Verify the grandchild actually spawned and held stdout/stderr open.
	if raw, err := os.ReadFile(pidFile); err != nil || strings.TrimSpace(string(raw)) == "" {
		t.Fatalf("grandchild pid not recorded: %q, %v", raw, err)
	}
}
