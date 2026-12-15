package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

func newHubDiagnosticsEnv(t *testing.T, mutate func(*Options)) *testEnv {
	t.Helper()
	return newTestEnv(t, func(opts *Options) {
		opts.Runner = &hubRunner{}
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) { return []host.LivePane{}, nil }
		if mutate != nil {
			mutate(opts)
		}
	})
}

func seedHubDiagnosticsEvent(t *testing.T, env *testEnv) {
	t.Helper()
	_, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "app", Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "claude-userprompt", Pane: strPtr("%1"), TmuxIncarnation: strPtr("10:20"),
		Payload: map[string]any{},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}
}

type hubSlowClock struct {
	base    time.Time
	elapsed time.Duration
	calls   atomic.Int64
}

func (c *hubSlowClock) now() time.Time {
	if c.calls.Add(1)%2 == 1 {
		return c.base
	}
	return c.base.Add(c.elapsed)
}

func installHubSlowClock(env *testEnv, base time.Time, elapsed time.Duration) *hubSlowClock {
	clock := &hubSlowClock{base: base, elapsed: elapsed}
	env.srv.hubNow = clock.now
	return clock
}

func captureHubLogs(env *testEnv) *[]string {
	records := []string{}
	env.srv.hubLogf = func(format string, args ...any) {
		records = append(records, fmt.Sprintf(format, args...))
	}
	return &records
}

func TestHubDiagnosticsSlowLogBoundaries(t *testing.T) {
	base := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	cases := []struct {
		name     string
		elapsed  time.Duration
		wantLine string
	}{
		{"below one second", 999 * time.Millisecond, ""},
		{"exactly one second", time.Second, ""},
		{"one nanosecond over", time.Second + time.Nanosecond, "slow_hub duration_ms=1000 queries=1"},
		{"two seconds", 2 * time.Second, "slow_hub duration_ms=2000 queries=1"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			env := newHubDiagnosticsEnv(t, nil)
			ensureReposRoot(t, env)
			records := captureHubLogs(env)
			clock := installHubSlowClock(env, base, tc.elapsed)
			rec := env.do(t, "GET", "/api/mission/hub", "", nil)
			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d", rec.Code)
			}
			dataOf(t, rec)
			if calls := clock.calls.Load(); calls != 2 {
				t.Fatalf("clock calls = %d, want 2", calls)
			}
			if tc.wantLine == "" {
				if len(*records) != 0 {
					t.Fatalf("records = %v, want none", *records)
				}
			} else if len(*records) != 1 || (*records)[0] != tc.wantLine {
				t.Fatalf("records = %v, want [%q]", *records, tc.wantLine)
			}
		})
	}
}

func TestHubDiagnosticsSlowErrorsAndFailedProjection(t *testing.T) {
	base := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	t.Run("slow error before projection logs zero queries", func(t *testing.T) {
		env := newHubDiagnosticsEnv(t, nil)
		records := captureHubLogs(env)
		installHubSlowClock(env, base, 2*time.Second)
		rec := env.do(t, "GET", "/api/mission/hub", "", nil)
		if body := decodeBody(t, rec); body["ok"] != false {
			t.Fatalf("body = %v, want ok:false", body)
		}
		want := "slow_hub duration_ms=2000 queries=0"
		if len(*records) != 1 || (*records)[0] != want {
			t.Fatalf("records = %v, want [%q]", *records, want)
		}
	})
	t.Run("failed projection counts attempted query", func(t *testing.T) {
		env := newHubDiagnosticsEnv(t, nil)
		ensureReposRoot(t, env)
		if err := env.handle.Close(); err != nil {
			t.Fatal(err)
		}
		records := captureHubLogs(env)
		installHubSlowClock(env, base, 2*time.Second)
		rec := env.do(t, "GET", "/api/mission/hub", "", nil)
		if body := decodeBody(t, rec); body["ok"] != false {
			t.Fatalf("body = %v, want ok:false", body)
		}
		want := "slow_hub duration_ms=2000 queries=1"
		if len(*records) != 1 || (*records)[0] != want {
			t.Fatalf("records = %v, want [%q]", *records, want)
		}
	})
	t.Run("successful cold computation logs exact query count", func(t *testing.T) {
		env := newHubDiagnosticsEnv(t, nil)
		ensureReposRoot(t, env)
		seedHubDiagnosticsEvent(t, env)
		records := captureHubLogs(env)
		installHubSlowClock(env, base, 2*time.Second)
		rec := env.do(t, "GET", "/api/mission/hub", "", nil)
		dataOf(t, rec)
		want := "slow_hub duration_ms=2000 queries=19"
		if len(*records) != 1 || (*records)[0] != want {
			t.Fatalf("records = %v, want [%q]", *records, want)
		}
	})
}

type hubJoinerContext struct {
	context.Context
	once    sync.Once
	entered chan struct{}
}

func newHubJoinerContext() *hubJoinerContext {
	return &hubJoinerContext{Context: context.Background(), entered: make(chan struct{})}
}

func (c *hubJoinerContext) Done() <-chan struct{} {
	// The direct handler first reads Done in the cache's in-flight wait.
	// The warm-hit check below guards against an earlier read.
	c.once.Do(func() { close(c.entered) })
	return c.Context.Done()
}

func TestHubDiagnosticsCoalescesSlowComputation(t *testing.T) {
	base := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseAll := func() { releaseOnce.Do(func() { close(release) }) }
	defer releaseAll()
	collectorEntered := make(chan struct{}, 1)
	collectorCalls := 0
	env := newHubDiagnosticsEnv(t, func(opts *Options) {
		opts.WorkflowTmuxPanes = func(ctx context.Context) ([]host.LivePane, error) {
			collectorCalls++
			select {
			case collectorEntered <- struct{}{}:
			default:
			}
			select {
			case <-release:
				return []host.LivePane{}, nil
			case <-time.After(5 * time.Second):
				return nil, errors.New("collector timed out")
			}
		}
	})
	ensureReposRoot(t, env)
	seedHubDiagnosticsEvent(t, env)
	records := captureHubLogs(env)
	clock := installHubSlowClock(env, base, 2*time.Second)
	results := make(chan *httptest.ResponseRecorder, 2)
	startCaller := func(joiner *hubJoinerContext) {
		go func() {
			req := httptest.NewRequest(http.MethodGet, "/api/mission/hub", nil)
			if joiner != nil {
				req = req.WithContext(joiner)
			}
			rec := httptest.NewRecorder()
			env.srv.handleMissionHubGet(rec, req)
			results <- rec
		}()
	}

	startCaller(nil)
	if _, ok := waitFor(collectorEntered, 5*time.Second); !ok {
		t.Fatal("timed out waiting for collector entry")
	}
	if _, err := db.ListPendingWorkflowEvents(context.Background(), env.handle.Reader(), 5); err != nil {
		t.Fatalf("shared reader work failed: %v", err)
	}

	joiner := newHubJoinerContext()
	startCaller(joiner)
	if _, ok := waitFor(joiner.entered, 5*time.Second); !ok {
		t.Fatal("timed out waiting for joiner to reach the in-flight wait")
	}
	releaseAll()

	first, ok := waitFor(results, 5*time.Second)
	if !ok {
		t.Fatal("timed out waiting for first response")
	}
	second, ok := waitFor(results, 5*time.Second)
	if !ok {
		t.Fatal("timed out waiting for second response")
	}
	if first.Code != http.StatusOK || second.Code != http.StatusOK {
		t.Fatalf("statuses = %d, %d", first.Code, second.Code)
	}
	if first.Body.String() != second.Body.String() {
		t.Fatalf("overlapping callers got different responses:\n%s\n%s", first.Body.String(), second.Body.String())
	}
	wantLine := "slow_hub duration_ms=2000 queries=19"
	if len(*records) != 1 || (*records)[0] != wantLine {
		t.Fatalf("records = %v, want [%q]", *records, wantLine)
	}
	if collectorCalls != 1 {
		t.Fatalf("collector calls = %d, want 1", collectorCalls)
	}
	if calls := clock.calls.Load(); calls != 2 {
		t.Fatalf("clock calls after first computation = %d, want 2", calls)
	}

	hit := newHubJoinerContext()
	warm := httptest.NewRecorder()
	env.srv.handleMissionHubGet(warm, httptest.NewRequestWithContext(hit, http.MethodGet, "/api/mission/hub", nil))
	select {
	case <-hit.entered:
		t.Fatal("warm cache hit triggered the in-flight wait signal")
	default:
	}
	if warm.Code != http.StatusOK || warm.Body.String() != first.Body.String() {
		t.Fatalf("warm hit = %d, body=%q", warm.Code, warm.Body.String())
	}
	if len(*records) != 1 {
		t.Fatalf("warm hit emitted records: %v", *records)
	}
	if collectorCalls != 1 {
		t.Fatalf("collector calls after warm hit = %d, want 1", collectorCalls)
	}
	if calls := clock.calls.Load(); calls != 2 {
		t.Fatalf("clock calls after warm hit = %d, want 2", calls)
	}
}
