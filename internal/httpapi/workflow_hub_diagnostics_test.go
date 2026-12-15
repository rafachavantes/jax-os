package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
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

func installHubSlowClock(env *testEnv, base time.Time, elapsed time.Duration) *int {
	calls := 0
	env.srv.hubNow = func() time.Time {
		calls++
		if calls == 1 {
			return base
		}
		return base.Add(elapsed)
	}
	return &calls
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
			calls := installHubSlowClock(env, base, tc.elapsed)
			rec := env.do(t, "GET", "/api/mission/hub", "", nil)
			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d", rec.Code)
			}
			dataOf(t, rec)
			if *calls != 2 {
				t.Fatalf("clock calls = %d, want 2", *calls)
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

type hubDiagResult struct {
	rec *httptest.ResponseRecorder
	err error
}

func waitHubSignal(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
}

func waitHubResult(t *testing.T, ch <-chan hubDiagResult) hubDiagResult {
	t.Helper()
	select {
	case result := <-ch:
		if result.err != nil {
			t.Fatal(result.err)
		}
		return result
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for hub response")
		return hubDiagResult{}
	}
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
	clockCalls := 0
	var clockMu sync.Mutex
	env.srv.hubNow = func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		clockCalls++
		if clockCalls%2 == 1 {
			return base
		}
		return base.Add(2 * time.Second)
	}
	baseHandler := env.srv.Handler()
	entered := make(chan struct{}, 4)
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case entered <- struct{}{}:
		default:
		}
		baseHandler.ServeHTTP(w, r)
	})
	results := make(chan hubDiagResult, 2)
	startRequest := func() {
		go func() {
			req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, "/api/mission/hub", nil)
			if err != nil {
				results <- hubDiagResult{err: err}
				return
			}
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			results <- hubDiagResult{rec: rec}
		}()
	}

	startRequest()
	waitHubSignal(t, entered, "first request entry")
	waitHubSignal(t, collectorEntered, "collector entry")
	if _, err := db.ListPendingWorkflowEvents(context.Background(), env.handle.Reader(), 5); err != nil {
		t.Fatalf("shared reader work failed: %v", err)
	}

	startRequest()
	waitHubSignal(t, entered, "second request entry")
	releaseAll()

	first := waitHubResult(t, results)
	second := waitHubResult(t, results)
	if first.rec.Code != http.StatusOK || second.rec.Code != http.StatusOK {
		t.Fatalf("statuses = %d, %d", first.rec.Code, second.rec.Code)
	}
	if first.rec.Body.String() != second.rec.Body.String() {
		t.Fatalf("overlapping callers got different responses:\n%s\n%s", first.rec.Body.String(), second.rec.Body.String())
	}
	wantLine := "slow_hub duration_ms=2000 queries=19"
	if len(*records) != 1 || (*records)[0] != wantLine {
		t.Fatalf("records = %v, want [%q]", *records, wantLine)
	}
	if collectorCalls != 1 {
		t.Fatalf("collector calls = %d, want 1", collectorCalls)
	}
	clockMu.Lock()
	callsAfter := clockCalls
	clockMu.Unlock()
	if callsAfter != 2 {
		t.Fatalf("clock calls after first computation = %d, want 2", callsAfter)
	}

	warm := env.do(t, "GET", "/api/mission/hub", "", nil)
	if warm.Code != http.StatusOK || warm.Body.String() != first.rec.Body.String() {
		t.Fatalf("warm hit = %d, body=%q", warm.Code, warm.Body.String())
	}
	if len(*records) != 1 {
		t.Fatalf("warm hit emitted records: %v", *records)
	}
	if collectorCalls != 1 {
		t.Fatalf("collector calls after warm hit = %d, want 1", collectorCalls)
	}
	clockMu.Lock()
	callsAfterWarm := clockCalls
	clockMu.Unlock()
	if callsAfterWarm != 2 {
		t.Fatalf("clock calls after warm hit = %d, want 2", callsAfterWarm)
	}
}
