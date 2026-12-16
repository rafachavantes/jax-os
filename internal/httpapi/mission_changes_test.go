package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
)

const turnStartedEvent = `{"project":"proj","role":"lead","type":"turn-started","source":"deterministic","emitter":"claude-userprompt","pane":"%1","tmux_incarnation":"10:20","payload":{}}`

const turnStoppedEvent = `{"project":"proj","role":"lead","type":"turn-stopped","source":"deterministic","emitter":"claude-stop","pane":"%1","tmux_incarnation":"10:20","payload":{"message_tail":"done"}}`

const toolUsedEvent = `{"project":"proj","role":"lead","type":"tool-used","source":"deterministic","emitter":"claude-toolused","pane":"%1","tmux_incarnation":"10:20","payload":{"tool":"Read"}}`

func missionChangesURL(since string) string {
	if since == "" {
		return "/api/mission/changes"
	}
	return "/api/mission/changes?since=" + url.QueryEscape(since)
}

func missionRevision(body map[string]any) string {
	rev, _ := body["data"].(string)
	return rev
}

func readMissionRevision(t *testing.T, env *testEnv) string {
	t.Helper()
	rec := env.do(t, "GET", missionChangesURL(""), "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/mission/changes status = %d body=%s", rec.Code, rec.Body.String())
	}
	body := decodeBody(t, rec)
	if body["ok"] != true {
		t.Fatalf("GET /api/mission/changes body = %v", body)
	}
	rev := missionRevision(body)
	if rev == "" {
		t.Fatalf("empty revision: %v", body)
	}
	return rev
}

func waitForMissionWaiters(t *testing.T, env *testEnv, want int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		env.srv.missionMu.Lock()
		got := env.srv.missionWaiters
		env.srv.missionMu.Unlock()
		if got == want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("mission waiters = %d, want %d", got, want)
		}
		time.Sleep(time.Millisecond)
	}
}

type missionWait struct {
	rec  *httptest.ResponseRecorder
	done chan struct{}
}

func startMissionWait(t *testing.T, env *testEnv, since string, ctx context.Context) *missionWait {
	t.Helper()
	req := request("GET", missionChangesURL(since), "").WithContext(ctx)
	w := &missionWait{rec: httptest.NewRecorder(), done: make(chan struct{})}
	go func() {
		defer close(w.done)
		env.srv.Handler().ServeHTTP(w.rec, req)
	}()
	return w
}

func waitMissionDone(t *testing.T, w *missionWait, label string) {
	t.Helper()
	select {
	case <-w.done:
	case <-time.After(2 * time.Second):
		t.Fatalf("%s did not finish", label)
	}
}

func hubTestEnv(t *testing.T) *testEnv {
	t.Helper()
	env := newTestEnv(t, func(opts *Options) {
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) { return []host.LivePane{}, nil }
	})
	ensureReposRoot(t, env)
	return env
}

func TestMissionChangesTurnEventsWakeWaiters(t *testing.T) {
	for _, tc := range []struct {
		name  string
		event string
	}{
		{"turn-started", turnStartedEvent},
		{"turn-stopped", turnStoppedEvent},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := hubTestEnv(t)
			beforeHub := dataOf(t, env.do(t, "GET", "/api/mission/hub", "", nil))
			if _, ok := beforeHub["byProject"].(map[string]any)["proj"]; ok {
				t.Fatal("project present before any event")
			}
			revA := readMissionRevision(t, env)

			ctx1, cancel1 := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel1()
			ctx2, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel2()
			wait1 := startMissionWait(t, env, revA, ctx1)
			wait2 := startMissionWait(t, env, revA, ctx2)
			waitForMissionWaiters(t, env, 2)

			postBody := decodeBody(t, env.do(t, "POST", "/api/workflow/events", tc.event, nil))
			if postBody["ok"] != true {
				t.Fatalf("POST event = %v", postBody)
			}
			waitMissionDone(t, wait1, "waiter 1")
			waitMissionDone(t, wait2, "waiter 2")

			rev1 := missionRevision(decodeBody(t, wait1.rec))
			rev2 := missionRevision(decodeBody(t, wait2.rec))
			if rev1 == "" || rev1 != rev2 {
				t.Fatalf("waiters returned %q and %q", rev1, rev2)
			}
			if rev1 == revA {
				t.Fatal("waiters returned the unchanged revision")
			}
			if got := missionRevision(decodeBody(t, env.do(t, "GET", missionChangesURL(""), "", nil))); got != rev1 {
				t.Fatalf("immediate read = %q, want %q", got, rev1)
			}

			afterHub := dataOf(t, env.do(t, "GET", "/api/mission/hub", "", nil))
			byProject, _ := afterHub["byProject"].(map[string]any)
			project, ok := byProject["proj"].(map[string]any)
			if !ok {
				t.Fatalf("immediate hub read missing committed project: %v", afterHub)
			}
			timeline, _ := project["timeline"].([]any)
			found := false
			for _, item := range timeline {
				row, _ := item.(map[string]any)
				if row["type"] == tc.name {
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("immediate hub read missing committed %s: %v", tc.name, project)
			}
			waitForMissionWaiters(t, env, 0)
		})
	}
}

func TestMissionChangesInvalidAndOtherEventsKeepRevision(t *testing.T) {
	env := hubTestEnv(t)
	revA := readMissionRevision(t, env)

	invalid := decodeBody(t, env.do(t, "POST", "/api/workflow/events", `{"project":"proj"}`, nil))
	if invalid["ok"] != false {
		t.Fatalf("invalid event accepted: %v", invalid)
	}
	if got := readMissionRevision(t, env); got != revA {
		t.Fatalf("invalid event changed revision: %q != %q", got, revA)
	}

	other := decodeBody(t, env.do(t, "POST", "/api/workflow/events", toolUsedEvent, nil))
	if other["ok"] != true {
		t.Fatalf("other event rejected: %v", other)
	}
	if got := readMissionRevision(t, env); got != revA {
		t.Fatalf("tool-used changed revision: %q != %q", got, revA)
	}
}

func TestMissionChangesStaleCursorAndEpochMismatchReturnImmediately(t *testing.T) {
	env := hubTestEnv(t)
	revA := readMissionRevision(t, env)
	if body := decodeBody(t, env.do(t, "POST", "/api/workflow/events", turnStartedEvent, nil)); body["ok"] != true {
		t.Fatalf("POST event = %v", body)
	}
	revB := readMissionRevision(t, env)
	if revB == revA {
		t.Fatal("revision did not change after turn-started")
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	stale := startMissionWait(t, env, revA, ctx)
	waitMissionDone(t, stale, "stale cursor")
	if got := missionRevision(decodeBody(t, stale.rec)); got != revB {
		t.Fatalf("stale cursor returned %q, want %q", got, revB)
	}

	other := hubTestEnv(t)
	revC := readMissionRevision(t, other)
	if revC == revA {
		t.Fatal("new server reused the old revision")
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), time.Second)
	defer cancel2()
	mismatch := startMissionWait(t, other, revA, ctx2)
	waitMissionDone(t, mismatch, "epoch mismatch")
	if got := missionRevision(decodeBody(t, mismatch.rec)); got != revC {
		t.Fatalf("epoch mismatch returned %q, want %q", got, revC)
	}
}

func TestMissionChangesTimeoutReturnsRevision(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const revA = "rev-a"
		srv := &Server{missionRevision: revA, missionChanged: make(chan struct{})}
		req := request("GET", missionChangesURL(revA), "")
		rec := httptest.NewRecorder()
		done := make(chan struct{})
		start := time.Now()
		go func() {
			defer close(done)
			srv.handleMissionChanges(rec, req)
		}()
		synctest.Wait()
		srv.missionMu.Lock()
		waiters := srv.missionWaiters
		srv.missionMu.Unlock()
		if waiters != 1 {
			t.Fatalf("waiters before advance = %d", waiters)
		}
		time.Sleep(missionWaitTimeout)
		<-done
		if elapsed := time.Since(start); elapsed != missionWaitTimeout {
			t.Fatalf("timeout elapsed = %v, want %v", elapsed, missionWaitTimeout)
		}
		body := map[string]any{}
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("decode %q: %v", rec.Body.String(), err)
		}
		if body["ok"] != true || missionRevision(body) != revA {
			t.Fatalf("timeout response = %v", body)
		}
		srv.missionMu.Lock()
		defer srv.missionMu.Unlock()
		if srv.missionWaiters != 0 {
			t.Fatalf("waiters after timeout = %d", srv.missionWaiters)
		}
	})
}

func TestMissionChangesCancellationFreesCapacity(t *testing.T) {
	env := hubTestEnv(t)
	revA := readMissionRevision(t, env)

	cancels := make([]context.CancelFunc, 0, 16)
	waits := make([]*missionWait, 0, 16)
	defer func() {
		for _, cancel := range cancels {
			cancel()
		}
		for _, wait := range waits {
			<-wait.done
		}
	}()
	for i := 0; i < missionWaiterCap; i++ {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		cancels = append(cancels, cancel)
		waits = append(waits, startMissionWait(t, env, revA, ctx))
	}
	waitForMissionWaiters(t, env, missionWaiterCap)

	saturated := env.do(t, "GET", missionChangesURL(revA), "", nil)
	if saturated.Code != http.StatusServiceUnavailable {
		t.Fatalf("saturated status = %d body=%s", saturated.Code, saturated.Body.String())
	}
	satBody := decodeBody(t, saturated)
	if satBody["ok"] != false || satBody["error"] == nil || satBody["error"] == "" {
		t.Fatalf("saturated body = %v", satBody)
	}

	cancels[0]()
	waitMissionDone(t, waits[0], "canceled waiter")
	waitForMissionWaiters(t, env, missionWaiterCap-1)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	cancels = append(cancels, cancel)
	extra := startMissionWait(t, env, revA, ctx)
	waits[0] = extra
	waitForMissionWaiters(t, env, missionWaiterCap)

	if body := decodeBody(t, env.do(t, "POST", "/api/workflow/events", turnStartedEvent, nil)); body["ok"] != true {
		t.Fatalf("POST event = %v", body)
	}
	revB := readMissionRevision(t, env)
	if revB == revA {
		t.Fatal("revision unchanged after wake")
	}
	for i := range waits {
		waitMissionDone(t, waits[i], fmt.Sprintf("admitted waiter %d", i))
		got := missionRevision(decodeBody(t, waits[i].rec))
		if got != revB {
			t.Fatalf("admitted waiter %d revision = %q, want %q", i, got, revB)
		}
	}
	waitForMissionWaiters(t, env, 0)
}

func TestMissionChangesCrossSiteAndNoStore(t *testing.T) {
	env := hubTestEnv(t)
	revA := readMissionRevision(t, env)

	blocked := env.do(t, "GET", missionChangesURL(revA), "", map[string]string{"Sec-Fetch-Site": "cross-site"})
	if got := blocked.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q", got)
	}
	body := decodeBody(t, blocked)
	if body["ok"] != false || body["error"] != "cross-site request blocked" {
		t.Fatalf("cross-site body = %v", body)
	}

	okRec := env.do(t, "GET", missionChangesURL(""), "", nil)
	if got := okRec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q", got)
	}
	if got := missionRevision(decodeBody(t, okRec)); got != revA {
		t.Fatalf("revision = %q, want %q", got, revA)
	}
}

func TestMissionChangesHTTPWaitUsesProductionServerSettings(t *testing.T) {
	env := hubTestEnv(t)
	srv := httptest.NewUnstartedServer(env.srv.Handler())
	srv.Config.ReadHeaderTimeout = 10 * time.Second
	srv.Start()
	defer srv.Close()
	if srv.Config.WriteTimeout != 0 && srv.Config.WriteTimeout <= 30*time.Second {
		t.Fatalf("WriteTimeout = %v; production has none and the long poll is 25s", srv.Config.WriteTimeout)
	}

	client := &http.Client{Timeout: 5 * time.Second}
	res, err := client.Get(srv.URL + "/api/mission/changes")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(res.Body)
	_ = res.Body.Close()
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode %q: %v", raw, err)
	}
	revA := missionRevision(body)
	if revA == "" {
		t.Fatalf("revision response = %v", body)
	}

	done := make(chan error, 1)
	var revB string
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, "GET", srv.URL+missionChangesURL(revA), nil)
		if err != nil {
			done <- err
			return
		}
		res, err := client.Do(req)
		if err != nil {
			done <- err
			return
		}
		defer func() { _ = res.Body.Close() }()
		raw, err := io.ReadAll(res.Body)
		if err != nil {
			done <- err
			return
		}
		var waitBody map[string]any
		if err := json.Unmarshal(raw, &waitBody); err != nil {
			done <- err
			return
		}
		if waitBody["ok"] != true {
			done <- fmt.Errorf("wait body = %v", waitBody)
			return
		}
		revB = missionRevision(waitBody)
		done <- nil
	}()
	waitForMissionWaiters(t, env, 1)

	postRes, err := client.Post(srv.URL+"/api/workflow/events", "application/json", strings.NewReader(turnStartedEvent))
	if err != nil {
		t.Fatal(err)
	}
	postRaw, _ := io.ReadAll(postRes.Body)
	_ = postRes.Body.Close()
	if !strings.Contains(string(postRaw), `"ok":true`) {
		t.Fatalf("POST response = %s", postRaw)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("HTTP long poll did not wake")
	}
	if revB == "" || revB == revA {
		t.Fatalf("HTTP wait returned %q, want changed revision from %q", revB, revA)
	}
	waitForMissionWaiters(t, env, 0)
}
