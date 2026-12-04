package httpapi

import (
	"context"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/usage"
)

func seedUsageItem(t *testing.T, env *testEnv, itemID, day string, input, output int64) {
	t.Helper()
	item := db.NativeUsageItem{
		Harness: "claude", ItemID: itemID, SessionID: "sess-" + itemID,
		Provenance: "lead", Agent: "Claude Code",
		Ts: 1794909600, UpdatedTs: 1794909600, Day: day,
		AllInput: input, AllOutput: output,
		Details: db.NativeItemDetails{Input: &input, Output: &output},
	}
	if _, err := db.UpsertNativeUsageItem(context.Background(), env.handle.Writer(), item); err != nil {
		t.Fatal(err)
	}
	if err := db.RecomputeUsageRange(context.Background(), env.handle.Writer(), "0000-00-00", "9999-12-31"); err != nil {
		t.Fatal(err)
	}
}

func usageTestEnv(t *testing.T) *testEnv {
	t.Helper()
	env := newTestEnv(t, nil)
	env.now = time.Date(2026, 11, 18, 12, 0, 0, 0, time.UTC)
	return env
}

func TestTokensUsageDefaultsAndFilters(t *testing.T) {
	env := usageTestEnv(t)
	seedUsageItem(t, env, "m1", "2026-11-17", 10, 5)

	body := decodeBody(t, env.do(t, "GET", "/api/tokens/usage", "", nil))
	data := body["data"].(map[string]any)
	if body["ok"] != true || data["period"].(float64) != 7 || data["totalTokens"].(float64) != 15 {
		t.Fatalf("body = %v", body)
	}
	if sources := data["sources"].([]any); len(sources) != 4 {
		t.Fatalf("sources = %v", sources)
	}

	filtered := decodeBody(t, env.do(t, "GET", "/api/tokens/usage?range=30d&agent=Claude%20Code&model=__unknown__", "", nil))
	if filtered["ok"] != true {
		t.Fatalf("filtered = %v", filtered)
	}
	if tokens := filtered["data"].(map[string]any)["totalTokens"].(float64); tokens != 15 {
		t.Fatalf("filtered tokens = %v", tokens)
	}
}

func TestTokensUsageValidation(t *testing.T) {
	env := usageTestEnv(t)
	seedUsageItem(t, env, "m1", "2026-11-17", 10, 5)

	cases := map[string]string{
		"/api/tokens/usage?range=":                            "bad range",
		"/api/tokens/usage?range=14d":                         "bad range",
		"/api/tokens/usage?from=2026-11-17":                   "bad date range",
		"/api/tokens/usage?from=2026-11-18&to=2026-11-17":     "bad date range",
		"/api/tokens/usage?from=2026-11-17&to=2026-11-19":     "bad date range",
		"/api/tokens/usage?agent=%00":                         "bad agent filter",
		"/api/tokens/usage?model=" + strings.Repeat("x", 300): "bad model filter",
		"/api/tokens/usage?project=%00":                       "bad project filter",
	}
	for target, message := range cases {
		rec := env.do(t, "GET", target, "", nil)
		if rec.Code != 400 {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
		body := decodeBody(t, rec)
		if body["ok"] != false || body["error"] != message {
			t.Fatalf("%s body = %v", target, body)
		}
	}

	// Valid dates bypass range validation entirely.
	body := decodeBody(t, env.do(t, "GET", "/api/tokens/usage?range=bad&from=2026-11-17&to=2026-11-18", "", nil))
	if body["ok"] != true || body["data"].(map[string]any)["period"].(float64) != 2 {
		t.Fatalf("date bypass = %v", body)
	}
	// Empty filters are omitted, not rejected.
	body = decodeBody(t, env.do(t, "GET", "/api/tokens/usage?agent=&model=&project=", "", nil))
	if body["ok"] != true {
		t.Fatalf("empty filters = %v", body)
	}
}

func TestTokensUsageDBFailureIsSafeEnvelope(t *testing.T) {
	env := usageTestEnv(t)
	seedUsageItem(t, env, "m1", "2026-11-17", 10, 5)
	if err := env.handle.Close(); err != nil {
		t.Fatal(err)
	}
	body := decodeBody(t, env.do(t, "GET", "/api/tokens/usage?range=7d", "", nil))
	if body["ok"] != false || body["error"] != "usage unavailable" {
		t.Fatalf("body = %v", body)
	}
}

func collectorForEnv(t *testing.T, env *testEnv) (*usage.Collector, usage.NativeRoots) {
	t.Helper()
	root := t.TempDir()
	roots := usage.NativeRoots{
		Claude:           filepath.Join(root, "claude"),
		Codex:            filepath.Join(root, "codex"),
		OpenCodeDataRoot: filepath.Join(root, "opencode"),
		OpenCodeDB:       filepath.Join(root, "opencode", "opencode.db"),
		Agy:              filepath.Join(root, "agy", "brain"),
		AgySummariesDB:   filepath.Join(root, "agy", "conversation_summaries.db"),
	}
	for _, dir := range []string{roots.Claude, roots.Codex, roots.OpenCodeDataRoot, roots.Agy} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	settings := func() (core.GeneralSettings, error) {
		value := core.DefaultSettings("/home/test")
		value.Integrations.Agents = core.AgentIntegrations{Claude: true, Codex: true, Opencode: true, Agy: true}
		return value, nil
	}
	collector := usage.NewCollector(usage.CollectorOptions{
		DB:        env.handle,
		JaxosHome: env.jaxosHome,
		UserHome:  env.userHome,
		Roots:     &usage.StartupConfig{Roots: roots},
		Settings:  settings,
		Now:       func() time.Time { return env.now },
		ReposRoot: filepath.Join(root, "repos"),
	})
	return collector, roots
}

func TestTokensUsageCollectNoCSRFGuardAndRoundTrip(t *testing.T) {
	env := usageTestEnv(t)
	collector, roots := collectorForEnv(t, env)
	env.srv = New(Options{
		DB:             env.handle,
		JaxosHome:      env.jaxosHome,
		UserHome:       env.userHome,
		LookupEnv:      func(string) (string, bool) { return "", false },
		Now:            func() time.Time { return env.now },
		Cores:          func() int { return 4 },
		Hostname:       func() (string, error) { return "testhost", nil },
		UsageCollector: collector,
	})

	line := `{"type":"assistant","sessionId":"sess-1","timestamp":"2026-11-17T10:00:00Z",` +
		`"message":{"id":"m1","model":"claude-sonnet-5-5","usage":{"input_tokens":10,"output_tokens":5}}}` + "\n"
	if err := os.MkdirAll(filepath.Join(roots.Claude, "proj"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(roots.Claude, "proj", "sess.jsonl"), []byte(line), 0o600); err != nil {
		t.Fatal(err)
	}

	rec := env.do(t, "POST", "/api/tokens/usage/collect", "", map[string]string{
		"Sec-Fetch-Site": "cross-site",
		"Origin":         "http://evil.example",
	})
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["ok"] != true {
		t.Fatalf("collect = %d %v", rec.Code, body)
	}
	data := body["data"].(map[string]any)
	if data["passes"].(float64) < 1 || data["caughtUp"] != true {
		t.Fatalf("collect data = %v", data)
	}
	if sources := data["sources"].([]any); len(sources) != 4 {
		t.Fatalf("sources = %v", sources)
	}

	snapshot := decodeBody(t, env.do(t, "GET", "/api/tokens/usage?range=30d", "", nil))
	if snapshot["ok"] != true {
		t.Fatalf("snapshot = %v", snapshot)
	}
	if tokens := snapshot["data"].(map[string]any)["totalTokens"].(float64); tokens != 15 {
		t.Fatalf("tokens = %v", tokens)
	}
}

func TestTokensUsageCollectSafeEnvelopeWithoutDB(t *testing.T) {
	root := t.TempDir()
	srv := New(Options{
		JaxosHome: filepath.Join(root, "jaxos"),
		UserHome:  filepath.Join(root, "home"),
		LookupEnv: func(string) (string, bool) { return "", false },
		Now:       func() time.Time { return time.Now() },
		Cores:     func() int { return 1 },
		Hostname:  func() (string, error) { return "testhost", nil },
	})
	req := request("POST", "/api/tokens/usage/collect", "")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["ok"] != false || body["error"] != "usage unavailable" {
		t.Fatalf("body = %v", body)
	}
}

func TestTokensUsageCollectMultiPassHistoricalFilesRolledUpImmediately(t *testing.T) {
	env := usageTestEnv(t)
	collector, roots := collectorForEnv(t, env)
	env.srv = New(Options{
		DB:             env.handle,
		JaxosHome:      env.jaxosHome,
		UserHome:       env.userHome,
		LookupEnv:      func(string) (string, bool) { return "", false },
		Now:            func() time.Time { return env.now },
		Cores:          func() int { return 4 },
		Hostname:       func() (string, error) { return "testhost", nil },
		UsageCollector: collector,
	})

	writeHistoricalBatch := func(start, count int) {
		t.Helper()
		dir := filepath.Join(roots.Claude, "proj")
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		for i := start; i < start+count; i++ {
			idx := strconv.Itoa(i)
			line := `{"type":"assistant","sessionId":"sess-` + idx + `","timestamp":"2026-11-08T10:00:00Z",` +
				`"message":{"id":"m-` + idx + `","model":"claude-sonnet-5-5","usage":{"input_tokens":10,"output_tokens":5}}}` + "\n"
			if err := os.WriteFile(filepath.Join(dir, "f"+idx+".jsonl"), []byte(line), 0o600); err != nil {
				t.Fatal(err)
			}
		}
	}

	// 8 files dated 10 days ago exceed maxFilesPerPass=6 and require >=2 passes.
	writeHistoricalBatch(0, 8)
	rec := env.do(t, "POST", "/api/tokens/usage/collect", "", nil)
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["ok"] != true {
		t.Fatalf("collect = %d %v", rec.Code, body)
	}
	data := body["data"].(map[string]any)
	if data["caughtUp"] != true || data["passes"].(float64) < 2 {
		t.Fatalf("collect data = %v", data)
	}
	snapshot := decodeBody(t, env.do(t, "GET", "/api/tokens/usage?range=30d", "", nil))
	if snapshot["ok"] != true {
		t.Fatalf("snapshot = %v", snapshot)
	}
	if tokens := snapshot["data"].(map[string]any)["totalTokens"].(float64); tokens != 120 {
		t.Fatalf("tokens after initial multi-pass = %v want 120", tokens)
	}

	// Adding 8 more historical files on the same UTC day (after full_refresh_day is set)
	// must also roll up immediately without waiting for the next UTC day.
	env.now = env.now.Add(61 * time.Second)
	writeHistoricalBatch(8, 8)
	rec = env.do(t, "POST", "/api/tokens/usage/collect", "", nil)
	body = decodeBody(t, rec)
	if rec.Code != 200 || body["ok"] != true {
		t.Fatalf("second collect = %d %v", rec.Code, body)
	}
	if body["data"].(map[string]any)["caughtUp"] != true {
		t.Fatalf("second collect data = %v", body["data"])
	}
	snapshot = decodeBody(t, env.do(t, "GET", "/api/tokens/usage?range=30d", "", nil))
	if tokens := snapshot["data"].(map[string]any)["totalTokens"].(float64); tokens != 240 {
		t.Fatalf("tokens after same-day historical batch = %v want 240", tokens)
	}
}

func TestTokensUsageCollectClosedDBReturnsSafeError(t *testing.T) {
	env := usageTestEnv(t)
	collector, _ := collectorForEnv(t, env)
	env.srv = New(Options{
		DB:             env.handle,
		JaxosHome:      env.jaxosHome,
		UserHome:       env.userHome,
		LookupEnv:      func(string) (string, bool) { return "", false },
		Now:            func() time.Time { return env.now },
		Cores:          func() int { return 4 },
		Hostname:       func() (string, error) { return "testhost", nil },
		UsageCollector: collector,
	})
	if err := env.handle.Close(); err != nil {
		t.Fatal(err)
	}
	rec := env.do(t, "POST", "/api/tokens/usage/collect", "", nil)
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["ok"] != false || body["error"] != "usage unavailable" {
		t.Fatalf("closed db collect = %d %v", rec.Code, body)
	}
}

func TestTokensUsageCollectRollupFailurePropagatesSafeError(t *testing.T) {
	env := usageTestEnv(t)
	collector, roots := collectorForEnv(t, env)
	env.srv = New(Options{
		DB:             env.handle,
		JaxosHome:      env.jaxosHome,
		UserHome:       env.userHome,
		LookupEnv:      func(string) (string, bool) { return "", false },
		Now:            func() time.Time { return env.now },
		Cores:          func() int { return 4 },
		Hostname:       func() (string, error) { return "testhost", nil },
		UsageCollector: collector,
	})
	line := `{"type":"assistant","sessionId":"sess-1","timestamp":"2026-11-17T10:00:00Z",` +
		`"message":{"id":"m1","model":"claude-sonnet-5-5","usage":{"input_tokens":10,"output_tokens":5}}}` + "\n"
	if err := os.MkdirAll(filepath.Join(roots.Claude, "proj"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(roots.Claude, "proj", "sess.jsonl"), []byte(line), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		if _, err := tx.ExecContext(context.Background(),
			"INSERT INTO native_usage_rollup_state (id, frozen_through_day) VALUES (1, '2026-08-20')"); err != nil {
			return err
		}
		_, err := tx.ExecContext(context.Background(),
			`CREATE TRIGGER fail_usage_rollup BEFORE INSERT ON native_usage_days
			 BEGIN SELECT RAISE(ABORT, 'rollup failed'); END`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	rec := env.do(t, "POST", "/api/tokens/usage/collect", "", nil)
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["ok"] != false || body["error"] != "usage unavailable" {
		t.Fatalf("rollup failure collect = %d %v", rec.Code, body)
	}
}
