package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/db"
)

type testEnv struct {
	srv       *Server
	handle    *db.DbHandle
	jaxosHome string
	userHome  string
	claudeDir string
	codexDir  string
	now       time.Time
}

func newTestEnv(t *testing.T, mutate func(*Options)) *testEnv {
	t.Helper()
	root := t.TempDir()
	userHome := filepath.Join(root, "home")
	env := &testEnv{
		jaxosHome: filepath.Join(root, "jaxos"),
		userHome:  userHome,
		claudeDir: filepath.Join(userHome, ".claude"),
		codexDir:  filepath.Join(userHome, ".codex"),
		now:       time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC),
	}
	handle, err := db.OpenInMemory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = handle.Close() })
	env.handle = handle
	opts := Options{
		DB:              handle,
		JaxosHome:       env.jaxosHome,
		UserHome:        env.userHome,
		LookupEnv:       func(string) (string, bool) { return "", false },
		Now:             func() time.Time { return env.now },
		Cores:           func() int { return 4 },
		Hostname:        func() (string, error) { return "testhost", nil },
		ClaudeConfigDir: env.claudeDir,
		CodexHome:       env.codexDir,
		ModelLister: func(context.Context, string) map[string]map[string]any {
			return nil
		},
	}
	if mutate != nil {
		mutate(&opts)
	}
	env.srv = New(opts)
	return env
}

func (e *testEnv) do(t *testing.T, method, target, body string, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	req := request(method, target, body)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	e.srv.Handler().ServeHTTP(rec, req)
	return rec
}

func (e *testEnv) write(t *testing.T, fn func(tx *db.Tx) error) {
	t.Helper()
	if err := e.handle.Writer().WriteTx(context.Background(), fn); err != nil {
		t.Fatal(err)
	}
}

func insertMutations(t *testing.T, env *testEnv, kind string, count int, base time.Time) {
	t.Helper()
	for i := 0; i < count; i++ {
		_, err := db.InsertMutation(context.Background(), env.handle.Writer(), db.MutationEntry{
			"ts":   base.Add(time.Duration(i) * time.Minute).UTC().Format("2006-01-02T15:04:05.000Z"),
			"kind": kind,
			"ok":   true,
		}, env.now)
		if err != nil {
			t.Fatal(err)
		}
	}
}

func dataOf(t *testing.T, rec *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	body := decodeBody(t, rec)
	if body["ok"] != true {
		t.Fatalf("not ok: %v", body)
	}
	data, ok := body["data"].(map[string]any)
	if !ok {
		t.Fatalf("data is not an object: %v", body)
	}
	return data
}

func jsonRows(t *testing.T, data map[string]any) []any {
	t.Helper()
	rows, ok := data["rows"].([]any)
	if !ok {
		t.Fatalf("rows is not an array: %v", data)
	}
	return rows
}

func TestHealthEmpty(t *testing.T) {
	env := newTestEnv(t, nil)
	rec := env.do(t, "GET", "/api/health", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if got := rec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q", got)
	}
	data := dataOf(t, rec)
	if data["latest"] != nil {
		t.Fatalf("latest = %v", data["latest"])
	}
	for _, key := range []string{"series", "spark"} {
		if arr, ok := data[key].([]any); !ok || len(arr) != 0 {
			t.Fatalf("%s = %v", key, data[key])
		}
	}
	if data["seriesMax"] != nil || data["services"] != nil || data["collectedAgoS"] != nil {
		t.Fatalf("unexpected data: %v", data)
	}
	if data["cores"] != float64(4) || data["hostname"] != "testhost" {
		t.Fatalf("metadata = %v", data)
	}
}

func TestHealthRanges(t *testing.T) {
	env := newTestEnv(t, nil)
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`INSERT INTO metrics (ts, cpu_pct, mem_used_mb, mem_total_mb, swap_used_mb, disk_used_gb, disk_total_gb, load1, load5, load15, uptime_s, services)
			 VALUES ('2026-12-03T09:50:00.000Z', 10, 100, 1000, 0, 5, 20, 1, 2, 3, 100, '{"units":{},"containers":[]}'),
			        ('2026-12-03T08:00:00.000Z', 20, 200, 1000, 0, 6, 20, 1, 2, 3, 200, '{"units":{},"containers":[]}')`)
		return err
	})
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`INSERT INTO metrics_hourly (hour, cpu_pct_avg, cpu_pct_max, mem_used_mb_avg, mem_used_mb_max, load5_max, disk_used_gb_last, samples)
			 VALUES ('2026-12-03T09', 10, 20, 100, 200, 2, 5, 1), ('2026-12-03T08', 30, 40, 300, 400, 3, 6, 1)`)
		return err
	})

	cases := []struct {
		query string
		want  int
	}{
		{"", 2},
		{"?range=1h", 1},
		{"?range=24h", 2},
		{"?range=7d", 2},
		{"?range=bogus", 2},
	}
	for _, tc := range cases {
		data := dataOf(t, env.do(t, "GET", "/api/health"+tc.query, "", nil))
		series := data["series"].([]any)
		if len(series) != tc.want {
			t.Fatalf("%q series = %d want %d", tc.query, len(series), tc.want)
		}
	}

	data := dataOf(t, env.do(t, "GET", "/api/health", "", nil))
	if data["collectedAgoS"] != float64(600) {
		t.Fatalf("collectedAgoS = %v", data["collectedAgoS"])
	}

	data = dataOf(t, env.do(t, "GET", "/api/health?range=90d", "", nil))
	series, okSeries := data["series"].([]any)
	seriesMax, okMax := data["seriesMax"].([]any)
	if !okSeries || !okMax || len(series) != 2 || len(seriesMax) != 2 {
		t.Fatalf("90d series = %v seriesMax = %v", data["series"], data["seriesMax"])
	}
}

func TestAuditValidation(t *testing.T) {
	env := newTestEnv(t, nil)
	insertMutations(t, env, "test-kind", 3, time.Date(2026, 12, 2, 0, 0, 0, 0, time.UTC))

	for _, target := range []string{"/api/audit?offset=0", "/api/audit?offset="} {
		body := decodeBody(t, env.do(t, "GET", target, "", nil))
		if body["ok"] != false || body["error"] != "offset is not supported" {
			t.Fatalf("%s body = %v", target, body)
		}
	}

	longKind := url.QueryEscape(fmt.Sprintf("%0257d", 0))
	body := decodeBody(t, env.do(t, "GET", "/api/audit?kind="+longKind, "", nil))
	if body["ok"] != false || body["error"] != "invalid payload" {
		t.Fatalf("long kind body = %v", body)
	}

	if data := dataOf(t, env.do(t, "GET", "/api/audit?kind=", "", nil)); len(jsonRows(t, data)) != 3 {
		t.Fatalf("empty kind must be unset: %v", data)
	}

	for _, bound := range []string{"%00", "not-a-date", "Dec+3+2026"} {
		body := decodeBody(t, env.do(t, "GET", "/api/audit?from="+bound, "", nil))
		if body["ok"] != false || body["error"] != "invalid payload" {
			t.Fatalf("from=%s body = %v", bound, body)
		}
	}
	tooLong := url.QueryEscape(fmt.Sprintf("%065d", 0))
	if body := decodeBody(t, env.do(t, "GET", "/api/audit?to="+tooLong, "", nil)); body["error"] != "invalid payload" {
		t.Fatalf("long to body = %v", body)
	}
	if data := dataOf(t, env.do(t, "GET", "/api/audit?from=&to=", "", nil)); len(jsonRows(t, data)) != 3 {
		t.Fatalf("empty bounds must be unset: %v", data)
	}

	for _, target := range []string{"/api/audit?cursor=", "/api/audit?cursor=abc", "/api/audit?cursor=!!!!"} {
		body := decodeBody(t, env.do(t, "GET", target, "", nil))
		if body["ok"] != false || body["error"] != "invalid cursor" {
			t.Fatalf("%s body = %v", target, body)
		}
	}
}

func TestAuditBoundPassThrough(t *testing.T) {
	env := newTestEnv(t, nil)
	_, err := db.InsertMutation(context.Background(), env.handle.Writer(), db.MutationEntry{
		"ts": "2026-12-03T10:00:00.000Z", "kind": "bound-kind", "ok": true,
	}, env.now)
	if err != nil {
		t.Fatal(err)
	}
	for _, bound := range []string{"2026-12-03T10:00Z", "2026-12-03T10:00", "2026-12-03T10:00:00Z", "2026-12-03T10:00:00.123Z", "2026-12-03T10:00:00%2B02:00"} {
		if body := decodeBody(t, env.do(t, "GET", "/api/audit?kind=bound-kind&from="+bound, "", nil)); body["ok"] != true {
			t.Fatalf("from=%s rejected: %v", bound, body)
		}
	}
	data := dataOf(t, env.do(t, "GET", "/api/audit?kind=bound-kind&from=2026-12-03", "", nil))
	if len(jsonRows(t, data)) != 1 {
		t.Fatalf("from date rows = %v", data["rows"])
	}
	data = dataOf(t, env.do(t, "GET", "/api/audit?kind=bound-kind&to=2026-12-03T09:00:00Z", "", nil))
	if len(jsonRows(t, data)) != 0 {
		t.Fatalf("to before row must exclude: %v", data)
	}
	data = dataOf(t, env.do(t, "GET", "/api/audit?kind=bound-kind&from=2026-12-03T09:00:00Z", "", nil))
	if len(jsonRows(t, data)) != 1 {
		t.Fatalf("from before row must include: %v", data)
	}
}

func TestAuditLimit(t *testing.T) {
	env := newTestEnv(t, nil)
	insertMutations(t, env, "limit-kind", 60, time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC))

	cases := []struct {
		limit string
		want  int
	}{
		{"", 50},
		{"&limit=", 50},
		{"&limit=" + url.QueryEscape(" 10 "), 10},
		{"&limit=1e2", 60},
		{"&limit=10.0", 10},
		{"&limit=201", 60},
		{"&limit=99999999999999999999", 60},
		{"&limit=1e309", 50},
		{"&limit=10px", 50},
		{"&limit=abc", 50},
		{"&limit=1.5", 50},
		{"&limit=0", 50},
		{"&limit=-1", 50},
		{"&limit=0x10", 50},
		{"&limit=1_000", 50},
	}
	for _, tc := range cases {
		data := dataOf(t, env.do(t, "GET", "/api/audit?kind=limit-kind"+tc.limit, "", nil))
		if rows := jsonRows(t, data); len(rows) != tc.want {
			t.Fatalf("limit %q rows = %d want %d", tc.limit, len(rows), tc.want)
		}
	}
}

func TestAuditPagination(t *testing.T) {
	env := newTestEnv(t, nil)
	insertMutations(t, env, "page-kind", 25, time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC))

	first := dataOf(t, env.do(t, "GET", "/api/audit?kind=page-kind&limit=10", "", nil))
	firstRows := jsonRows(t, first)
	if len(firstRows) != 10 {
		t.Fatalf("first page = %d", len(firstRows))
	}
	if first["total"] != float64(25) {
		t.Fatalf("total = %v", first["total"])
	}
	nextCursor, ok := first["nextCursor"].(string)
	if !ok || nextCursor == "" {
		t.Fatalf("nextCursor = %v", first["nextCursor"])
	}
	second := dataOf(t, env.do(t, "GET", "/api/audit?kind=page-kind&limit=10&cursor="+url.QueryEscape(nextCursor), "", nil))
	secondRows := jsonRows(t, second)
	if len(secondRows) != 10 {
		t.Fatalf("second page = %d", len(secondRows))
	}
	seen := map[float64]struct{}{}
	for _, row := range firstRows {
		seen[row.(map[string]any)["id"].(float64)] = struct{}{}
	}
	for _, row := range secondRows {
		if _, dup := seen[row.(map[string]any)["id"].(float64)]; dup {
			t.Fatalf("id repeated across pages: %v", row)
		}
	}
	nextCursor2, ok := second["nextCursor"].(string)
	if !ok || nextCursor2 == "" {
		t.Fatalf("second nextCursor = %v", second["nextCursor"])
	}
	third := dataOf(t, env.do(t, "GET", "/api/audit?kind=page-kind&limit=10&cursor="+url.QueryEscape(nextCursor2), "", nil))
	if rows := jsonRows(t, third); len(rows) != 5 || third["nextCursor"] != nil {
		t.Fatalf("third page = %v", third)
	}
}

func TestHealthLatestView(t *testing.T) {
	env := newTestEnv(t, nil)

	empty := dataOf(t, env.do(t, "GET", "/api/health?view=latest", "", nil))
	if len(empty) != 1 {
		t.Fatalf("empty latest data = %v", empty)
	}
	if latest, ok := empty["latest"]; !ok || latest != nil {
		t.Fatalf("empty latest payload = %v", empty)
	}

	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`INSERT INTO metrics (ts, cpu_pct, mem_used_mb, mem_total_mb, swap_used_mb, disk_used_gb, disk_total_gb, load1, load5, load15, uptime_s, services)
			 VALUES ('2026-12-03T09:50:00.000Z', 10, 100, 1000, 0, 5, 20, 1, 2, 3, 100, '{"units":{"old":"active"},"containers":[]}'),
			        ('2026-12-03T09:50:00.000Z', 20, 200, 1000, 0, 6, 20, 2, 3, 4, 200, '{"units":{"new":"active"},"containers":[]}'),
			        ('2026-12-03T08:00:00.000Z', 30, 300, 1000, 0, 7, 20, 3, 4, 5, 300, '{"units":{},"containers":[]}')`)
		return err
	})

	rec := env.do(t, "GET", "/api/health?view=latest", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("latest status = %d", rec.Code)
	}
	if got := rec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q", got)
	}
	data := dataOf(t, rec)
	if len(data) != 1 {
		t.Fatalf("latest data keys = %v", data)
	}
	for _, key := range []string{"series", "seriesMax", "spark", "services", "cores", "hostname", "collectedAgoS"} {
		if _, present := data[key]; present {
			t.Fatalf("latest response unexpectedly included %q: %v", key, data)
		}
	}
	latest, ok := data["latest"].(map[string]any)
	if !ok {
		t.Fatalf("latest = %v", data["latest"])
	}
	if latest["ts"] != "2026-12-03T09:50:00.000Z" || latest["cpuPct"] != float64(20) ||
		latest["memUsedMb"] != float64(200) || latest["uptimeS"] != float64(200) {
		t.Fatalf("latest row = %v", latest)
	}

	rangeData := dataOf(t, env.do(t, "GET", "/api/health?range=24h", "", nil))
	if series, ok := rangeData["series"].([]any); !ok || len(series) != 3 {
		t.Fatalf("range series = %v", rangeData["series"])
	}

	failed := newTestEnv(t, nil)
	if err := failed.handle.Close(); err != nil {
		t.Fatal(err)
	}
	body := decodeBody(t, failed.do(t, "GET", "/api/health?view=latest", "", nil))
	if body["ok"] != false || body["error"] == nil || body["error"] == "" {
		t.Fatalf("closed DB body = %v", body)
	}
	if _, present := body["data"]; present {
		t.Fatalf("failure envelope carried data: %v", body)
	}

	canceledEnv := newTestEnv(t, nil)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := request("GET", "/api/health?view=latest", "").WithContext(ctx)
	rec = httptest.NewRecorder()
	canceledEnv.srv.Handler().ServeHTTP(rec, req)
	canceled := map[string]any{}
	if err := json.Unmarshal(rec.Body.Bytes(), &canceled); err != nil {
		t.Fatalf("decode canceled body %q: %v", rec.Body.String(), err)
	}
	if canceled["ok"] != false || canceled["error"] == nil || canceled["error"] == "" {
		t.Fatalf("canceled body = %v", canceled)
	}
}
