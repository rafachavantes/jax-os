package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/integrations"
)

func hasArg(args []string, want string) bool {
	for _, arg := range args {
		if arg == want {
			return true
		}
	}
	return false
}

const onePrJSON = `[{"number":1,"title":"Fix","isDraft":false,"url":"https://github.com/o/r/pull/1",
	"statusCheckRollup":[{"__typename":"CheckRun","conclusion":"SUCCESS"}],
	"updatedAt":"2026-12-03T10:00:00Z","author":{"login":"viewer"},
	"reviewDecision":"APPROVED","mergeStateStatus":"CLEAN"}]`

func TestMissionPrsDisabledQuiet(t *testing.T) {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		t.Fatalf("disabled github must not run %v", cmd.Args)
		return host.CommandResult{}, nil
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	body := decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	data, ok := body["data"].(map[string]any)
	if body["ok"] != true || !ok || len(data) != 0 {
		t.Fatalf("body = %v", body)
	}

	writeSettingsFile(t, env.jaxosHome, `{`)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	if body["ok"] != true || len(body["data"].(map[string]any)) != 0 {
		t.Fatalf("malformed settings = %v", body)
	}
}

func TestMissionPrsScopesAndDynamicRoot(t *testing.T) {
	root := filepath.Join(t.TempDir(), "custom-repos")
	writeProjectStatus(t, root, "alpha")
	writeProjectStatus(t, filepath.Join(root, "parent"), "beta")

	var mu sync.Mutex
	var gitDirs []string
	viewerCalls := 0
	authorOnList := false
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		mu.Lock()
		defer mu.Unlock()
		switch {
		case cmd.Name == "git":
			gitDirs = append(gitDirs, cmd.Args[1])
			return host.CommandResult{Stdout: "git@github.com:o/r.git"}, nil
		case hasArg(cmd.Args, "api"):
			viewerCalls++
			return host.CommandResult{Stdout: "viewer\n"}, nil
		default:
			authorOnList = hasArg(cmd.Args, "--author")
			return host.CommandResult{Stdout: onePrJSON}, nil
		}
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":true}}`, root))

	body := decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	data := body["data"].(map[string]any)
	if len(data) != 2 {
		t.Fatalf("data = %v", data)
	}
	for _, dir := range []string{"alpha", "beta"} {
		entry, ok := data[dir].(map[string]any)
		if !ok || entry["ok"] != true || len(entry["prs"].([]any)) != 1 || entry["truncated"] != false {
			t.Fatalf("%s = %v", dir, data[dir])
		}
	}
	if viewerCalls != 1 || !authorOnList {
		t.Fatalf("mine scope: viewer=%d author=%v", viewerCalls, authorOnList)
	}
	if !hasArg(gitDirs, filepath.Join(root, "alpha")) || !hasArg(gitDirs, filepath.Join(root, "parent", "beta")) {
		t.Fatalf("git dirs = %v", gitDirs)
	}

	mu.Lock()
	viewerCalls = 0
	authorOnList = false
	mu.Unlock()
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs?scope=all", "", nil))
	if body["ok"] != true {
		t.Fatalf("all body = %v", body)
	}
	if viewerCalls != 0 || authorOnList {
		t.Fatalf("all scope: viewer=%d author=%v", viewerCalls, authorOnList)
	}
}

func TestMissionPrsPerProjectIsolation(t *testing.T) {
	root := filepath.Join(t.TempDir(), "repos")
	writeProjectStatus(t, root, "good")
	writeProjectStatus(t, root, "bad")
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		switch {
		case cmd.Name == "git" && strings.Contains(cmd.Args[1], "bad"):
			return host.CommandResult{Stdout: "git@github.com:o/bad.git"}, nil
		case cmd.Name == "git":
			return host.CommandResult{Stdout: "git@github.com:o/good.git"}, nil
		case hasArg(cmd.Args, "api"):
			return host.CommandResult{Stdout: "viewer"}, nil
		default:
			if hasArg(cmd.Args, "o/bad") {
				return host.CommandResult{Stderr: "gh: boom"}, fmt.Errorf("exit status 1")
			}
			return host.CommandResult{Stdout: onePrJSON}, nil
		}
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":true}}`, root))

	body := decodeBody(t, env.do(t, "GET", "/api/mission/prs?scope=all", "", nil))
	data := body["data"].(map[string]any)
	good := data["good"].(map[string]any)
	bad := data["bad"].(map[string]any)
	if good["ok"] != true || len(good["prs"].([]any)) != 1 {
		t.Fatalf("good = %v", good)
	}
	if bad["ok"] != false || bad["error"] != "gh: boom" {
		t.Fatalf("bad = %v", bad)
	}
}

type subsServer struct {
	server   *httptest.Server
	requests int32
	respond  func(t *testing.T, path string) (int, string, map[string]string)
}

func newSubsServer(t *testing.T, respond func(t *testing.T, path string) (int, string, map[string]string)) *subsServer {
	t.Helper()
	subs := &subsServer{respond: respond}
	subs.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&subs.requests, 1)
		status, body, headers := 200, "", map[string]string(nil)
		if subs.respond != nil {
			status, body, headers = subs.respond(t, r.URL.Path)
		}
		for key, value := range headers {
			w.Header().Set(key, value)
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(subs.server.Close)
	return subs
}

func defaultSubsRespond(t *testing.T, path string) (int, string, map[string]string) {
	switch path {
	case "/anthropic":
		return 200, `{"five_hour":{"utilization":10}}`, nil
	case "/codex":
		return 200, `{"rate_limit":{}}`, nil
	case "/opencode":
		return 200, `{"usage":{"monthly":{"percent":5}}}`, nil
	case "/gemini/v1internal:loadCodeAssist":
		return 200, `{}`, nil
	case "/gemini/v1internal:fetchAvailableModels":
		return 200, `{"models":{}}`, nil
	}
	t.Fatalf("unexpected path %s", path)
	return 500, "", nil
}

func writeSubsCreds(t *testing.T, userHome string, now time.Time) {
	t.Helper()
	writeTestFile(t, filepath.Join(userHome, ".claude", ".credentials.json"),
		fmt.Sprintf(`{"claudeAiOauth":{"accessToken":"tok","expiresAt":%d,"subscriptionType":"max"}}`, now.Add(24*time.Hour).UnixMilli()))
	writeTestFile(t, filepath.Join(userHome, ".codex", "auth.json"), `{"tokens":{"access_token":"tok"}}`)
	writeTestFile(t, filepath.Join(userHome, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		`{"token":{"access_token":"tok","expiry":"`+now.Add(24*time.Hour).Format(time.RFC3339)+`"}}`)
}

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func newSubsHTTPEnv(t *testing.T, respond func(t *testing.T, path string) (int, string, map[string]string)) (*testEnv, *subsServer) {
	t.Helper()
	subs := newSubsServer(t, respond)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	env := newTestEnv(t, func(opts *Options) {
		collector := integrations.NewSubscriptionCollector(subs.server.Client(), opts.UserHome,
			func() string { return "tok-opencode" }, func() time.Time { return now })
		collector.AnthropicURL = subs.server.URL + "/anthropic"
		collector.CodexURL = subs.server.URL + "/codex"
		collector.OpenCodeURL = subs.server.URL + "/opencode"
		collector.GeminiBaseURL = subs.server.URL + "/gemini"
		opts.Subscriptions = collector
	})
	writeSubsCreds(t, env.userHome, now)
	return env, subs
}

func subsPayload(t *testing.T, body map[string]any) map[string]any {
	t.Helper()
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	return body["data"].(map[string]any)
}

func TestTokensSubscriptionsDecoupledAndFallback(t *testing.T) {
	env, subs := newSubsHTTPEnv(t, defaultSubsRespond)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{
		"agents":{"claude":true,"codex":true,"opencode":true,"agy":true},
		"subscriptions":{"claude":false,"codex":true,"opencodeGo":false,"agy":false}}}`)
	data := subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))
	if anthropic := data["anthropic"].(map[string]any); anthropic["error"] != "disabled" {
		t.Fatalf("explicit subscriptions must override agents: %v", data)
	}
	if codex := data["codex"].(map[string]any); codex["ok"] != true {
		t.Fatalf("codex = %v", codex)
	}
	if opencode := data["opencode"].(map[string]any); opencode["error"] != "disabled" {
		t.Fatalf("opencode = %v", opencode)
	}
	if gemini := data["gemini"].(map[string]any); gemini["error"] != "disabled" {
		t.Fatalf("gemini = %v", gemini)
	}
	if got := atomic.LoadInt32(&subs.requests); got != 1 {
		t.Fatalf("one enabled slot must make one request, got %d", got)
	}

	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":true}}}`)
	data = subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))
	if anthropic := data["anthropic"].(map[string]any); anthropic["ok"] != true {
		t.Fatalf("agents fallback = %v", data)
	}
	if codex := data["codex"].(map[string]any); codex["error"] != "disabled" {
		t.Fatalf("codex fallback = %v", codex)
	}
}

func TestTokensSubscriptionsFailClosedOnMalformedSettings(t *testing.T) {
	env, subs := newSubsHTTPEnv(t, defaultSubsRespond)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":true},"subscriptions":{"claude":"yes"}}}`)
	data := subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))
	for _, name := range []string{"anthropic", "codex", "opencode", "gemini"} {
		entry := data[name].(map[string]any)
		if entry["ok"] != false || entry["error"] != "disabled" {
			t.Fatalf("%s = %v", name, entry)
		}
	}
	if got := atomic.LoadInt32(&subs.requests); got != 0 {
		t.Fatalf("fail-closed settings made %d requests", got)
	}
}

func TestTokensSubscriptionsRateLimitStaleFallback(t *testing.T) {
	var calls int32
	env, _ := newSubsHTTPEnv(t, func(t *testing.T, path string) (int, string, map[string]string) {
		if atomic.AddInt32(&calls, 1) == 1 {
			return 200, `{"five_hour":{"utilization":10}}`, nil
		}
		return 429, ``, map[string]string{"Retry-After": "60"}
	})
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":true}}}`)

	first := subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))["anthropic"].(map[string]any)
	if first["ok"] != true || first["stale"] != nil {
		t.Fatalf("first = %v", first)
	}
	second := subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))["anthropic"].(map[string]any)
	if second["ok"] != true || second["stale"] != true {
		t.Fatalf("second = %v", second)
	}
}

func TestTokensSubscriptionsPayloadShape(t *testing.T) {
	env, _ := newSubsHTTPEnv(t, defaultSubsRespond)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":true,"codex":true,"opencode":true,"agy":true}}}`)
	rec := env.do(t, "GET", "/api/tokens/subscriptions", "", nil)
	payload := subsPayload(t, decodeBody(t, rec))
	for _, name := range []string{"anthropic", "codex", "gemini"} {
		usage := payload[name].(map[string]any)["data"].(map[string]any)
		if _, hasMonthly := usage["monthly"]; hasMonthly {
			t.Fatalf("%s must omit monthly: %v", name, usage)
		}
	}
	opencodeUsage := payload["opencode"].(map[string]any)["data"].(map[string]any)
	if _, hasMonthly := opencodeUsage["monthly"]; !hasMonthly {
		t.Fatalf("opencode must carry monthly: %v", opencodeUsage)
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "tok-opencode") || strings.Contains(string(raw), "Bearer") {
		t.Fatalf("token leaked: %s", raw)
	}
}

func TestSettingsSubscriptionsRoundTripMeterOnAgentOff(t *testing.T) {
	env, subs := newSubsHTTPEnv(t, defaultSubsRespond)
	body := decodeBody(t, env.do(t, "PUT", "/api/settings",
		`{"integrations":{"agents":{"claude":false,"codex":false,"opencode":false,"agy":false},"subscriptions":{"opencodeGo":true}}}`, nil))
	if body["ok"] != true {
		t.Fatalf("PUT = %v", body)
	}
	settingsBody := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	integrations := settingsBody["data"].(map[string]any)["integrations"].(map[string]any)
	subsData, ok := integrations["subscriptions"].(map[string]any)
	if !ok || subsData["opencodeGo"] != true {
		t.Fatalf("persisted subscriptions = %v", integrations["subscriptions"])
	}
	data := subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))
	if opencode := data["opencode"].(map[string]any); opencode["ok"] != true {
		t.Fatalf("opencode must collect with its agent off: %v", opencode)
	}
	for _, name := range []string{"anthropic", "codex", "gemini"} {
		if entry := data[name].(map[string]any); entry["error"] != "disabled" {
			t.Fatalf("%s = %v", name, entry)
		}
	}
	if got := atomic.LoadInt32(&subs.requests); got != 1 {
		t.Fatalf("upstream requests = %d", got)
	}
}

func TestSettingsSubscriptionsRoundTripMeterOffAgentOn(t *testing.T) {
	env, subs := newSubsHTTPEnv(t, defaultSubsRespond)
	body := decodeBody(t, env.do(t, "PUT", "/api/settings",
		`{"integrations":{"agents":{"claude":true,"codex":false,"opencode":false,"agy":false},"subscriptions":{"claude":false}}}`, nil))
	if body["ok"] != true {
		t.Fatalf("PUT = %v", body)
	}
	settingsBody := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	integrations := settingsBody["data"].(map[string]any)["integrations"].(map[string]any)
	subsData, ok := integrations["subscriptions"].(map[string]any)
	if !ok || subsData["claude"] != false {
		t.Fatalf("persisted subscriptions = %v", integrations["subscriptions"])
	}
	data := subsPayload(t, decodeBody(t, env.do(t, "GET", "/api/tokens/subscriptions", "", nil)))
	if anthropic := data["anthropic"].(map[string]any); anthropic["error"] != "disabled" {
		t.Fatalf("anthropic must stay disabled: %v", anthropic)
	}
	if got := atomic.LoadInt32(&subs.requests); got != 0 {
		t.Fatalf("a disabled meter made %d upstream requests", got)
	}
}

func TestMissionPrsCache(t *testing.T) {
	rootA := filepath.Join(t.TempDir(), "reposA")
	rootB := filepath.Join(t.TempDir(), "reposB")
	writeProjectStatus(t, rootA, "alpha")
	writeProjectStatus(t, rootB, "beta")

	var mu sync.Mutex
	var prListCalls int
	var cancelNext func()
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		mu.Lock()
		fn := cancelNext
		cancelNext = nil
		mu.Unlock()
		if fn != nil {
			fn()
			return host.CommandResult{}, context.Canceled
		}
		switch {
		case cmd.Name == "git":
			return host.CommandResult{Stdout: "git@github.com:o/r.git"}, nil
		case hasArg(cmd.Args, "api"):
			return host.CommandResult{Stdout: "viewer\n"}, nil
		default:
			mu.Lock()
			prListCalls++
			mu.Unlock()
			return host.CommandResult{Stdout: onePrJSON}, nil
		}
	}}
	getPrCalls := func() int {
		mu.Lock()
		defer mu.Unlock()
		return prListCalls
	}

	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":true}}`, rootA))

	// 1. Cold call populates mine cache.
	body := decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	if body["ok"] != true || len(body["data"].(map[string]any)) != 1 {
		t.Fatalf("cold mine = %v", body)
	}
	if got := getPrCalls(); got != 1 {
		t.Fatalf("cold mine prListCalls = %d, want 1", got)
	}

	// 2. Repeat within 60s hits cache.
	env.now = env.now.Add(59 * time.Second)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	if body["ok"] != true {
		t.Fatalf("warm mine = %v", body)
	}
	if got := getPrCalls(); got != 1 {
		t.Fatalf("warm mine prListCalls = %d, want 1", got)
	}

	// 3. scope=all uses a distinct key and misses.
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs?scope=all", "", nil))
	if body["ok"] != true {
		t.Fatalf("cold all = %v", body)
	}
	if got := getPrCalls(); got != 2 {
		t.Fatalf("cold all prListCalls = %d, want 2", got)
	}

	// 4. Disabling GitHub takes effect immediately before cache lookup.
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":false}}`, rootA))
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	if body["ok"] != true || len(body["data"].(map[string]any)) != 0 {
		t.Fatalf("github off = %v", body)
	}
	if got := getPrCalls(); got != 2 {
		t.Fatalf("github off must not invoke gh: %d", got)
	}

	// 5. Re-enabling GitHub and expiring past 60s recomputes.
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":true}}`, rootA))
	env.now = env.now.Add(2 * time.Second)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs", "", nil))
	if body["ok"] != true {
		t.Fatalf("expired mine = %v", body)
	}
	if got := getPrCalls(); got != 3 {
		t.Fatalf("expired mine prListCalls = %d, want 3", got)
	}

	// 6. Changing reposRoot misses immediately.
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"github":true}}`, rootB))
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs?scope=all", "", nil))
	if body["ok"] != true {
		t.Fatalf("rootB = %v", body)
	}
	if _, hasBeta := body["data"].(map[string]any)["beta"]; !hasBeta {
		t.Fatalf("rootB data = %v", body)
	}
	if got := getPrCalls(); got != 4 {
		t.Fatalf("rootB prListCalls = %d, want 4", got)
	}

	// 7. Adding a project under unchanged reposRoot misses once projectsCache refreshes.
	writeProjectStatus(t, rootB, "gamma")
	env.srv.projectsCache.Clear()
	body = decodeBody(t, env.do(t, "GET", "/api/mission/prs?scope=all", "", nil))
	if body["ok"] != true {
		t.Fatalf("rootB+gamma = %v", body)
	}
	data := body["data"].(map[string]any)
	if _, hasGamma := data["gamma"]; !hasGamma {
		t.Fatalf("missing gamma after project-set change: %v", data)
	}
	if got := getPrCalls(); got != 6 {
		t.Fatalf("rootB+gamma prListCalls = %d, want 6 (2 projects)", got)
	}

	// 8. Cancelled compute inside GetOrCompute is never cached.
	env.now = env.now.Add(61 * time.Second)
	reqCtx, cancel := context.WithCancel(context.Background())
	mu.Lock()
	cancelNext = cancel
	mu.Unlock()
	req := request("GET", "/api/mission/prs?scope=all", "").WithContext(reqCtx)
	rec := httptest.NewRecorder()
	env.srv.Handler().ServeHTTP(rec, req)
	cancelledBody := decodeBody(t, rec)
	if cancelledBody["ok"] != false {
		t.Fatalf("cancelled prs response = %v, want ok:false", cancelledBody)
	}
	callsAfterCancel := getPrCalls()

	// Immediate retry with live context must recompute and succeed.
	retryBody := decodeBody(t, env.do(t, "GET", "/api/mission/prs?scope=all", "", nil))
	if retryBody["ok"] != true || len(retryBody["data"].(map[string]any)) != 2 {
		t.Fatalf("retry after cancel = %v", retryBody)
	}
	if getPrCalls() <= callsAfterCancel {
		t.Fatalf("cancelled prs computation was cached: calls stayed at %d", callsAfterCancel)
	}
}
