package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

type hostRunnerCall struct {
	Name string
	Args []string
}

type hostFakeRunner struct {
	mu      sync.Mutex
	calls   []hostRunnerCall
	respond func(cmd host.Command) (host.CommandResult, error)
}

func (f *hostFakeRunner) Run(_ context.Context, cmd host.Command) (host.CommandResult, error) {
	f.mu.Lock()
	f.calls = append(f.calls, hostRunnerCall{Name: cmd.Name, Args: append([]string(nil), cmd.Args...)})
	f.mu.Unlock()
	if f.respond == nil {
		return host.CommandResult{}, nil
	}
	return f.respond(cmd)
}

func writeProjectStatus(t *testing.T, root, name string) {
	t.Helper()
	dir := filepath.Join(root, name, ".jax-os")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	content := "---\nproject: " + name + "\nstage: build\nupdated: 2026-12-03T10:00:00Z\n---\n"
	if err := os.WriteFile(filepath.Join(dir, "status.md"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestMissionProjectsDynamicRoots(t *testing.T) {
	env := newTestEnv(t, nil)
	rootA := filepath.Join(env.userHome, "reposA")
	rootB := filepath.Join(env.userHome, "reposB")
	writeProjectStatus(t, rootA, "alpha")
	writeProjectStatus(t, rootB, "beta")
	writeSettingsFile(t, env.jaxosHome, `{"reposRoot":"`+rootA+`"}`)

	body := decodeBody(t, env.do(t, "GET", "/api/mission/projects", "", nil))
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	data := body["data"].(map[string]any)
	if data["reposRoot"] != rootA || len(data["projects"].([]any)) != 1 {
		t.Fatalf("data = %v", data)
	}
	if data["projects"].([]any)[0].(map[string]any)["dir"] != "alpha" {
		t.Fatalf("projects = %v", data["projects"])
	}

	writeSettingsFile(t, env.jaxosHome, `{"reposRoot":"`+rootB+`"}`)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/projects", "", nil))
	data = body["data"].(map[string]any)
	if data["reposRoot"] != rootB || data["projects"].([]any)[0].(map[string]any)["dir"] != "beta" {
		t.Fatalf("dynamic root = %v", data)
	}
}

func TestMissionAgentsNoServerAndJoin(t *testing.T) {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{Stderr: "no server running on /tmp/tmux"}, errors.New("exit 1")
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	body := decodeBody(t, env.do(t, "GET", "/api/mission/agents", "", nil))
	if body["ok"] != true || len(body["data"].([]any)) != 0 {
		t.Fatalf("agents = %v", body)
	}

	root := filepath.Join(env.userHome, "repos")
	writeProjectStatus(t, root, "demo")
	dir := filepath.Join(root, "demo", ".jax-os")
	content := "---\nproject: Demo\nstage: build\nbuilder: claude\ntmux: demo-build\nupdated: 2026-12-03T10:00:00Z\n---\n"
	if err := os.WriteFile(filepath.Join(dir, "status.md"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	runner.respond = func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{Stdout: "demo-build\x1f1700000000\x1f1\x1f2\x1f/repos/demo\n"}, nil
	}
	body = decodeBody(t, env.do(t, "GET", "/api/mission/agents", "", nil))
	agents := body["data"].([]any)
	if len(agents) != 1 || agents[0].(map[string]any)["project"] != "Demo" || agents[0].(map[string]any)["builder"] != "claude" {
		t.Fatalf("agents = %v", agents)
	}
}

func TestMissionAlertsQuietNonDebian(t *testing.T) {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		switch cmd.Name {
		case "df":
			return host.CommandResult{Stdout: "Filesystem Blocks Used Avail Cap Mount\n"}, nil
		case "ps":
			return host.CommandResult{Stdout: "PID PPID STAT ELAPSED COMMAND\n"}, nil
		}
		return host.CommandResult{}, errors.New("unexpected")
	}}
	packages := host.NewPackageObserver(runner, func(string) (string, error) { return "", errors.New("missing") }, func() time.Time {
		return time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	})
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.PackageObserver = packages
	})
	body := decodeBody(t, env.do(t, "GET", "/api/mission/alerts", "", nil))
	if body["ok"] != true {
		t.Fatalf("alerts = %v", body)
	}
	for _, raw := range body["data"].([]any) {
		alert := raw.(map[string]any)
		if alert["kind"] == "source" && alert["source"] == "packages" {
			t.Fatalf("non-Debian package alert: %v", alert)
		}
	}
}

func TestTmuxPanesTailPerPaneNull(t *testing.T) {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		if cmd.Args[0] == "list-panes" {
			return host.CommandResult{Stdout: "%1\t1\t2\t3\t0\tbash\tsess\ttitle\n%2\t1\t2\t4\t0\tbash\tsess\ttitle\n"}, nil
		}
		if cmd.Args[3] == "%2" {
			return host.CommandResult{}, errors.New("capture failed")
		}
		return host.CommandResult{Stdout: strings.Repeat("😀", 101) + "\n"}, nil
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	body := decodeBody(t, env.do(t, "GET", "/api/tmux/panes-tail", "", nil))
	data := body["data"].([]any)
	if len(data) != 2 {
		t.Fatalf("data = %v", data)
	}
	if data[0].(map[string]any)["lines"].([]any)[0] != strings.Repeat("😀", 100) {
		t.Fatalf("line = %v", data[0])
	}
	if data[1].(map[string]any)["lines"] != nil {
		t.Fatalf("failed pane = %v", data[1])
	}
}

func postRelease(t *testing.T, env *testEnv, body string) map[string]any {
	t.Helper()
	return decodeBody(t, env.do(t, "POST", "/api/tmux/release-control", body, map[string]string{"Sec-Fetch-Site": "same-origin"}))
}

func latestReleaseMutation(t *testing.T, env *testEnv) db.MutationRow {
	t.Helper()
	page, err := db.QueryMutations(context.Background(), env.handle.Reader(), db.MutationQuery{Kind: "release-control", Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Rows) == 0 {
		t.Fatal("no release-control mutation rows")
	}
	return page.Rows[0]
}

func TestReleaseControlExactAndLegacyShapes(t *testing.T) {
	env := newTestEnv(t, nil)
	exactCard := `{"selector":{"kind":"card","project":"demo","harnessSession":null,"pane":"%1","incarnation":"1:2"},"expected":{"target":"$1:@2.%3","incarnation":"1:2"}}`
	body := postRelease(t, env, exactCard)
	if body["ok"] != true {
		t.Fatalf("exact card = %v", body)
	}
	row := latestReleaseMutation(t, env)
	if row.OK != nil || row.Error != nil {
		t.Fatalf("row = %+v", row)
	}
	payload := row.Payload.(map[string]any)
	if payload["session"] != "demo" || payload["selector"] != "card" || payload["project"] != "demo" ||
		payload["pane"] != "%1" || payload["incarnation"] != "1:2" || payload["harnessSession"] != nil ||
		payload["target"] != "$1:@2.%3" || payload["targetIncarnation"] != "1:2" || payload["targetPresent"] != "unverified" {
		t.Fatalf("payload = %v", payload)
	}

	exactTmux := `{"selector":{"kind":"tmux","session":"sess"},"expected":{"target":"$1:@2.%3","incarnation":"1:2"}}`
	if body := postRelease(t, env, exactTmux); body["ok"] != true {
		t.Fatalf("exact tmux = %v", body)
	}
	payload = latestReleaseMutation(t, env).Payload.(map[string]any)
	if payload["session"] != "sess" || payload["selector"] != "tmux" || payload["targetPresent"] != "unverified" {
		t.Fatalf("tmux payload = %v", payload)
	}
	if _, hasProject := payload["project"]; hasProject {
		t.Fatalf("tmux payload must omit card fields: %v", payload)
	}

	if body := postRelease(t, env, `{"session":"legacy-sess"}`); body["ok"] != true {
		t.Fatalf("legacy = %v", body)
	}
	payload = latestReleaseMutation(t, env).Payload.(map[string]any)
	if payload["session"] != "legacy-sess" {
		t.Fatalf("legacy payload = %v", payload)
	}
	if _, hasTarget := payload["targetPresent"]; hasTarget {
		t.Fatalf("legacy payload must omit targetPresent: %v", payload)
	}
	if _, hasSelector := payload["selector"]; hasSelector {
		t.Fatalf("legacy payload must omit selector: %v", payload)
	}
}

func TestReleaseControlRejections(t *testing.T) {
	env := newTestEnv(t, nil)
	cases := []string{
		`{"selector":{"kind":"tmux","session":"sess"},"expected":{"target":"$1:@2.%3","incarnation":"1:2"},"session":"mixed"}`,
		`{"expected":{"target":"$1:@2.%3","incarnation":"1:2"}}`,
		`{"selector":{"kind":"tmux","session":"sess"},"expected":{"target":"$1:@2.%3","incarnation":"1:2","extra":"x"}}`,
		`{"selector":{"kind":"card","project":"demo","pane":"%1","incarnation":"bad"},"expected":{"target":"$1:@2.%3","incarnation":"1:2"}}`,
		`{"session":""}`,
		`{"session":123}`,
	}
	for _, body := range cases {
		decoded := postRelease(t, env, body)
		if decoded["ok"] != false || decoded["error"] != "invalid payload" {
			t.Fatalf("body %s = %v", body, decoded)
		}
	}
	crossSite := decodeBody(t, env.do(t, "POST", "/api/tmux/release-control",
		`{"session":"legacy-sess"}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if crossSite["ok"] != false || crossSite["error"] != "cross-site request blocked" {
		t.Fatalf("csrf = %v", crossSite)
	}
	if body := postRelease(t, env, `{"session":"ok-sess"}`); body["ok"] != true {
		t.Fatalf("session string must be accepted: %v", body)
	}
}

func TestMissionWorktreesRoute(t *testing.T) {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{Stdout: "worktree /repos/demo\nbranch refs/heads/main\n"}, nil
	}}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.Now = func() time.Time { return time.Date(2026, 12, 10, 0, 0, 0, 0, time.UTC) }
	})
	root := filepath.Join(env.userHome, "repos")
	writeProjectStatus(t, root, "demo")
	body := decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if body["ok"] != true {
		t.Fatalf("worktrees = %v", body)
	}
	result := body["data"].(map[string]any)["demo"].(map[string]any)
	if result["ok"] != true || result["count"].(float64) != 0 || result["sessions"] == nil {
		t.Fatalf("result = %v", result)
	}
	if !strings.Contains(string(mustJSON(t, result)), `"sessions":[]`) {
		t.Fatalf("wire = %v", result)
	}
}

func mustJSON(t *testing.T, value any) []byte {
	t.Helper()
	payload, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return payload
}

func TestHostRoutesErrorContracts(t *testing.T) {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		switch cmd.Name {
		case "tmux":
			return host.CommandResult{Stderr: "boom"}, errors.New("tmux failed")
		case "git":
			return host.CommandResult{}, host.ErrTimeout
		}
		return host.CommandResult{}, errors.New("unexpected")
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	root := filepath.Join(env.userHome, "repos")
	writeProjectStatus(t, root, "demo")

	for _, route := range []string{"/api/mission/agents", "/api/mission/activity", "/api/tmux/panes-tail"} {
		body := decodeBody(t, env.do(t, "GET", route, "", nil))
		if body["ok"] != false || body["error"] == nil {
			t.Fatalf("%s = %v", route, body)
		}
	}

	writeSettingsFile(t, env.jaxosHome, `{"reposRoot":"`+filepath.Join(env.userHome, "missing-root")+`"}`)
	body := decodeBody(t, env.do(t, "GET", "/api/mission/projects", "", nil))
	if body["ok"] != false || body["error"] == nil {
		t.Fatalf("projects = %v", body)
	}
}

func TestMissionWorktreesCache(t *testing.T) {
	var runs atomic.Int32
	var mu sync.Mutex
	var cancelNext func()
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		runs.Add(1)
		mu.Lock()
		fn := cancelNext
		cancelNext = nil
		mu.Unlock()
		if fn != nil {
			fn()
			return host.CommandResult{}, context.Canceled
		}
		return host.CommandResult{Stdout: "worktree /repos/demo\nbranch refs/heads/main\n"}, nil
	}}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
	})
	rootA := filepath.Join(env.userHome, "reposA")
	rootB := filepath.Join(env.userHome, "reposB")
	writeProjectStatus(t, rootA, "alpha")
	writeProjectStatus(t, rootB, "beta")
	writeSettingsFile(t, env.jaxosHome, `{"reposRoot":"`+rootA+`"}`)

	// 1. Cold call populates cache.
	body := decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if body["ok"] != true {
		t.Fatalf("cold = %v", body)
	}
	if got := runs.Load(); got != 1 {
		t.Fatalf("cold runs = %d, want 1", got)
	}

	// 2. Repeat within 30s hits cache.
	env.now = env.now.Add(29 * time.Second)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if body["ok"] != true {
		t.Fatalf("warm = %v", body)
	}
	if got := runs.Load(); got != 1 {
		t.Fatalf("warm runs = %d, want 1", got)
	}

	// 3. Past 30s TTL expires and recomputes.
	env.now = env.now.Add(2 * time.Second)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if body["ok"] != true {
		t.Fatalf("expired = %v", body)
	}
	if got := runs.Load(); got != 2 {
		t.Fatalf("expired runs = %d, want 2", got)
	}

	// 4. Changing reposRoot misses immediately (separate cache key).
	writeSettingsFile(t, env.jaxosHome, `{"reposRoot":"`+rootB+`"}`)
	body = decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if body["ok"] != true {
		t.Fatalf("rootB = %v", body)
	}
	if _, hasBeta := body["data"].(map[string]any)["beta"]; !hasBeta {
		t.Fatalf("rootB data = %v", body)
	}
	if got := runs.Load(); got != 3 {
		t.Fatalf("rootB runs = %d, want 3", got)
	}

	// 5. Adding a project under unchanged reposRoot misses once projectsCache refreshes.
	writeProjectStatus(t, rootB, "gamma")
	env.srv.projectsCache.Clear()
	body = decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if body["ok"] != true {
		t.Fatalf("rootB+gamma = %v", body)
	}
	data := body["data"].(map[string]any)
	if _, hasGamma := data["gamma"]; !hasGamma {
		t.Fatalf("missing gamma after project-set change: %v", data)
	}
	if got := runs.Load(); got != 5 {
		t.Fatalf("rootB+gamma runs = %d, want 5 (2 projects)", got)
	}

	// 6. Cancelled compute inside GetOrCompute is never cached.
	env.now = env.now.Add(31 * time.Second)
	reqCtx, cancel := context.WithCancel(context.Background())
	mu.Lock()
	cancelNext = cancel
	mu.Unlock()
	req := request("GET", "/api/mission/worktrees", "").WithContext(reqCtx)
	rec := httptest.NewRecorder()
	env.srv.Handler().ServeHTTP(rec, req)
	cancelledBody := decodeBody(t, rec)
	if cancelledBody["ok"] != false {
		t.Fatalf("cancelled response = %v, want ok:false", cancelledBody)
	}
	runsAfterCancel := runs.Load()

	// Immediate retry with live context must recompute (not hit cache) and succeed.
	retryBody := decodeBody(t, env.do(t, "GET", "/api/mission/worktrees", "", nil))
	if retryBody["ok"] != true {
		t.Fatalf("retry after cancel = %v", retryBody)
	}
	if runs.Load() <= runsAfterCancel {
		t.Fatalf("cancelled computation was cached: runs stayed at %d", runsAfterCancel)
	}
}
