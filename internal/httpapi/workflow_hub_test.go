package httpapi

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

type hubRunner struct {
	sessionSnapshot string
	tmuxSessions    string
	failListPanes   bool
}

func (r *hubRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	if cmd.Name != "tmux" {
		return host.CommandResult{}, nil
	}
	if len(cmd.Args) > 0 && cmd.Args[0] == "list-panes" {
		if r.failListPanes {
			return host.CommandResult{Stderr: "boom"}, errors.New("tmux failed")
		}
		if r.sessionSnapshot != "" {
			return host.CommandResult{Stdout: r.sessionSnapshot}, nil
		}
		return host.CommandResult{Stdout: "%1\t100\t200\t789\t0\tclaude\tsess\ttitle\n"}, nil
	}
	if len(cmd.Args) > 0 && cmd.Args[0] == "ls" {
		return host.CommandResult{Stdout: r.tmuxSessions}, nil
	}
	return host.CommandResult{}, nil
}

func TestMissionHubSourceIsolation(t *testing.T) {
	runner := &hubRunner{failListPanes: true}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return false }
	})
	ensureReposRoot(t, env)
	data := dataOf(t, env.do(t, "GET", "/api/mission/hub", "", nil))
	if data["tmuxSource"] != "failed" || data["codexSource"] != "absent" {
		t.Fatalf("unexpected sources %v", data)
	}
	if _, ok := data["byProject"].(map[string]any); !ok {
		t.Fatalf("byProject missing")
	}
}

func TestMissionHubCodexFailedAndTruncated(t *testing.T) {
	runner := &hubRunner{}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return true }
		opts.WorkflowCodexPresent = func() bool { return true }
		opts.WorkflowCodexSnapshot = func(context.Context) (*core.CodexSnapshot, error) {
			return nil, errors.New("down")
		}
	})
	ensureReposRoot(t, env)
	data := dataOf(t, env.do(t, "GET", "/api/mission/hub", "", nil))
	if data["codexSource"] != "failed" || data["tmuxSource"] != "ok" {
		t.Fatalf("unexpected sources %v", data)
	}
	env2 := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return true }
		opts.WorkflowCodexPresent = func() bool { return true }
		opts.WorkflowCodexSnapshot = func(context.Context) (*core.CodexSnapshot, error) {
			return &core.CodexSnapshot{Ok: true, Truncated: true}, nil
		}
	})
	ensureReposRoot(t, env2)
	data2 := dataOf(t, env2.do(t, "GET", "/api/mission/hub", "", nil))
	if data2["codexSource"] != "truncated" {
		t.Fatalf("unexpected codex source %v", data2)
	}
}

func ensureReposRoot(t *testing.T, env *testEnv) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(env.userHome, "repos"), 0o755); err != nil {
		t.Fatal(err)
	}
}

func writeTTYDSettings(t *testing.T, jaxosHome string) {
	t.Helper()
	writeSettingsFile(t, jaxosHome, `{"integrations":{"ttyd":true}}`)
}

func seedAccessPane(t *testing.T, env *testEnv) string {
	t.Helper()
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	_, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "proj", Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "claude-userprompt", Pane: strPtr("%1"), TmuxIncarnation: strPtr("10:20"),
		HarnessSession: &session, Payload: map[string]any{},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}
	return session
}

func accessRunner(sessionName string) *hubRunner {
	return &hubRunner{
		sessionSnapshot: fmt.Sprintf("%%1\t$1\t@1\t10\t20\t0\t1\t1\t%s\tclaude\ttitle\n", sessionName),
	}
}

func TestTmuxTargetCardAndTmux(t *testing.T) {
	runner := accessRunner("agent")
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.LookupEnv = func(key string) (string, bool) {
			switch key {
			case "TTYD_RO_URL":
				return "http://127.0.0.1:7681", true
			case "TTYD_RW_URL":
				return "http://127.0.0.1:7682", true
			}
			return "", false
		}
	})
	writeTTYDSettings(t, env.jaxosHome)
	session := seedAccessPane(t, env)
	target := "/api/tmux/target?kind=card&project=proj&harnessSession=" + session + "&pane=%251&incarnation=10:20"
	data := dataOf(t, env.do(t, "GET", target, "", nil))
	if data["runtime"] != "claude" || data["sessionName"] != "agent" || data["roUrl"] == "" {
		t.Fatalf("unexpected resolved %v", data)
	}
	renamed := "/api/tmux/target?kind=tmux&session=old-name&expectedTarget=%241%3A%401.%251&expectedIncarnation=10:20"
	data = dataOf(t, env.do(t, "GET", renamed, "", nil))
	if data["sessionName"] != "agent" {
		t.Fatalf("rename survival failed %v", data)
	}
	body := decodeBody(t, env.do(t, "GET", "/api/tmux/target?kind=bogus", "", nil))
	if body["ok"] != false || body["code"] != "invalid-selector" {
		t.Fatalf("invalid selector %v", body)
	}
}

func TestTmuxTakeControlExactAndLegacy(t *testing.T) {
	runner := accessRunner("agent")
	runner.tmuxSessions = "agent\x1f1700000000\x1f0\x1f1\x1f/tmp\n"
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.LookupEnv = func(key string) (string, bool) {
			if key == "TTYD_RO_URL" || key == "TTYD_RW_URL" {
				return "http://127.0.0.1:7681", true
			}
			return "", false
		}
	})
	ensureReposRoot(t, env)
	writeTTYDSettings(t, env.jaxosHome)
	session := seedAccessPane(t, env)
	exact := fmt.Sprintf(`{"selector":{"kind":"card","project":"proj","harnessSession":%q,"pane":"%%1","incarnation":"10:20"},"expected":{"target":"$1:@1.%%1","incarnation":"10:20"}}`, session)
	data := dataOf(t, env.do(t, "POST", "/api/tmux/take-control", exact, nil))
	if data["rwUrl"] == "" {
		t.Fatalf("missing rwUrl %v", data)
	}
	if got := scanHTTP(t, env, "SELECT COUNT(*) FROM mutations WHERE kind = 'take-control'"); got != int64(1) {
		t.Fatalf("take-control mutations = %v", got)
	}
	legacy := decodeBody(t, env.do(t, "POST", "/api/tmux/take-control", `{"session":"agent"}`, nil))
	if legacy["ok"] != true {
		t.Fatalf("legacy take-control = %v", legacy)
	}
	missing := decodeBody(t, env.do(t, "POST", "/api/tmux/take-control", `{"session":"nope"}`, nil))
	if missing["error"] != "session not found" {
		t.Fatalf("missing session = %v", missing)
	}
	mixed := decodeBody(t, env.do(t, "POST", "/api/tmux/take-control", `{"selector":{"kind":"tmux","session":"agent"},"expected":{"target":"$1:@1.%1","incarnation":"10:20"},"session":"x"}`, nil))
	if mixed["error"] != "invalid payload" {
		t.Fatalf("mixed shape = %v", mixed)
	}
}

func insertHTTPRun(t *testing.T, env *testEnv, runID string, finished bool) {
	t.Helper()
	start := core.IngressEvent{
		RunID: strPtr(runID), Project: "proj", Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"phase": "wave2c", "target": "feat/x", "kind": "build"},
	}
	if _, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), start, true, true, env.now); err != nil {
		t.Fatal(err)
	}
	if !finished {
		return
	}
	finish := core.IngressEvent{
		RunID: strPtr(runID), Project: "proj", Role: "builder", Type: "run-finished",
		Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"phase": "wave2c", "contract_status": "ok", "result": "success"},
	}
	if _, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), finish, true, true, env.now); err != nil {
		t.Fatal(err)
	}
}

func TestExecutionsRoute(t *testing.T) {
	env := newTestEnv(t, nil)
	insertHTTPRun(t, env, "111111111111", true)
	insertHTTPRun(t, env, "222222222222", false)
	data := dataOf(t, env.do(t, "GET", "/api/executions?project=proj", "", nil))
	if len(jsonRows(t, data)) != 2 {
		t.Fatalf("unexpected rows %v", data)
	}
	body := decodeBody(t, env.do(t, "GET", "/api/executions?kind=nope", "", nil))
	if body["ok"] != false || body["error"] != "invalid kind" {
		t.Fatalf("invalid kind %v", body)
	}
	body = decodeBody(t, env.do(t, "GET", "/api/executions?cursor=!!!", "", nil))
	if body["error"] != "invalid cursor" {
		t.Fatalf("invalid cursor %v", body)
	}
}

func TestExecutionsInspectionRoute(t *testing.T) {
	root := t.TempDir()
	project := filepath.Join(root, "proj")
	runID := "111111111111"
	writeHTTPFile(t, filepath.Join(project, ".jax-os", "status.md"), "---\nproject: proj\nstage: build\n---\n")
	writeHTTPFile(t, filepath.Join(project, ".local", "runs", runID, "manifest.json"),
		`{"run_id":"111111111111","project":"proj","repo":"`+project+`","kind":"build","role":"builder","branch":"feat/x"}`)
	writeHTTPFile(t, filepath.Join(project, ".local", "reports", runID+".md"), "report")
	env := newTestEnv(t, nil)
	writeSettingsFile(t, env.jaxosHome, `{"reposRoot":"`+root+`"}`)
	insertHTTPRun(t, env, runID, false)
	body := decodeBody(t, env.do(t, "GET", "/api/executions/inspection?r=proj%7C"+runID+"%7C", "", nil))
	rows, ok := body["data"].([]any)
	if body["ok"] != true || !ok || len(rows) != 1 {
		t.Fatalf("unexpected inspection rows %v", body)
	}
	row := rows[0].(map[string]any)
	if row["artifactsChecked"] != true || row["report"] == nil {
		t.Fatalf("unexpected inspection row %v", row)
	}
	body = decodeBody(t, env.do(t, "GET", "/api/executions/inspection?r=bad", "", nil))
	if body["error"] != "invalid selector" {
		t.Fatalf("invalid selector %v", body)
	}
	tooMany := "/api/executions/inspection?"
	for i := 0; i < 21; i++ {
		tooMany += "r=proj%7C" + runID + "%7C&"
	}
	body = decodeBody(t, env.do(t, "GET", tooMany, "", nil))
	if body["error"] != "too many selectors" {
		t.Fatalf("too many selectors %v", body)
	}
	huge := "/api/executions/inspection?r=" + strings.Repeat("a", 9000)
	body = decodeBody(t, env.do(t, "GET", huge, "", nil))
	if body["error"] != "request too large" {
		t.Fatalf("request too large %v", body)
	}
}

func writeHTTPFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestHubCacheCoalescesLiveSources(t *testing.T) {
	var calls int
	runner := &hubRunner{}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) {
			calls++
			return []host.LivePane{}, nil
		}
	})
	ensureReposRoot(t, env)
	rec1 := env.do(t, "GET", "/api/mission/hub", "", nil)
	rec2 := env.do(t, "GET", "/api/mission/hub", "", nil)
	if rec1.Code != 200 || rec2.Code != 200 {
		t.Fatalf("unexpected status")
	}
	if calls != 1 {
		t.Fatalf("expected one coalesced tmux call, got %d", calls)
	}
}

// A second request inside the TTL is served the first one's projection: the
// event log is not re-read, so N polling clients cost one computation.
func TestHubDataIsSharedAcrossRequests(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = &hubRunner{}
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) { return []host.LivePane{}, nil }
	})
	ensureReposRoot(t, env)
	rec1 := env.do(t, "GET", "/api/mission/hub", "", nil)
	seedAccessPane(t, env)
	rec2 := env.do(t, "GET", "/api/mission/hub", "", nil)
	if rec1.Code != 200 || rec2.Code != 200 {
		t.Fatalf("status = %d, %d", rec1.Code, rec2.Code)
	}
	if rec1.Body.String() != rec2.Body.String() {
		t.Fatal("second request recomputed the hub instead of sharing the first result")
	}
	env.srv.hubDataCache.Invalidate("hub")
	rec3 := env.do(t, "GET", "/api/mission/hub", "", nil)
	if rec3.Body.String() == rec1.Body.String() {
		t.Fatal("seeded event never reached the hub: the test proves nothing")
	}
}

// The page refetches the hub right after a preference change; a shared result
// from before the change would flip the card back until the next poll.
func TestHubDataIsFreshAfterPreferenceWrite(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = &hubRunner{}
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) { return []host.LivePane{}, nil }
	})
	ensureReposRoot(t, env)
	before := env.do(t, "GET", "/api/mission/hub", "", nil).Body.String()
	env.do(t, "POST", "/api/mission/prefs", `{"project":"jax-os","pinned":true}`, nil)
	after := env.do(t, "GET", "/api/mission/hub", "", nil).Body.String()
	if strings.Contains(before, `"pinned":true`) {
		t.Fatalf("before body unexpectedly already pinned: %s", before)
	}
	if !strings.Contains(after, `"pinned":true`) {
		t.Fatalf("hub served a result from before the pin: %s", after)
	}
}

func TestHubLiveSourcesAreNotCachedForACanceledCaller(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = &hubRunner{}
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(ctx context.Context) ([]host.LivePane, error) { return nil, ctx.Err() }
	})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := env.srv.collectHubLive(ctx); err == nil {
		t.Fatal("a canceled caller produced a shareable degraded snapshot")
	}
}

type codexTmuxRunner struct {
	liveLine   string
	accessLine string
}

func (r *codexTmuxRunner) Run(_ context.Context, cmd host.Command) (host.CommandResult, error) {
	if cmd.Name == "tmux" && len(cmd.Args) >= 4 && cmd.Args[0] == "list-panes" {
		if strings.Contains(cmd.Args[3], "#{session_id}") {
			return host.CommandResult{Stdout: r.accessLine}, nil
		}
		return host.CommandResult{Stdout: r.liveLine}, nil
	}
	return host.CommandResult{}, nil
}

func TestCodexRawTmuxTitlesAcrossHubTargetAndTakeControl(t *testing.T) {
	threadID := "11111111-2222-3333-4444-555555555555"
	owner := "proj"
	title := "work | proj | " + threadID
	runner := &codexTmuxRunner{
		liveLine:   fmt.Sprintf("%%1\t10\t20\t789\t0\tcodex\tagent\t%s\n", title),
		accessLine: fmt.Sprintf("%%1\t$1\t@1\t10\t20\t0\t1\t1\tagent\tcodex\t%s\n", title),
	}
	snapshot := &core.CodexSnapshot{
		Ok: true, LoadedThreadIDs: []string{threadID},
		Threads: []core.CodexThread{{ThreadID: threadID, Owner: &owner, Source: "cli", Status: "active"}},
	}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return true }
		opts.WorkflowCodexPresent = func() bool { return true }
		opts.WorkflowCodexSnapshot = func(context.Context) (*core.CodexSnapshot, error) { return snapshot, nil }
		opts.LookupEnv = func(key string) (string, bool) {
			if key == "TTYD_RO_URL" {
				return "http://127.0.0.1:7681", true
			}
			if key == "TTYD_RW_URL" {
				return "http://127.0.0.1:7682", true
			}
			return "", false
		}
	})
	ensureReposRoot(t, env)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true,"agents":{"codex":true}}}`)
	_, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "proj", Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "codex-userprompt", HarnessSession: &threadID, Payload: map[string]any{},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}

	hubData := dataOf(t, env.do(t, "GET", "/api/mission/hub", "", nil))
	byProject := hubData["byProject"].(map[string]any)
	proj := byProject["proj"].(map[string]any)
	codexSessions := proj["codexSessions"].([]any)
	if len(codexSessions) != 1 {
		t.Fatalf("expected 1 codex session, got %v", codexSessions)
	}
	terminal, ok := codexSessions[0].(map[string]any)["terminal"].(map[string]any)
	if !ok || terminal["pane"] != "%1" || terminal["tmuxIncarnation"] != "10:20" {
		t.Fatalf("expected hub Codex terminal binding, got %v", codexSessions[0])
	}

	targetURL := "/api/tmux/target?kind=card&project=proj&harnessSession=" + threadID + "&pane=%251&incarnation=10:20"
	targetData := dataOf(t, env.do(t, "GET", targetURL, "", nil))
	if targetData["runtime"] != "codex" || targetData["sessionName"] != "agent" || targetData["roUrl"] == "" {
		t.Fatalf("unexpected codex target response: %v", targetData)
	}

	takeBody := fmt.Sprintf(`{"selector":{"kind":"card","project":"proj","harnessSession":%q,"pane":"%%1","incarnation":"10:20"},"expected":{"target":"$1:@1.%%1","incarnation":"10:20"}}`, threadID)
	takeData := dataOf(t, env.do(t, "POST", "/api/tmux/take-control", takeBody, nil))
	if takeData["runtime"] != "codex" || takeData["rwUrl"] == "" {
		t.Fatalf("unexpected codex take-control response: %v", takeData)
	}
}

func TestCodexHubRefresh(t *testing.T) {
	threadA := "11111111-2222-3333-4444-555555555555"
	threadB := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	owner := "proj"
	titleA := "work | proj | " + threadA
	liveA := fmt.Sprintf("%%1\t10\t20\t789\t0\tcodex\tagent\t%s\n", titleA)
	accessA := fmt.Sprintf("%%1\t$1\t@1\t10\t20\t0\t1\t1\tagent\tcodex\t%s\n", titleA)
	liveShell := "%1\t10\t20\t789\t0\tbash\tagent\tshell\n"
	accessShell := "%1\t$1\t@1\t10\t20\t0\t1\t1\tagent\tbash\tshell\n"

	runner := &codexTmuxRunner{}
	snapshot := &core.CodexSnapshot{
		Ok: true, LoadedThreadIDs: []string{threadA},
		Threads: []core.CodexThread{{ThreadID: threadA, Owner: &owner, Source: "cli", Status: "idle"}},
	}
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = runner
		opts.WorkflowCodexEnabled = func() bool { return true }
		opts.WorkflowCodexPresent = func() bool { return true }
		opts.WorkflowCodexSnapshot = func(context.Context) (*core.CodexSnapshot, error) { return snapshot, nil }
		opts.LookupEnv = func(key string) (string, bool) {
			switch key {
			case "TTYD_RO_URL":
				return "http://127.0.0.1:7681", true
			case "TTYD_RW_URL":
				return "http://127.0.0.1:7682", true
			}
			return "", false
		}
	})
	ensureReposRoot(t, env)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true,"agents":{"codex":true}}}`)
	writeHTTPFile(t, filepath.Join(env.userHome, "repos", "proj", ".jax-os", "status.md"),
		"---\nproject: proj\nstage: build\nupdated: 2026-12-03T10:00:00Z\n---\n")
	refresh := func() map[string]any {
		env.srv.hubLiveCache.Invalidate("hub")
		env.srv.hubDataCache.Invalidate("hub")
		return dataOf(t, env.do(t, "GET", "/api/mission/hub", "", nil))
	}
	projectView := func(hubData map[string]any) (map[string]any, bool) {
		byProject, _ := hubData["byProject"].(map[string]any)
		project, ok := byProject["proj"].(map[string]any)
		return project, ok
	}
	codexSessionsOf := func(project map[string]any) []any {
		sessions, _ := project["codexSessions"].([]any)
		return sessions
	}
	seatIDsOf := func(project map[string]any) []string {
		ids := make([]string, 0)
		split, _ := project["split"].(map[string]any)
		if split == nil {
			return ids
		}
		seats, _ := split["seats"].([]any)
		for _, item := range seats {
			seat, _ := item.(map[string]any)
			if id, ok := seat["sessionId"].(string); ok {
				ids = append(ids, id)
			}
		}
		return ids
	}
	zeroHeartbeat := func(value any) bool {
		heartbeat, ok := value.([]any)
		if !ok || len(heartbeat) != 60 {
			return false
		}
		for _, item := range heartbeat {
			if item != float64(0) {
				return false
			}
		}
		return true
	}

	runner.liveLine = liveA
	runner.accessLine = accessA
	hubData := refresh()
	project, ok := projectView(hubData)
	if !ok {
		t.Fatalf("verified pre-event project missing: %v", hubData)
	}
	sessions := codexSessionsOf(project)
	if len(sessions) != 1 {
		t.Fatalf("pre-event sessions = %v", sessions)
	}
	first := sessions[0].(map[string]any)
	terminal, _ := first["terminal"].(map[string]any)
	if first["threadId"] != threadA || first["preEvent"] != true || terminal == nil || terminal["pane"] != "%1" ||
		first["lastEventTs"] != nil || first["capsule"] != nil || first["pendingAttention"] != false {
		t.Fatalf("unexpected pre-event session: %v", first)
	}
	if ids := seatIDsOf(project); len(ids) != 1 || ids[0] != threadA {
		t.Fatalf("pre-event seats = %v", ids)
	}
	split, _ := project["split"].(map[string]any)
	seats, _ := split["seats"].([]any)
	activity := seats[0].(map[string]any)["activity"].(map[string]any)
	if !zeroHeartbeat(activity["heartbeat"]) || len(activity["timeline"].([]any)) != 0 || len(activity["activeRuns"].([]any)) != 0 {
		t.Fatalf("pre-event activity not empty: %v", activity)
	}
	if !zeroHeartbeat(project["heartbeat"]) || len(project["timeline"].([]any)) != 0 || project["newestEventTs"] != nil {
		t.Fatalf("pre-event project history appeared: %v", project)
	}
	targetURL := "/api/tmux/target?kind=card&project=proj&harnessSession=" + threadA + "&pane=%251&incarnation=10:20"
	refused := decodeBody(t, env.do(t, "GET", targetURL, "", nil))
	if refused["ok"] != false || refused["code"] != "unavailable" {
		t.Fatalf("pre-event target not refused: %v", refused)
	}

	snapshot = &core.CodexSnapshot{Ok: false, Error: "down"}
	failedHub := refresh()
	if failedProject, ok := projectView(failedHub); ok {
		if sessions := codexSessionsOf(failedProject); len(sessions) != 0 {
			t.Fatalf("source failure leaked pre-event rows: %v", sessions)
		}
	}
	snapshot = &core.CodexSnapshot{
		Ok: true, LoadedThreadIDs: []string{threadA},
		Threads: []core.CodexThread{{ThreadID: threadA, Owner: &owner, Source: "cli", Status: "idle"}},
	}
	recovered := refresh()
	recoveredProject, ok := projectView(recovered)
	if !ok || len(codexSessionsOf(recoveredProject)) != 1 {
		t.Fatalf("pre-event row did not recover: %v", recovered)
	}

	_, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "proj", Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "codex-userprompt", HarnessSession: &threadA, Payload: map[string]any{},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}
	afterPrompt := refresh()
	project, ok = projectView(afterPrompt)
	if !ok {
		t.Fatalf("project missing after first prompt")
	}
	sessions = codexSessionsOf(project)
	if len(sessions) != 1 || sessions[0].(map[string]any)["threadId"] != threadA || sessions[0].(map[string]any)["preEvent"] == true {
		t.Fatalf("first prompt sessions = %v", sessions)
	}
	if _, hasTerminal := sessions[0].(map[string]any)["terminal"].(map[string]any); !hasTerminal {
		t.Fatalf("first prompt lost terminal: %v", sessions[0])
	}
	targetData := dataOf(t, env.do(t, "GET", targetURL, "", nil))
	if targetData["runtime"] != "codex" || targetData["sessionName"] != "agent" || targetData["roUrl"] == "" {
		t.Fatalf("target after first prompt = %v", targetData)
	}

	_, err = db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "proj", Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "codex-userprompt", HarnessSession: &threadB, Payload: map[string]any{},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}
	snapshot = &core.CodexSnapshot{
		Ok: true, LoadedThreadIDs: []string{threadA, threadB},
		Threads: []core.CodexThread{
			{ThreadID: threadA, Owner: &owner, Source: "cli", Status: "idle"},
			{ThreadID: threadB, Owner: &owner, Source: "cli", Status: "active"},
		},
	}
	runner.liveLine = liveShell
	runner.accessLine = accessShell
	for attempt := 0; attempt < 2; attempt++ {
		exited := refresh()
		project, ok = projectView(exited)
		if !ok {
			t.Fatalf("project missing after A exit (attempt %d)", attempt)
		}
		sessions = codexSessionsOf(project)
		if len(sessions) != 1 || sessions[0].(map[string]any)["threadId"] != threadB {
			t.Fatalf("A not hidden after exit (attempt %d): %v", attempt, sessions)
		}
		if ids := seatIDsOf(project); len(ids) != 1 || ids[0] != threadB {
			t.Fatalf("A seat not hidden after exit (attempt %d): %v", attempt, ids)
		}
	}
	runner.liveLine = ""
	runner.accessLine = ""
	removed := refresh()
	project, ok = projectView(removed)
	if !ok {
		t.Fatalf("project missing after pane removal")
	}
	sessions = codexSessionsOf(project)
	if len(sessions) != 1 || sessions[0].(map[string]any)["threadId"] != threadB {
		t.Fatalf("A still visible after pane removal: %v", sessions)
	}
}
