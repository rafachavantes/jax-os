package main

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/workers"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func fakeLookup(values map[string]string) func(string) (string, bool) {
	return func(key string) (string, bool) {
		value, ok := values[key]
		return value, ok
	}
}

func TestParseServeConfigRejectsNonLoopback(t *testing.T) {
	for _, host := range []string{"0.0.0.0", "192.168.1.10", "not-an-ip"} {
		if _, err := parseServeConfig([]string{"--host", host}, fakeLookup(nil)); err == nil {
			t.Fatalf("%q must be refused", host)
		}
	}
	for _, host := range []string{"127.0.0.1", "::1"} {
		cfg, err := parseServeConfig([]string{"--host", host}, fakeLookup(nil))
		if err != nil {
			t.Fatalf("%q must be accepted: %v", host, err)
		}
		if cfg.Port != 3101 {
			t.Fatalf("%q default port = %d", host, cfg.Port)
		}
	}
}

func TestParseServeConfigPortPrecedence(t *testing.T) {
	cases := []struct {
		args []string
		env  map[string]string
		want int
	}{
		{[]string{"--port", "3205"}, map[string]string{"PORT": "3199"}, 3205},
		{nil, map[string]string{"PORT": "3199"}, 3199},
		{nil, nil, 3101},
	}
	for _, tc := range cases {
		cfg, err := parseServeConfig(tc.args, fakeLookup(tc.env))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Port != tc.want {
			t.Fatalf("args=%v env=%v port=%d want %d", tc.args, tc.env, cfg.Port, tc.want)
		}
	}
}

func TestServeRejectsNonLoopbackBeforeTouchingHome(t *testing.T) {
	root := t.TempDir()
	home := filepath.Join(root, "jaxos")
	err := runServeArgs(context.Background(), []string{"--home", home, "--host", "0.0.0.0"},
		fakeLookup(nil), filepath.Join(root, "home"), nil)
	if err == nil {
		t.Fatal("expected a refusal")
	}
	if _, statErr := os.Stat(home); !os.IsNotExist(statErr) {
		t.Fatalf("home must not be touched: %v", statErr)
	}
}

func isolateCliEnv(t *testing.T, root string) {
	t.Helper()
	t.Setenv("CLAUDE_CONFIG_DIR", filepath.Join(root, "claude"))
	t.Setenv("CODEX_HOME", filepath.Join(root, "codex"))
}

func holdAgyCallbackLock(t *testing.T, home string) func() {
	t.Helper()
	lockFD, err := unix.Open(filepath.Join(home, workflow.AgyLockName), unix.O_CREAT|unix.O_RDWR|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	if err := unix.Flock(lockFD, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		_ = unix.Close(lockFD)
		t.Fatal(err)
	}
	return func() {
		_ = unix.Flock(lockFD, unix.LOCK_UN)
		_ = unix.Close(lockFD)
	}
}

func startServe(t *testing.T, home, userHome string) (net.Addr, context.CancelFunc, <-chan error) {
	t.Helper()
	return startServeWithArgs(t, home, userHome)
}

func startServeWithArgs(t *testing.T, home, userHome string, extra ...string) (net.Addr, context.CancelFunc, <-chan error) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	addrs := make(chan net.Addr, 1)
	errCh := make(chan error, 1)
	args := append([]string{"--home", home, "--port", "0"}, extra...)
	go func() {
		errCh <- runServeArgs(ctx, args, fakeLookup(map[string]string{"PATH": ""}), userHome,
			func(addr net.Addr) { addrs <- addr })
	}()
	select {
	case addr := <-addrs:
		return addr, cancel, errCh
	case err := <-errCh:
		cancel()
		t.Fatalf("serve exited before ready: %v", err)
	case <-time.After(10 * time.Second):
		cancel()
		t.Fatal("timed out waiting for serve")
	}
	return nil, cancel, nil
}

func stopServe(t *testing.T, cancel context.CancelFunc, errCh <-chan error) {
	t.Helper()
	cancel()
	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("serve shutdown error: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for shutdown")
	}
}

func getEnvelope(t *testing.T, target string) map[string]any {
	t.Helper()
	resp, err := http.Get(target)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode %q: %v", raw, err)
	}
	return body
}

func TestServeLifecycleAndFirstRunSeeding(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	home := filepath.Join(root, "jaxos")

	addr, cancel, errCh := startServe(t, home, userHome)
	base := "http://" + addr.String()
	if body := getEnvelope(t, base+"/api/health"); body["ok"] != true {
		t.Fatalf("health = %v", body)
	}
	if body := getEnvelope(t, base+"/api/settings"); body["ok"] != true {
		t.Fatalf("settings = %v", body)
	}
	stopServe(t, cancel, errCh)

	if _, err := os.Stat(filepath.Join(home, "settings.json")); err != nil {
		t.Fatalf("settings.json must be seeded: %v", err)
	}
	handle, err := db.OpenFile(context.Background(), filepath.Join(home, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	page, err := db.QueryMutations(context.Background(), handle.Reader(), db.MutationQuery{Kind: "general-settings-write", Limit: 10})
	if err != nil || len(page.Rows) != 1 {
		t.Fatalf("audit rows = %v,%v", page, err)
	}
}

func TestServeCoexistence(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	home := filepath.Join(root, "jaxos")
	if err := os.MkdirAll(home, 0o700); err != nil {
		t.Fatal(err)
	}
	settingsRaw := []byte(`{"ownerName":"Existing"}`)
	settingsPath := filepath.Join(home, "settings.json")
	if err := os.WriteFile(settingsPath, settingsRaw, 0o600); err != nil {
		t.Fatal(err)
	}

	handle, err := db.OpenHome(context.Background(), home, userHome, "")
	if err != nil {
		t.Fatal(err)
	}
	question := func(tool string) core.AnswerRequest {
		t.Helper()
		row, err := db.InsertWorkflowEvent(t.Context(), handle.Writer(), core.IngressEvent{
			Project: "demo", Role: "lead", Type: "question", Source: "deterministic",
			Emitter: "claude-pretool", Pane: new("%1"), TmuxIncarnation: new("1:1"),
			Payload: map[string]any{"tool_use_id": tool, "questions": []any{map[string]any{
				"question": "pick", "options": []any{map[string]any{"label": "A"}, map[string]any{"label": "B"}},
			}}},
		}, true, true, time.Now())
		if err != nil {
			t.Fatal(err)
		}
		return core.AnswerRequest{QuestionEventID: row.ID, Reply: "1: 1"}
	}
	first := question("first")
	if claim, err := db.ClaimStructuredAnswer(t.Context(), handle.Writer(), first, time.Now()); err != nil || !claim.OK {
		t.Fatalf("first claim = %+v, %v", claim, err)
	}
	_, stopPeer, peerErr := startServe(t, home, userHome)
	stopServe(t, stopPeer, peerErr)
	second := question("second")
	if claim, err := db.ClaimStructuredAnswer(t.Context(), handle.Writer(), second, time.Now()); err != nil || claim.Reason != "not-pending" {
		t.Fatalf("peer disturbed active claim: %+v, %v", claim, err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}

	_, cancel, errCh := startServe(t, home, userHome)
	stopServe(t, cancel, errCh)

	after, err := os.ReadFile(settingsPath)
	if err != nil || string(after) != string(settingsRaw) {
		t.Fatalf("settings.json overwritten: %q,%v", after, err)
	}
	reopened, err := db.OpenFile(context.Background(), filepath.Join(home, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reopened.Close() }()
	if claim, err := db.ClaimStructuredAnswer(t.Context(), reopened.Writer(), first, time.Now()); err != nil || claim.Reason != "not-pending" {
		t.Fatalf("interrupted answer replay: %+v, %v", claim, err)
	}
	if claim, err := db.ClaimStructuredAnswer(t.Context(), reopened.Writer(), second, time.Now()); err != nil || !claim.OK {
		t.Fatalf("next answer after restart = %+v, %v", claim, err)
	}
}

func TestParseServeConfigWorkersFlags(t *testing.T) {
	cfg, err := parseServeConfig(nil, fakeLookup(nil))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Workers || cfg.WorkersImmediate {
		t.Fatalf("workers must default off: %+v", cfg)
	}
	cfg, err = parseServeConfig([]string{"--workers", "--workers-immediate"}, fakeLookup(nil))
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Workers || !cfg.WorkersImmediate {
		t.Fatalf("workers flags not parsed: %+v", cfg)
	}
}

func TestServeDefaultDoesNotStartWorkers(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	home := filepath.Join(root, "jaxos")
	_, cancel, errCh := startServe(t, home, userHome)
	stopServe(t, cancel, errCh)

	handle, err := db.OpenFile(context.Background(), filepath.Join(home, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	var count int
	if err := handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT count(*) FROM metrics").Scan(&count)
	}); err != nil {
		t.Fatal(err)
	}
	if count != 0 {
		t.Fatalf("workers ran without --workers: metrics=%d", count)
	}
}

func TestServeWorkersLifecycle(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	home := filepath.Join(root, "jaxos")
	addr, cancel, errCh := startServeWithArgs(t, home, userHome, "--workers", "--workers-immediate")
	base := "http://" + addr.String()
	if body := getEnvelope(t, base+"/api/health"); body["ok"] != true {
		t.Fatalf("health = %v", body)
	}
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		body := getEnvelope(t, base+"/api/health")
		if data, ok := body["data"].(map[string]any); ok && data["latest"] != nil {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	stopServe(t, cancel, errCh)

	handle, err := db.OpenFile(context.Background(), filepath.Join(home, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	var count int
	if err := handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT count(*) FROM metrics").Scan(&count)
	}); err != nil {
		t.Fatal(err)
	}
	if count < 1 {
		t.Fatalf("metrics worker did not run: metrics=%d", count)
	}
}

func TestParseServeConfigWebDirPrecedence(t *testing.T) {
	cases := []struct {
		args []string
		env  map[string]string
		want string
	}{
		{[]string{"--web-dir", "/from-flag"}, map[string]string{"JAXOS_WEB_DIR": "/from-env"}, "/from-flag"},
		{nil, map[string]string{"JAXOS_WEB_DIR": "/from-env"}, "/from-env"},
		{nil, nil, ""},
	}
	for _, tc := range cases {
		cfg, err := parseServeConfig(tc.args, fakeLookup(tc.env))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.WebDir != tc.want {
			t.Fatalf("args=%v env=%v webDir=%q want %q", tc.args, tc.env, cfg.WebDir, tc.want)
		}
	}
}

func TestResolveWebFailsBeforeBind(t *testing.T) {
	root := t.TempDir()
	missingIndex := filepath.Join(root, "no-index")
	if err := os.MkdirAll(missingIndex, 0o755); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(root, "outside.html")
	if err := os.WriteFile(outside, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	escaping := filepath.Join(root, "escaping")
	if err := os.MkdirAll(escaping, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(escaping, "index.html")); err != nil {
		t.Fatal(err)
	}

	for name, webDir := range map[string]string{
		"missing dir":    filepath.Join(root, "does-not-exist"),
		"missing index":  missingIndex,
		"escaping index": escaping,
	} {
		if _, _, err := resolveWebFS(webDir); err == nil {
			t.Fatalf("%s: expected an error", name)
		}
	}
}

func TestResolveWebFSOpensValidDirectory(t *testing.T) {
	webDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(webDir, "index.html"), []byte("<html></html>"), 0o644); err != nil {
		t.Fatal(err)
	}
	webFS, closeFn, err := resolveWebFS(webDir)
	if err != nil {
		t.Fatal(err)
	}
	if webFS == nil || closeFn == nil {
		t.Fatal("expected a usable web FS and a close function")
	}
	closeFn()
}

func TestServeWithWebDirServesSPAAndAPI(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	home := filepath.Join(root, "jaxos")
	webDir := filepath.Join(root, "web")
	if err := os.MkdirAll(filepath.Join(webDir, "assets"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(webDir, "index.html"), []byte(`<div id="root"></div>`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(webDir, "assets", "app.js"), []byte("app"), 0o644); err != nil {
		t.Fatal(err)
	}

	addr, cancel, errCh := startServeWithArgs(t, home, userHome, "--web-dir", webDir)
	base := "http://" + addr.String()
	defer stopServe(t, cancel, errCh)

	for _, target := range []string{"/", "/kanban", "/index.html"} {
		resp, err := http.Get(base + target)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s status = %d", target, resp.StatusCode)
		}
		if resp.Header.Get("Content-Type") != "text/html; charset=utf-8" {
			t.Fatalf("%s content-type = %q", target, resp.Header.Get("Content-Type"))
		}
		if resp.Header.Get("Cache-Control") != "no-cache" {
			t.Fatalf("%s cache-control = %q", target, resp.Header.Get("Cache-Control"))
		}
		if string(raw) != `<div id="root"></div>` {
			t.Fatalf("%s body = %q", target, string(raw))
		}
	}

	resp, err := http.Get(base + "/assets/app.js")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("asset status = %d", resp.StatusCode)
	}
	if resp.Header.Get("Cache-Control") != "public, max-age=31536000, immutable" {
		t.Fatalf("asset cache-control = %q", resp.Header.Get("Cache-Control"))
	}

	if body := getEnvelope(t, base+"/api/health"); body["ok"] != true {
		t.Fatalf("health = %v", body)
	}
}

func shortServeHome(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("/tmp", "jx-srv-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

func TestServeGracefulDegradationOnSocketBindFailure(t *testing.T) {
	t.Run("regular file at socket path", func(t *testing.T) {
		root := t.TempDir()
		isolateCliEnv(t, root)
		home := shortServeHome(t)
		if err := os.WriteFile(filepath.Join(home, workflow.AgySocketName), []byte("not-a-socket"), 0o600); err != nil {
			t.Fatal(err)
		}
		addr, cancel, errCh := startServeWithArgs(t, home, filepath.Join(root, "home"), "--workers", "--workers-immediate")
		defer stopServe(t, cancel, errCh)
		if body := getEnvelope(t, "http://"+addr.String()+"/api/health"); body["ok"] != true {
			t.Fatalf("health = %v", body)
		}
	})

	t.Run("sun_path >= 108 bytes", func(t *testing.T) {
		root := t.TempDir()
		isolateCliEnv(t, root)
		longHome := filepath.Join(root, strings.Repeat("a", 95), "jaxos")
		addr, cancel, errCh := startServeWithArgs(t, longHome, filepath.Join(root, "home"))
		defer stopServe(t, cancel, errCh)
		if body := getEnvelope(t, "http://"+addr.String()+"/api/health"); body["ok"] != true {
			t.Fatalf("health = %v", body)
		}
	})
}

func TestServeLiveListenerConflictAndStartupLockContention(t *testing.T) {
	t.Run("two instances sharing home keep first owner active while second degrades", func(t *testing.T) {
		root := t.TempDir()
		isolateCliEnv(t, root)
		userHome := filepath.Join(root, "home")
		home := shortServeHome(t)

		addr1, cancel1, errCh1 := startServe(t, home, userHome)
		defer stopServe(t, cancel1, errCh1)

		addr2, cancel2, errCh2 := startServe(t, home, userHome)
		defer stopServe(t, cancel2, errCh2)

		if body := getEnvelope(t, "http://"+addr1.String()+"/api/health"); body["ok"] != true {
			t.Fatalf("instance 1 health = %v", body)
		}
		if body := getEnvelope(t, "http://"+addr2.String()+"/api/health"); body["ok"] != true {
			t.Fatalf("instance 2 health = %v", body)
		}
		// Existing live socket owner (instance 1) still responds to detached worker dials.
		ln, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		if err := workflow.RegisterAgyEndpoint(context.Background(), filepath.Join(home, workflow.AgySocketName), "11111111-1111-4111-8111-111111111111", ln.Addr().String(), "tok-live"); err != nil {
			t.Fatalf("first live socket owner failed after second instance booted: %v", err)
		}
	})

	t.Run("startup lock contention with live listener degrades second instance without blocking detached workers", func(t *testing.T) {
		root := t.TempDir()
		isolateCliEnv(t, root)
		userHome := filepath.Join(root, "home")
		home := shortServeHome(t)

		reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{})
		liveSock, err := workflow.StartAgySocketServer(home, reg)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = liveSock.Close(context.Background()) }()

		defer holdAgyCallbackLock(t, home)()

		addr, cancel, errCh := startServe(t, home, userHome)
		defer stopServe(t, cancel, errCh)
		if body := getEnvelope(t, "http://"+addr.String()+"/api/health"); body["ok"] != true {
			t.Fatalf("degraded instance health = %v", body)
		}

		// Detached worker dialing the existing live listener still succeeds despite lock contention.
		ln, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		if err := workflow.RegisterAgyEndpoint(context.Background(), liveSock.SockPath(), "11111111-1111-4111-8111-111111111111", ln.Addr().String(), "tok-contended"); err != nil {
			t.Fatalf("live listener rejected worker under lock contention: %v", err)
		}
	})

	t.Run("startup lock contention with no live listener degrades gracefully and falls back to .line", func(t *testing.T) {
		const convID = "11111111-1111-4111-8111-111111111111"
		runID := "eeeeeeeeeeee"

		root := t.TempDir()
		isolateCliEnv(t, root)
		userHome := filepath.Join(root, "home")
		home := shortServeHome(t)
		reposRoot := filepath.Join(root, "repos")
		repo := filepath.Join(reposRoot, "demo")
		if err := os.MkdirAll(repo, 0o700); err != nil {
			t.Fatal(err)
		}
		settingsRaw, err := json.Marshal(map[string]any{"reposRoot": reposRoot})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(home, "settings.json"), settingsRaw, 0o600); err != nil {
			t.Fatal(err)
		}

		// Pre-seed one stale agy run-started event so workflow_poll reaps it on startup.
		handle, err := db.OpenHome(context.Background(), home, userHome, "")
		if err != nil {
			t.Fatal(err)
		}
		staleAt := time.Now().Add(-5 * time.Minute).UTC()
		if _, err := db.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
			RunID: &runID, Project: "demo", Role: "reviewer", Type: "run-started",
			Source: "deterministic", Emitter: "wrapper",
			Payload: map[string]any{
				"repo": repo, "phase": "p1", "kind": "spec",
				"caller": "agy", "caller_session": convID,
			},
		}, false, false, staleAt); err != nil {
			_ = handle.Close()
			t.Fatal(err)
		}
		if err := handle.Close(); err != nil {
			t.Fatal(err)
		}

		// Hold agy-callback.lock externally with NO live Unix socket listener present.
		defer holdAgyCallbackLock(t, home)()

		bootStart := time.Now()
		addr, cancel, errCh := startServeWithArgs(t, home, userHome, "--workers", "--workers-immediate")
		defer stopServe(t, cancel, errCh)
		if elapsed := time.Since(bootStart); elapsed > workflow.AgySocketStartupLockTimeout+5*time.Second {
			t.Fatalf("degraded startup took %v, expected bounded exit near %v", elapsed, workflow.AgySocketStartupLockTimeout)
		}

		resp, err := http.Get("http://" + addr.String() + "/api/health")
		if err != nil {
			t.Fatalf("GET /api/health: %v", err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("/api/health status = %d, want 200", resp.StatusCode)
		}
		if body := getEnvelope(t, "http://"+addr.String()+"/api/health"); body["ok"] != true {
			t.Fatalf("degraded instance health = %v", body)
		}
		if _, err := os.Lstat(filepath.Join(home, workflow.AgySocketName)); !os.IsNotExist(err) {
			t.Fatalf("socket must not exist when startup lock held with no live listener: %v", err)
		}
		if delivered, err := workflow.DeliverAgyCallback(context.Background(), filepath.Join(home, workflow.AgySocketName), convID, runID, "[JAXFLOW] test"); err == nil || delivered {
			t.Fatalf("expected direct socket delivery to fail with no listener, got delivered=%v err=%v", delivered, err)
		}

		// Reaper falls back to writing the .line callback file for the stale agy run.
		linePath := filepath.Join(home, "callbacks", convID, runID+".line")
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if raw, err := os.ReadFile(linePath); err == nil && strings.Contains(string(raw), "[JAXFLOW] spec "+runID+" finished") {
				return
			}
			time.Sleep(50 * time.Millisecond)
		}
		raw, err := os.ReadFile(linePath)
		t.Fatalf("expected fallback .line at %s, got content=%q err=%v", linePath, raw, err)
	})
}

func TestServeConcurrentShutdownDrainsDashboardHTTPRequestUnderContention(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	home := shortServeHome(t)

	reqEntered := make(chan struct{})
	releaseReq := make(chan struct{})
	releaseWorker := make(chan struct{})
	defer close(releaseWorker)

	var workerStarted atomic.Bool
	hooks := serveHooks{
		shutdownTimeout: 600 * time.Millisecond,
		wrapHandler: func(next http.Handler) http.Handler {
			return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/api/health" && r.URL.Query().Get("hold") == "1" {
					close(reqEntered)
					<-releaseReq
				}
				next.ServeHTTP(w, r)
			})
		},
		extraWorkers: []workers.WorkerSpec{
			{
				Name: "stalled-test-worker", Interval: time.Hour, InitialDelay: 0,
				Run: func(ctx context.Context) error {
					workerStarted.Store(true)
					<-releaseWorker
					return nil
				},
			},
		},
	}

	ctx, cancel := context.WithCancel(context.Background())
	addrs := make(chan net.Addr, 1)
	errCh := make(chan error, 1)
	// Omit --workers so only extraWorkers runs (avoids racing real DB workers against defer handle.Close at shutdownTimeout).
	cfg, err := parseServeConfig([]string{"--home", home, "--port", "0", "--workers-immediate"}, fakeLookup(nil))
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		errCh <- runServeWithHooks(ctx, cfg, fakeLookup(map[string]string{"PATH": ""}), userHome, func(addr net.Addr) { addrs <- addr }, hooks)
	}()

	var addr net.Addr
	select {
	case addr = <-addrs:
	case err := <-errCh:
		t.Fatalf("serve failed before ready: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for serve ready")
	}

	// Hold agy-callback.lock externally so agySock.Close contends for the full shutdownTimeout.
	defer holdAgyCallbackLock(t, home)()

	// Wait briefly for stalled worker to enter Run.
	deadline := time.Now().Add(2 * time.Second)
	for !workerStarted.Load() && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}

	// Launch in-flight dashboard HTTP request.
	reqDone := make(chan int, 1)
	go func() {
		resp, err := http.Get("http://" + addr.String() + "/api/health?hold=1")
		if err != nil {
			reqDone <- 0
			return
		}
		_ = resp.Body.Close()
		reqDone <- resp.StatusCode
	}()
	<-reqEntered

	// Cancel serve context while both lock contention AND stalled worker are active.
	stopStart := time.Now()
	cancel()
	time.Sleep(100 * time.Millisecond)
	close(releaseReq)

	// Dashboard HTTP request must drain cleanly (200 OK) because server.Shutdown ran concurrently.
	if status := <-reqDone; status != http.StatusOK {
		t.Fatalf("in-flight dashboard request status = %d, want 200", status)
	}

	// runServe must exit within shutdownTimeout + small slack (defer must NOT re-block).
	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("runServe err = %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("runServe hung during shutdown under lock/worker contention")
	}
	if elapsed := time.Since(stopStart); elapsed > 2*time.Second {
		t.Fatalf("shutdown took %v, expected bounded exit", elapsed)
	}
}
