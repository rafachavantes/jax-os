package main

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/db"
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
	if err := handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, claimed_at, status, mutation_id)
			 VALUES (1, 'structured', 'tool', '2026-12-03T10:00:00.000Z', 'injecting', 1)`)
		return err
	}); err != nil {
		t.Fatal(err)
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
	var status string
	if err := reopened.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(),
			"SELECT status FROM workflow_answer_claims WHERE source_event_id = 1").Scan(&status)
	}); err != nil {
		t.Fatal(err)
	}
	if status != "injecting" {
		t.Fatalf("claim status = %q", status)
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
