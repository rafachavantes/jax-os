package main

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func rawQueryString(t *testing.T, path, query string) string {
	t.Helper()
	conn, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()
	var value string
	if err := conn.QueryRowContext(context.Background(), query).Scan(&value); err != nil {
		t.Fatal(err)
	}
	return value
}

func seedCLIWorkflowDB(t *testing.T, home string) string {
	t.Helper()
	path := filepath.Join(home, "jaxos.db")
	handle, err := db.OpenFile(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	runID := "aaaaaaaaaaaa"
	pane := "%1"
	incarnation := "10:20"
	if _, err := db.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		RunID: &runID, Project: "p1", Role: "builder", Type: "run-started", Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"kind": "build", "target": "feat/x", "caller": "claude"},
	}, true, true, now); err != nil {
		t.Fatal(err)
	}
	if _, err := db.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		Project: "p1", Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "claude-stop",
		Pane: &pane, TmuxIncarnation: &incarnation,
		Payload: map[string]any{"capsule_rule": "tag", "capsule_status": "blocked"},
	}, true, true, now.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRebuildWorkflowCLIRefusals(t *testing.T) {
	bin := ensureBinary(t)

	t.Run("unknown arguments rejected", func(t *testing.T) {
		home := t.TempDir()
		env := replaceEnv(baseEnv(), "JAXOS_HOME", home)
		for _, args := range [][]string{
			{"rebuild-workflow", "--bogus"},
			{"rebuild-workflow", "extra"},
		} {
			code, _, _ := runBinary(t, bin, env, "", args...)
			if code != 2 {
				t.Fatalf("args %v exit = %d want 2", args, code)
			}
			if _, err := os.Stat(filepath.Join(home, "jaxos.db")); !os.IsNotExist(err) {
				t.Fatalf("args %v created DB: %v", args, err)
			}
		}
	})

	t.Run("idle WAL service refused", func(t *testing.T) {
		home := t.TempDir()
		path := seedCLIWorkflowDB(t, home)
		env := replaceEnv(baseEnv(), "JAXOS_HOME", home)
		handle, err := db.OpenFile(context.Background(), path)
		if err != nil {
			t.Fatal(err)
		}
		code, _, stderr := runBinary(t, bin, env, "", "rebuild-workflow")
		if err := handle.Close(); err != nil {
			t.Fatal(err)
		}
		if code == 0 {
			t.Fatal("rebuild succeeded with idle WAL handle")
		}
		if !strings.Contains(stderr, "busy") && !strings.Contains(stderr, "exclusive") {
			t.Fatalf("idle stderr = %q", stderr)
		}
	})
}

func TestRebuildWorkflowCLISuccess(t *testing.T) {
	bin := ensureBinary(t)
	cases := []struct {
		name string
		args func(home string) []string
		env  func(home string) []string
	}{
		{
			name: "configured JAXOS_HOME",
			args: func(string) []string { return nil },
			env:  func(home string) []string { return replaceEnv(baseEnv(), "JAXOS_HOME", home) },
		},
		{
			name: "explicit --home",
			args: func(home string) []string { return []string{"--home", home} },
			env:  func(string) []string { return removeEnv(baseEnv(), "JAXOS_HOME") },
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			path := seedCLIWorkflowDB(t, home)
			code, stdout, stderr := runBinary(t, bin, tc.env(home), "", append([]string{"rebuild-workflow"}, tc.args(home)...)...)
			if code != 0 {
				t.Fatalf("exit = %d stderr = %q", code, stderr)
			}
			if !strings.Contains(stdout, "runs=1") || !strings.Contains(stdout, "sessions=1") {
				t.Fatalf("stdout = %q", stdout)
			}
			if got := rawQueryString(t, path, "SELECT outcome FROM workflow_run_state WHERE run_id = 'aaaaaaaaaaaa'"); got != "open" {
				t.Fatalf("run state = %q", got)
			}
			if got := rawQueryString(t, path, "SELECT stop_status FROM workflow_session_state WHERE project = 'p1' AND session_key = '%1:10:20'"); got != "blocked" {
				t.Fatalf("session state = %q", got)
			}
			if got := rawQueryString(t, path, "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-rebuild' AND ok = 1"); got != "1" {
				t.Fatalf("rebuild audit count = %s", got)
			}
		})
	}
}
