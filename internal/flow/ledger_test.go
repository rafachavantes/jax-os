package flow

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	jaxdb "github.com/rafachavantes/jax-os/internal/db"
)

const compatRunID = "aaaaaaaaaaaa"

func setLedgerVersion(t *testing.T, path string, version int) {
	t.Helper()
	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := raw.Exec(fmt.Sprintf("PRAGMA user_version = %d", version)); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	var busy, log, checkpointed int
	if err := raw.QueryRow("PRAGMA wal_checkpoint(TRUNCATE)").Scan(&busy, &log, &checkpointed); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if err := raw.Close(); err != nil {
		t.Fatal(err)
	}
}

func createCompatLedger(t *testing.T, version int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "jaxos.db")
	handle, err := jaxdb.OpenFile(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	runID := compatRunID
	if _, err := jaxdb.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		RunID: &runID, Project: "proj", Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{
			"kind": "build", "target": "feat/x", "repo": "/tmp/none", "phase": "ph",
			"session": "sess-" + compatRunID, "caller": "claude",
			"caller_session": "11111111-1111-4111-8111-111111111111",
		},
	}, false, false, time.Now().Add(-time.Minute).UTC()); err != nil {
		_ = handle.Close()
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	if version != jaxdb.SchemaVersion {
		setLedgerVersion(t, path, version)
	}
	return path
}

func ledgerFileBytes(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func ledgerFileVersion(t *testing.T, path string) int {
	t.Helper()
	raw, err := sql.Open("sqlite", "file:"+path+"?mode=ro")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = raw.Close() }()
	var version int
	if err := raw.QueryRow("PRAGMA user_version").Scan(&version); err != nil {
		t.Fatal(err)
	}
	return version
}

func runCompatCLI(t *testing.T, e *Env, args ...string) (int, string, string) {
	t.Helper()
	var out, errb bytes.Buffer
	e.Stdout = &out
	e.Stderr = &errb
	code := RunCLI(args, e)
	return code, out.String(), errb.String()
}

func assertRefusalOutput(t *testing.T, code int, stdout, stderr, wantCode string) {
	t.Helper()
	if code != REFUSED {
		t.Fatalf("exit = %d, want %d; stdout=%q stderr=%q", code, REFUSED, stdout, stderr)
	}
	if stdout != "" {
		t.Fatalf("expected no normal output, got %q", stdout)
	}
	if stderr != wantCode+"\n" {
		t.Fatalf("stderr = %q, want %q", stderr, wantCode+"\n")
	}
}

func assertLedgerUnchanged(t *testing.T, path string, before []byte, version, wantVersion int) {
	t.Helper()
	after := ledgerFileBytes(t, path)
	if !bytes.Equal(before, after) {
		t.Fatalf("ledger bytes changed during refused read")
	}
	if got := ledgerFileVersion(t, path); got != wantVersion || got != version {
		t.Fatalf("user_version = %d, want %d", got, wantVersion)
	}
}

func TestLedgerRequiredReadSchemaRefusal(t *testing.T) {
	cases := []struct {
		name    string
		version int
		code    string
	}{
		{"v20", 20, "ledger-not-migrated"},
		{"v22", jaxdb.SchemaVersion + 1, "unsupported-schema-version"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Run("status", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				code, out, errb := runCompatCLI(t, e, "status", compatRunID)
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("result", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				code, out, errb := runCompatCLI(t, e, "result", compatRunID)
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("wait-preserves-callback", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				session := "11111111-1111-4111-8111-111111111111"
				sessionDir := filepath.Join(e.CallbacksRoot, session)
				if err := os.MkdirAll(sessionDir, 0o755); err != nil {
					t.Fatal(err)
				}
				line := filepath.Join(sessionDir, compatRunID+".line")
				if err := os.WriteFile(line, []byte("[JAXFLOW] callback\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				code, out, errb := runCompatCLI(t, e, "wait", compatRunID, "--timeout", "1")
				assertRefusalOutput(t, code, out, errb, tc.code)
				if data, err := os.ReadFile(line); err != nil || string(data) != "[JAXFLOW] callback\n" {
					t.Fatalf("callback was consumed: %q err=%v", data, err)
				}
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("cancel-no-tmux", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				posts := 0
				e.Post = func(string, any) (int, map[string]any, error) {
					posts++
					return 200, map[string]any{"ok": true}, nil
				}
				var runs [][]string
				baseRun := e.Run
				e.Run = func(argv []string, cwd string) RunResult {
					runs = append(runs, append([]string(nil), argv...))
					return baseRun(argv, cwd)
				}
				code, out, errb := runCompatCLI(t, e, "cancel", compatRunID)
				assertRefusalOutput(t, code, out, errb, tc.code)
				if len(runs) != 0 || posts != 0 {
					t.Fatalf("cancel mutated: runs=%v posts=%d", runs, posts)
				}
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("checkpoint-list", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				code, out, errb := runCompatCLI(t, e, "checkpoint", "list", compatRunID)
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("checkpoint-diff", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				code, out, errb := runCompatCLI(t, e, "checkpoint", "diff", compatRunID)
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("checkpoint-restore-no-post", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				posts := 0
				e.Post = func(string, any) (int, map[string]any, error) {
					posts++
					return 200, map[string]any{"ok": true}, nil
				}
				code, out, errb := runCompatCLI(t, e, "checkpoint", "restore", compatRunID, strings.Repeat("a", 40))
				assertRefusalOutput(t, code, out, errb, tc.code)
				if posts != 0 {
					t.Fatalf("checkpoint restore posted %d times", posts)
				}
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("build-resume-no-worktree", func(t *testing.T) {
				h := newDispatchHarness(t)
				setLedgerVersion(t, h.dbPath, tc.version)
				before := ledgerFileBytes(t, h.dbPath)
				rootEntries, err := os.ReadDir(h.root)
				if err != nil {
					t.Fatal(err)
				}
				code, out, errb := runCompatCLI(t, h.e, "build", "--resume", compatRunID, "--from", "claude")
				assertRefusalOutput(t, code, out, errb, tc.code)
				if len(h.tmuxCalls) != 0 || len(h.posts) != 0 {
					t.Fatalf("resume dispatched: tmux=%v posts=%v", h.tmuxCalls, h.posts)
				}
				afterEntries, err := os.ReadDir(h.root)
				if err != nil {
					t.Fatal(err)
				}
				if len(afterEntries) != len(rootEntries) {
					t.Fatalf("root entries changed: before=%d after=%d", len(rootEntries), len(afterEntries))
				}
				assertLedgerUnchanged(t, h.dbPath, before, ledgerFileVersion(t, h.dbPath), tc.version)
			})
			t.Run("review-diff-no-dispatch", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				cwd := t.TempDir()
				e.Cwd = func() (string, error) { return cwd, nil }
				posts := 0
				e.Post = func(string, any) (int, map[string]any, error) {
					posts++
					return 200, map[string]any{"ok": true}, nil
				}
				code, out, errb := runCompatCLI(t, e, "review", "--diff", compatRunID, "--from", "claude")
				assertRefusalOutput(t, code, out, errb, tc.code)
				if posts != 0 {
					t.Fatalf("review dispatched %d times", posts)
				}
				entries, err := os.ReadDir(cwd)
				if err != nil {
					t.Fatal(err)
				}
				if len(entries) != 0 {
					t.Fatalf("review wrote files: %v", entries)
				}
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("review-since-no-dispatch", func(t *testing.T) {
				e, _, _ := testEnv(t)
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				posts := 0
				e.Post = func(string, any) (int, map[string]any, error) {
					posts++
					return 200, map[string]any{"ok": true}, nil
				}
				code, out, errb := runCompatCLI(t, e, "review", "--diff", compatRunID, "--since", "bbbbbbbbbbbb", "--from", "claude")
				assertRefusalOutput(t, code, out, errb, tc.code)
				if posts != 0 {
					t.Fatalf("review --since dispatched %d times", posts)
				}
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("pr-open-no-mutation", func(t *testing.T) {
				repo, e, sha := setupPRRepo(t, "single-branch-pr")
				_ = repo
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				mutating := recordRunCalls(t, e)
				code, out, errb := runCompatCLI(t, e, "pr", "open", "feat", "--sha", sha, "--target", "main", "--title", "T", "--from", "claude")
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertNoExternalMutation(t, mutating)
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("release-no-mutation", func(t *testing.T) {
				_, e, _ := setupPRRepo(t, "dual-branch-pr")
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				mutating := recordRunCalls(t, e)
				code, out, errb := runCompatCLI(t, e, "release", "--from", "claude")
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertNoExternalMutation(t, mutating)
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
			t.Run("merge-no-worktree", func(t *testing.T) {
				repo, e, _ := makeRepo(t)
				sha := addFeatureCommit(t, repo, "feat", "feat.txt", "two\n", "feature")
				e.DBPath = createCompatLedger(t, tc.version)
				before := ledgerFileBytes(t, e.DBPath)
				mutating := recordRunCalls(t, e)
				code, out, errb := runCompatCLI(t, e, "merge", "feat", "--sha", sha, "--phase", "Feature work", "--checks", "true", "--target", "main", "--from", "claude")
				assertRefusalOutput(t, code, out, errb, tc.code)
				assertNoExternalMutation(t, mutating)
				worktree := filepath.Join(e.AllowlistRoot, "proj-feat")
				if _, err := os.Stat(worktree); !os.IsNotExist(err) {
					t.Fatalf("worktree reservation created: %v", err)
				}
				assertLedgerUnchanged(t, e.DBPath, before, ledgerFileVersion(t, e.DBPath), tc.version)
			})
		})
	}
}

type runCallLog struct {
	calls [][]string
	posts int
}

func recordRunCalls(t *testing.T, e *Env) *runCallLog {
	t.Helper()
	log := &runCallLog{}
	baseRun := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		log.calls = append(log.calls, append([]string(nil), argv...))
		return baseRun(argv, cwd)
	}
	basePost := e.Post
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		log.posts++
		if basePost != nil {
			return basePost(url, payload)
		}
		return 200, map[string]any{"ok": true}, nil
	}
	t.Cleanup(func() {
		e.Run = baseRun
		e.Post = basePost
	})
	return log
}

func assertNoExternalMutation(t *testing.T, log *runCallLog) {
	t.Helper()
	if log.posts != 0 {
		t.Fatalf("posted %d events", log.posts)
	}
	for _, argv := range log.calls {
		if len(argv) == 0 {
			continue
		}
		switch argv[0] {
		case "tmux", "gh":
			t.Fatalf("unexpected external call: %v", argv)
		case "git":
			if len(argv) < 2 {
				continue
			}
			switch argv[1] {
			case "push", "fetch", "switch", "merge", "commit", "worktree", "update-ref":
				t.Fatalf("unexpected git mutation: %v", argv)
			}
		}
	}
}

func TestWaitMigratedFixtureFlows(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	session := "00000000-0000-4000-8000-000000000009"
	runID := "aaaaaaaaaaaa"
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{
		"kind": "build", "repo": repo, "caller_session": session, "session": "sess",
	})

	sessionDir := filepath.Join(e.CallbacksRoot, session)
	if err := os.MkdirAll(sessionDir, 0o755); err != nil {
		t.Fatal(err)
	}
	line := filepath.Join(sessionDir, runID+".line")
	if err := os.WriteFile(line, []byte("[JAXFLOW] callback first\nsecond\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := RunWait(e, runID, 50*time.Millisecond)
	if err != nil || got != "[JAXFLOW] callback first" {
		t.Fatalf("callback = %q %v", got, err)
	}
	if _, err := os.Stat(line); !os.IsNotExist(err) {
		t.Fatal("callback line was not consumed")
	}

	insertEvent(t, e.DBPath, runID, "p", "builder", "run-finished", map[string]any{
		"contract_status": "ok", "result": "success", "report_path": "/r.md",
	})
	got, err = RunWait(e, runID, 50*time.Millisecond)
	if err != nil || !strings.Contains(got, "finished — success") || !strings.Contains(got, " — /r.md") {
		t.Fatalf("ledger finish = %q %v", got, err)
	}

	spoolRun := "bbbbbbbbbbbb"
	repo2 := filepath.Join(e.AllowlistRoot, "repo2")
	insertEvent(t, e.DBPath, spoolRun, "p", "builder", "run-started", map[string]any{
		"kind": "build", "repo": repo2, "caller_session": session,
	})
	runDir := filepath.Join(repo2, ".local", "runs", spoolRun)
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	spool := filepath.Join(runDir, "finished.json")
	if err := os.WriteFile(spool, []byte(`{"type":"run-finished","payload":{"contract_status":"ok","result":"success","report_path":"/s.md"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = RunWait(e, spoolRun, 50*time.Millisecond)
	if err != nil || !strings.Contains(got, "ledger pending") || !strings.Contains(got, " — /s.md") {
		t.Fatalf("spool = %q %v", got, err)
	}
	if _, err := os.Stat(spool); err != nil {
		t.Fatalf("spool was removed: %v", err)
	}

	timeoutRun := "cccccccccccc"
	insertEvent(t, e.DBPath, timeoutRun, "p", "builder", "run-started", map[string]any{
		"kind": "build", "repo": repo2, "caller_session": session,
	})
	got, err = RunWait(e, timeoutRun, 5*time.Millisecond)
	if err != nil || !strings.Contains(got, "wait expired") {
		t.Fatalf("timeout = %q %v", got, err)
	}
}

func TestMissingLedgerFilesStayMissing(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = filepath.Join(t.TempDir(), "missing.db")
	if got, err := RunStatus(e, compatRunID); err != nil || got != "unknown" {
		t.Fatalf("status = %q %v", got, err)
	}
	if _, err := RunResultCmd(e, compatRunID); err == nil {
		t.Fatal("missing file accepted by result")
	} else if refusal, ok := asRefusal(err); !ok || refusal.Code != "unknown-run" {
		t.Fatalf("result err = %v", err)
	}
	if _, err := RunWait(e, compatRunID, time.Millisecond); err == nil {
		t.Fatal("missing file accepted by wait")
	} else if refusal, ok := asRefusal(err); !ok || refusal.Code != "unknown-run" {
		t.Fatalf("wait err = %v", err)
	}
	if _, err := os.Stat(e.DBPath); !os.IsNotExist(err) {
		t.Fatalf("missing ledger was created: %v", err)
	}
}

func insertLedgerEvent(t *testing.T, dbPath, runID, project, role, eventType string, at time.Time, payload map[string]any) int64 {
	t.Helper()
	handle, err := jaxdb.OpenFile(context.Background(), dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	run := runID
	row, err := jaxdb.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		RunID: &run, Project: project, Role: role, Type: eventType,
		Source: "deterministic", Emitter: "wrapper", Payload: payload,
	}, false, false, at)
	if err != nil {
		t.Fatal(err)
	}
	return row.ID
}

func insertRawLedgerEvent(t *testing.T, dbPath, runID, project, role, eventType string, at time.Time, payload map[string]any) int64 {
	t.Helper()
	handle, err := jaxdb.OpenFile(context.Background(), dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	var id int64
	if err := handle.Writer().WriteTx(context.Background(), func(tx *jaxdb.Tx) error {
		result, err := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery)
			 VALUES (?, ?, ?, ?, ?, 'deterministic', 'wrapper', ?, 'local')`,
			core.FormatTS(at), runID, project, role, eventType, string(raw))
		if err != nil {
			return err
		}
		id, err = result.LastInsertId()
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return id
}

func rebuildLedgerState(t *testing.T, dbPath string) {
	t.Helper()
	if _, err := jaxdb.RebuildWorkflowState(context.Background(), dbPath, time.Now().UTC()); err != nil {
		t.Fatal(err)
	}
}

func TestLedgerAttemptQueriesAndGlobalFinishes(t *testing.T) {
	path := makeLedger(t)
	repo := "/tmp/ledger-repo"
	t0 := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	insertRawLedgerEvent(t, path, "111111111111", "p", "builder", "run-started", t0, map[string]any{
		"kind": "build", "repo": repo, "target": "feat/attempt", "session": "s1",
	})
	insertRawLedgerEvent(t, path, "111111111111", "p", "builder", "run-finished", t0.Add(time.Second), map[string]any{
		"contract_status": "ok", "result": "success",
	})
	insertRawLedgerEvent(t, path, "222222222222", "p", "builder", "run-started", t0.Add(2*time.Second), map[string]any{
		"kind": "build", "repo": repo, "target": "feat/attempt", "session": "s2",
	})
	insertRawLedgerEvent(t, path, "333333333333", "p", "builder", "run-started", t0.Add(3*time.Second), map[string]any{
		"kind": "build", "repo": "/tmp/other-repo", "target": "feat/attempt", "session": "s3",
	})
	insertRawLedgerEvent(t, path, "444444444444", "p", "builder", "run-started", t0.Add(-5*time.Second), map[string]any{
		"kind": "build", "repo": repo, "branch": "feat/attempt", "session": "s4",
	})

	// Equal timestamps: the higher ID wins.
	insertRawLedgerEvent(t, path, "555555555555", "p", "builder", "run-started", t0.Add(10*time.Second), map[string]any{
		"kind": "build", "repo": repo, "target": "feat/equal", "session": "s5",
	})
	insertRawLedgerEvent(t, path, "666666666666", "p", "builder", "run-started", t0.Add(10*time.Second), map[string]any{
		"kind": "build", "repo": repo, "target": "feat/equal", "session": "s6",
	})

	// A finish in another project marks the attempt finished globally.
	insertRawLedgerEvent(t, path, "777777777777", "p1", "builder", "run-started", t0, map[string]any{
		"kind": "build", "repo": repo, "target": "feat/global", "session": "sg",
	})
	insertRawLedgerEvent(t, path, "777777777777", "p2", "builder", "run-finished", t0.Add(time.Second), map[string]any{
		"contract_status": "ok", "result": "failure", "stage": "verify", "diagnostic": "boom",
	})

	// Two starts across projects: the first event ID wins.
	insertRawLedgerEvent(t, path, "888888888888", "p2", "builder", "run-started", t0.Add(time.Minute), map[string]any{
		"kind": "build", "repo": repo, "target": "feat/first", "session": "first", "phase": "first",
	})
	insertRawLedgerEvent(t, path, "888888888888", "p1", "builder", "run-started", t0.Add(2*time.Minute), map[string]any{
		"kind": "build", "repo": repo, "target": "feat/first", "session": "second", "phase": "second",
	})

	// Reviewer run must not appear as a builder attempt.
	insertRawLedgerEvent(t, path, "999999999999", "p", "reviewer", "run-started", t0, map[string]any{
		"kind": "diff", "repo": repo, "target": "feat/attempt", "session": "sr",
	})
	insertRawLedgerEvent(t, path, "999999999999", "p", "reviewer", "run-finished", t0.Add(time.Second), map[string]any{
		"contract_status": "ok", "verdict": "approve",
	})

	// Highest finish event ID wins across projects and original payload fields survive.
	insertRawLedgerEvent(t, path, "121212121212", "p1", "builder", "run-started", t0, map[string]any{
		"kind": "build", "repo": repo, "target": "feat/finishes", "session": "fs", "phase": "p1",
	})
	insertRawLedgerEvent(t, path, "121212121212", "p2", "builder", "run-finished", t0.Add(time.Second), map[string]any{
		"contract_status": "ok", "result": "failure", "stage": "old", "diagnostic": "old",
	})
	insertRawLedgerEvent(t, path, "121212121212", "p3", "builder", "run-finished", t0.Add(2*time.Second), map[string]any{
		"contract_status": "ok", "result": "blocked", "stage": "new", "diagnostic": "new",
	})
	rebuildLedgerState(t, path)

	l, err := openRO(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()

	latest, err := l.LatestBuilderAttempt("p", repo, "feat/attempt")
	if err != nil || latest != "222222222222" {
		t.Fatalf("latest attempt = %q err=%v, want newer open 222222222222", latest, err)
	}
	attempts, err := l.ListBuilderAttempts("p", repo, "feat/attempt")
	if err != nil {
		t.Fatal(err)
	}
	if len(attempts) != 3 {
		t.Fatalf("attempts = %+v", attempts)
	}
	if attempts[0].RunID != "222222222222" || attempts[0].Finished || attempts[0].Session != "s2" {
		t.Fatalf("newest open attempt = %+v", attempts[0])
	}
	if attempts[1].RunID != "111111111111" || !attempts[1].Finished || attempts[1].Session != "s1" {
		t.Fatalf("finished attempt = %+v", attempts[1])
	}
	if attempts[2].RunID != "444444444444" || attempts[2].Finished || attempts[2].Session != "s4" {
		t.Fatalf("branch-fallback attempt = %+v", attempts[2])
	}

	equalLatest, err := l.LatestBuilderAttempt("p", repo, "feat/equal")
	if err != nil || equalLatest != "666666666666" {
		t.Fatalf("equal timestamp latest = %q err=%v", equalLatest, err)
	}
	equalAttempts, err := l.ListBuilderAttempts("p", repo, "feat/equal")
	if err != nil || len(equalAttempts) != 2 || equalAttempts[0].RunID != "666666666666" || equalAttempts[1].RunID != "555555555555" {
		t.Fatalf("equal timestamp attempts = %+v err=%v", equalAttempts, err)
	}

	globalAttempts, err := l.ListBuilderAttempts("p1", repo, "feat/global")
	if err != nil || len(globalAttempts) != 1 || !globalAttempts[0].Finished {
		t.Fatalf("global finish attempts = %+v err=%v", globalAttempts, err)
	}
	if finished, err := l.HasFinished("777777777777"); err != nil || !finished {
		t.Fatalf("global HasFinished = %v err=%v", finished, err)
	}
	globalFinished, err := l.LoadFinished("777777777777")
	if err != nil || globalFinished["result"] != "failure" || globalFinished["stage"] != "verify" || globalFinished["diagnostic"] != "boom" {
		t.Fatalf("global finish payload = %+v err=%v", globalFinished, err)
	}

	firstStarted, err := l.LoadStarted("888888888888")
	if err != nil || firstStarted == nil || firstStarted.Project != "p2" || firstStarted.Role != "builder" || firstStarted.Payload["phase"] != "first" || firstStarted.Payload["session"] != "first" {
		t.Fatalf("first start = %+v err=%v", firstStarted, err)
	}
	anyRole, anyPayload, found, err := l.AnyStartedRow("888888888888")
	if err != nil || !found || anyRole != "builder" || anyPayload["phase"] != "first" {
		t.Fatalf("AnyStartedRow = %q %+v %v err=%v", anyRole, anyPayload, found, err)
	}

	reviewerBuilderStart, reviewerBuilderFinish, reviewerProject, err := l.BuilderRunRows("999999999999")
	if err != nil || reviewerBuilderStart != nil || reviewerBuilderFinish != nil || reviewerProject != "" {
		t.Fatalf("reviewer as builder = %+v %+v %q err=%v", reviewerBuilderStart, reviewerBuilderFinish, reviewerProject, err)
	}
	anyReviewerRole, anyReviewerPayload, found, err := l.AnyStartedRow("999999999999")
	if err != nil || !found || anyReviewerRole != "reviewer" || anyReviewerPayload["kind"] != "diff" {
		t.Fatalf("reviewer AnyStartedRow = %q %+v %v err=%v", anyReviewerRole, anyReviewerPayload, found, err)
	}

	finishStarted, finishFinished, finishProject, err := l.BuilderRunRows("121212121212")
	if err != nil || finishStarted == nil || finishFinished == nil || finishProject != "p1" {
		t.Fatalf("finish rows = %+v %+v %q err=%v", finishStarted, finishFinished, finishProject, err)
	}
	if finishStarted["phase"] != "p1" || finishStarted["session"] != "fs" {
		t.Fatalf("started original fields = %+v", finishStarted)
	}
	if finishFinished["result"] != "blocked" || finishFinished["stage"] != "new" || finishFinished["diagnostic"] != "new" {
		t.Fatalf("latest finish by id = %+v", finishFinished)
	}
	latestFinished, err := l.LoadFinished("121212121212")
	if err != nil || latestFinished["stage"] != "new" {
		t.Fatalf("LoadFinished latest = %+v err=%v", latestFinished, err)
	}
}

func TestLedgerReviewQueriesAndPreviousOK(t *testing.T) {
	path := makeLedger(t)
	repo := "/tmp/ledger-repo"
	t0 := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa1", "p", "reviewer", "run-started", t0, map[string]any{
		"kind": "diff", "target": "feat/x", "repo": repo, "session": "s1",
	})
	// Finish recorded in another project still belongs to this review.
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa1", "p2", "reviewer", "run-finished", t0.Add(time.Second), map[string]any{
		"contract_status": "ok", "verdict": "approve",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa2", "p", "reviewer", "run-started", t0.Add(2*time.Second), map[string]any{
		"kind": "diff", "target": "feat/x", "repo": repo, "session": "s2",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa2", "p", "reviewer", "run-finished", t0.Add(3*time.Second), map[string]any{
		"contract_status": "missing",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa3", "p", "reviewer", "run-started", t0.Add(4*time.Second), map[string]any{
		"kind": "diff", "target": "feat/x", "repo": repo, "session": "s3",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa3", "p", "reviewer", "run-finished", t0.Add(5*time.Second), map[string]any{
		"contract_status": "ok", "verdict": "approve-with-changes",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa4", "p", "reviewer", "run-started", t0.Add(6*time.Second), map[string]any{
		"kind": "spec", "target": "feat/x", "repo": repo, "session": "s4",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa4", "p", "reviewer", "run-finished", t0.Add(7*time.Second), map[string]any{
		"contract_status": "ok", "verdict": "approve",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa5", "p", "reviewer", "run-started", t0.Add(8*time.Second), map[string]any{
		"kind": "diff", "target": "feat/other", "repo": repo, "session": "s5",
	})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa5", "p", "reviewer", "run-finished", t0.Add(9*time.Second), map[string]any{
		"contract_status": "ok", "verdict": "approve",
	})
	rebuildLedgerState(t, path)

	l, err := openRO(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()

	reviews, err := l.DiffReviewsForBranch("p", "feat/x")
	if err != nil {
		t.Fatal(err)
	}
	if len(reviews) != 3 {
		t.Fatalf("reviews = %+v", reviews)
	}
	if reviews[0].RunID != "aaaaaaaaaaa1" || reviews[0].Finished == nil || reviews[0].Finished["verdict"] != "approve" || reviews[0].FinishedTS.String != core.FormatTS(t0.Add(time.Second)) {
		t.Fatalf("cross-project finish review = %+v", reviews[0])
	}
	if reviews[1].RunID != "aaaaaaaaaaa2" || reviews[1].Finished == nil || reviews[1].Finished["contract_status"] != "missing" {
		t.Fatalf("non-ok review = %+v", reviews[1])
	}
	if reviews[2].RunID != "aaaaaaaaaaa3" || reviews[2].Finished == nil || reviews[2].Finished["verdict"] != "approve-with-changes" {
		t.Fatalf("terminal review = %+v", reviews[2])
	}

	prev, err := l.PreviousOKReview("p", "diff", "feat/x", "aaaaaaaaaaa3")
	if err != nil || prev != "aaaaaaaaaaa1" {
		t.Fatalf("PreviousOKReview excluding self = %q err=%v", prev, err)
	}
	prev, err = l.PreviousOKReview("p", "diff", "feat/x", "aaaaaaaaaaa2")
	if err != nil || prev != "aaaaaaaaaaa3" {
		t.Fatalf("PreviousOKReview newest ok = %q err=%v", prev, err)
	}
	latestReview, err := l.LatestDiffReview("p", repo, "feat/x")
	if err != nil || latestReview != "aaaaaaaaaaa3" {
		t.Fatalf("LatestDiffReview = %q err=%v", latestReview, err)
	}
}

func TestReviewerHeadMatchesAncestryAndLatestFinish(t *testing.T) {
	repo := t.TempDir()
	gitCmd(t, repo, "init", "-q", "-b", "main")
	if err := os.WriteFile(filepath.Join(repo, "a.txt"), []byte("one\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "add", ".")
	gitCmd(t, repo, "commit", "-qm", "base")
	baseSHA := gitCmd(t, repo, "rev-parse", "HEAD")
	if err := os.WriteFile(filepath.Join(repo, "b.txt"), []byte("two\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "add", ".")
	gitCmd(t, repo, "commit", "-qm", "second")
	headSHA := gitCmd(t, repo, "rev-parse", "HEAD")
	notAncestor := strings.Repeat("f", 40)

	path := makeLedger(t)
	t0 := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	// Older finish is an ancestor; newer finish by ID is not. The latest builder finish wins.
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa1", "p", "builder", "run-started", t0, map[string]any{"kind": "build"})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa1", "p", "builder", "run-finished", t0.Add(time.Second), map[string]any{"contract_status": "ok", "head_sha": baseSHA})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa1", "p", "builder", "run-finished", t0.Add(2*time.Second), map[string]any{"contract_status": "ok", "head_sha": notAncestor})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa2", "p", "builder", "run-started", t0, map[string]any{"kind": "build"})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa2", "p", "builder", "run-finished", t0.Add(time.Second), map[string]any{"contract_status": "ok", "head_sha": notAncestor})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa2", "p", "builder", "run-finished", t0.Add(2*time.Second), map[string]any{"contract_status": "ok", "head_sha": baseSHA})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa3", "p", "builder", "run-started", t0, map[string]any{"kind": "build"})
	insertRawLedgerEvent(t, path, "aaaaaaaaaaa3", "p", "builder", "run-finished", t0.Add(time.Second), map[string]any{"contract_status": "ok", "head_sha": notAncestor})
	rebuildLedgerState(t, path)

	e, _, _ := testEnv(t)
	if ReviewerHeadMatches(e, path, "aaaaaaaaaaa1", headSHA, repo) {
		t.Fatal("newer non-ancestor finish accepted")
	}
	if !ReviewerHeadMatches(e, path, "aaaaaaaaaaa2", headSHA, repo) {
		t.Fatal("newer ancestor finish rejected")
	}
	if !ReviewerHeadMatches(e, path, "aaaaaaaaaaa2", baseSHA, "") {
		t.Fatal("exact match rejected")
	}
	if ReviewerHeadMatches(e, path, "aaaaaaaaaaa2", headSHA+"0", repo) {
		t.Fatal("invalid expected head accepted")
	}
	if ReviewerHeadMatches(e, path, "aaaaaaaaaaa3", headSHA, repo) {
		t.Fatal("non-ancestor finish accepted")
	}
	if ReviewerHeadMatches(e, filepath.Join(t.TempDir(), "missing.db"), "aaaaaaaaaaa2", headSHA, repo) {
		t.Fatal("missing ledger matched")
	}
	incompatible := createCompatLedger(t, 20)
	if ReviewerHeadMatches(e, incompatible, compatRunID, headSHA, repo) {
		t.Fatal("incompatible ledger matched")
	}
}

func TestLedgerPointReadsDoNotReplayHistory(t *testing.T) {
	path := makeLedger(t)
	repo := "/tmp/ledger-repo"
	runID := "aaaaaaaaaaaa"
	t0 := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	headSHA := strings.Repeat("a", 40)
	insertLedgerEvent(t, path, runID, "p", "builder", "run-started", t0, map[string]any{
		"kind": "build", "repo": repo, "target": "feat/x", "session": "s",
	})
	insertLedgerEvent(t, path, runID, "p", "builder", "run-finished", t0.Add(time.Second), map[string]any{
		"contract_status": "ok", "result": "success", "head_sha": headSHA,
	})

	l, err := openRO(path)
	if err != nil {
		t.Fatal(err)
	}
	if started, err := l.LoadStarted(runID); err != nil || started == nil {
		_ = l.Close()
		t.Fatalf("seeded projection missing: %+v err=%v", started, err)
	}
	_ = l.Close()

	raw, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := raw.Exec("DELETE FROM workflow_run_state WHERE run_id = ?", runID); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if err := raw.Close(); err != nil {
		t.Fatal(err)
	}

	l, err = openRO(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()
	if started, err := l.LoadStarted(runID); err != nil || started != nil {
		t.Fatalf("LoadStarted replayed history: %+v err=%v", started, err)
	}
	if finished, err := l.LoadFinished(runID); err != nil || finished != nil {
		t.Fatalf("LoadFinished replayed history: %+v err=%v", finished, err)
	}
	if finished, err := l.HasFinished(runID); err != nil || finished {
		t.Fatalf("HasFinished replayed history: %v err=%v", finished, err)
	}
	if started, finished, project, err := l.BuilderRunRows(runID); err != nil || started != nil || finished != nil || project != "" {
		t.Fatalf("BuilderRunRows replayed history: %+v %+v %q err=%v", started, finished, project, err)
	}
	if role, payload, found, err := l.AnyStartedRow(runID); err != nil || found || role != "" || payload != nil {
		t.Fatalf("AnyStartedRow replayed history: %q %+v %v err=%v", role, payload, found, err)
	}
	e, _, _ := testEnv(t)
	if ReviewerHeadMatches(e, path, runID, headSHA, "") {
		t.Fatal("ReviewerHeadMatches replayed history")
	}
}
