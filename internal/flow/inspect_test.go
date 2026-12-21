package flow

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	jaxdb "github.com/rafachavantes/jax-os/internal/db"
)

func makeLedger(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "jaxos.db")
	handle, err := jaxdb.OpenFile(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

var eventSeq int

func insertEvent(t *testing.T, dbPath, runID, project, role, kind string, payload map[string]any) {
	t.Helper()
	eventSeq++
	handle, err := jaxdb.OpenFile(context.Background(), dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	run := runID
	if _, err := jaxdb.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		RunID: &run, Project: project, Role: role, Type: kind,
		Source: "deterministic", Emitter: "wrapper", Payload: payload,
	}, false, false, time.Now().Add(time.Duration(eventSeq)*time.Millisecond).UTC()); err != nil && err.Error() != jaxdb.RunAlreadyFinished {
		t.Fatal(err)
	}
}

func mustRunStatus(t *testing.T, e *Env, runID string) string {
	t.Helper()
	got, err := RunStatus(e, runID)
	if err != nil {
		t.Fatalf("RunStatus(%s): %v", runID, err)
	}
	return got
}

func writeManifest(t *testing.T, repo, runID string, manifest map[string]any) {
	t.Helper()
	dir := filepath.Join(repo, ".local", "runs", runID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestRunStatusStates(t *testing.T) {
	e, _, _ := testEnv(t)
	if got := mustRunStatus(t, e, "aaaaaaaaaaaa"); got != "unknown" {
		t.Fatalf("unknown = %q", got)
	}
	e.DBPath = makeLedger(t)
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", "p", "builder", "run-started", map[string]any{"session": "sess"})

	e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 1 && argv[1] == "has-session" {
			return RunResult{Code: 1}
		}
		return RunResult{}
	}
	if got := mustRunStatus(t, e, "bbbbbbbbbbbb"); got != "dead" {
		t.Fatalf("dead = %q", got)
	}
	e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 1 && argv[1] == "has-session" {
			return RunResult{Code: 0}
		}
		return RunResult{}
	}
	if got := mustRunStatus(t, e, "bbbbbbbbbbbb"); got != "running" {
		t.Fatalf("running = %q", got)
	}

	insertEvent(t, e.DBPath, "cccccccccccc", "p", "builder", "run-started", map[string]any{"session": "s"})
	insertEvent(t, e.DBPath, "cccccccccccc", "p", "builder", "run-finished", map[string]any{
		"contract_status": "ok", "result": "failure", "stage": "verify", "diagnostic": "boom",
	})
	if got := mustRunStatus(t, e, "cccccccccccc"); got != "finished(failure) · verify — boom" {
		t.Fatalf("failure = %q", got)
	}

	insertEvent(t, e.DBPath, "dddddddddddd", "p", "builder", "run-started", map[string]any{"session": "s"})
	insertEvent(t, e.DBPath, "dddddddddddd", "p", "builder", "run-finished", map[string]any{
		"contract_status": "interrupted", "result": "failure", "stage": "runtime", "diagnostic": "sigterm",
	})
	if got := mustRunStatus(t, e, "dddddddddddd"); got != "finished(interrupted) · runtime — sigterm" {
		t.Fatalf("interrupted = %q", got)
	}

	insertEvent(t, e.DBPath, "eeeeeeeeeeee", "p", "builder", "run-started", map[string]any{"session": "s"})
	insertEvent(t, e.DBPath, "eeeeeeeeeeee", "p", "builder", "run-finished", map[string]any{"contract_status": "cancelled"})
	if got := mustRunStatus(t, e, "eeeeeeeeeeee"); got != "finished(cancelled)" {
		t.Fatalf("cancelled = %q", got)
	}

	insertEvent(t, e.DBPath, "ffffffffffff", "p", "reviewer", "run-started", map[string]any{"session": "s"})
	insertEvent(t, e.DBPath, "ffffffffffff", "p", "reviewer", "run-finished", map[string]any{
		"contract_status": "missing", "stage": "report", "diagnostic": "none",
	})
	if got := mustRunStatus(t, e, "ffffffffffff"); got != "finished(no verdict, report missing) · report — none" {
		t.Fatalf("reviewer missing = %q", got)
	}

	insertEvent(t, e.DBPath, "111111111111", "p", "builder", "run-started", map[string]any{"session": "s"})
	insertEvent(t, e.DBPath, "111111111111", "p", "builder", "run-finished", map[string]any{
		"contract_status": "ok", "reason": "crash", "exit_code": float64(7),
	})
	if got := mustRunStatus(t, e, "111111111111"); !strings.Contains(got, "finished(failed: crash, exit 7)") {
		t.Fatalf("legacy = %q", got)
	}
}

func TestRunStatusDiffChain(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	root := "aaaaaaaaaaaa"
	mid := "bbbbbbbbbbbb"
	head := "cccccccccccc"
	writeManifest(t, repo, root, map[string]any{"kind": "diff", "base_sha": strings.Repeat("1", 40), "head_sha": strings.Repeat("2", 40)})
	writeManifest(t, repo, mid, map[string]any{"kind": "diff", "base_sha": strings.Repeat("2", 40), "head_sha": strings.Repeat("3", 40), "since_review_run_id": root})
	writeManifest(t, repo, head, map[string]any{"kind": "diff", "base_sha": strings.Repeat("3", 40), "head_sha": strings.Repeat("4", 40), "since_review_run_id": mid})
	insertEvent(t, e.DBPath, root, "p", "reviewer", "run-started", map[string]any{"kind": "diff", "target": "b", "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, root, "p", "reviewer", "run-finished", map[string]any{"contract_status": "ok", "verdict": "approve"})
	insertEvent(t, e.DBPath, mid, "p", "reviewer", "run-started", map[string]any{"kind": "diff", "target": "b", "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, mid, "p", "reviewer", "run-finished", map[string]any{"contract_status": "ok", "verdict": "reject"})
	insertEvent(t, e.DBPath, head, "p", "reviewer", "run-started", map[string]any{"kind": "diff", "target": "b", "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, head, "p", "reviewer", "run-finished", map[string]any{"contract_status": "ok", "verdict": "approve"})

	got := mustRunStatus(t, e, head)
	lines := strings.Split(got, "\n")
	if len(lines) < 4 || lines[0] != "chain:" {
		t.Fatalf("chain block = %q", got)
	}
	if !strings.HasPrefix(lines[1], "  "+root+" 111111111111..222222222222 approve") {
		t.Fatalf("root line = %q", lines[1])
	}
	if !strings.Contains(lines[2], "[since "+root+"]") {
		t.Fatalf("mid line = %q", lines[2])
	}
	if !strings.Contains(lines[3], "approve") {
		t.Fatalf("head line = %q", lines[3])
	}
}

func TestRunResultRefusalsAndDiagnostics(t *testing.T) {
	e, out, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	project := "proj"
	target := "feat/x"
	runID := "aaaaaaaaaaaa"
	root := filepath.Join(e.AllowlistRoot, project+"-"+strings.ReplaceAll(target, "/", "-"))
	insertEvent(t, e.DBPath, runID, project, "builder", "run-started", map[string]any{"target": target, "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, runID, project, "builder", "run-finished", map[string]any{
		"contract_status": "ok", "result": "success",
		"report_path": filepath.Join(root, ".local", "reports", runID+".md"),
		"reason":      "crash", "exit_code": float64(3), "tail": "trace", "tally": "3/4 rounds",
	})
	if _, err := RunResultCmd(e, runID); err == nil {
		t.Fatal("missing report accepted")
	} else if r, _ := asRefusal(err); r.Code != "report-missing" {
		t.Fatalf("code = %s", r.Code)
	}
	if !strings.Contains(out.String(), "reason: crash") || !strings.Contains(out.String(), "3/4 rounds") {
		t.Fatalf("diagnostics/tally not pre-flushed: %q", out.String())
	}

	// path-outside-allowlist must precede report-missing.
	outside := filepath.Join(t.TempDir(), "missing")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, ".local")); err != nil {
		t.Fatal(err)
	}
	if _, err := RunResultCmd(e, runID); err == nil {
		t.Fatal("outside accepted")
	} else if r, _ := asRefusal(err); r.Code != "path-outside-allowlist" {
		t.Fatalf("code = %s", r.Code)
	}

	// report-path-mismatch is checked before resolving anything.
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", project, "builder", "run-started", map[string]any{"target": target, "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", project, "builder", "run-finished", map[string]any{
		"contract_status": "ok", "result": "success", "report_path": filepath.Join(root, ".local", "reports", "other.md"),
	})
	if _, err := RunResultCmd(e, "bbbbbbbbbbbb"); err == nil {
		t.Fatal("mismatch accepted")
	} else if r, _ := asRefusal(err); r.Code != "report-path-mismatch" {
		t.Fatalf("code = %s", r.Code)
	}
}

// A run with a run-started row and no terminal row is still running: result must
// say so instead of claiming the run does not exist.
func TestRunResultRefusesRunningRun(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	insertEvent(t, e.DBPath, "cccccccccccc", "proj", "reviewer", "run-started", map[string]any{"kind": "spec", "session": "s"})
	for runID, want := range map[string]string{"cccccccccccc": "run-not-finished", "dddddddddddd": "unknown-run"} {
		_, err := RunResultCmd(e, runID)
		if r, ok := asRefusal(err); !ok || r.Code != want {
			t.Fatalf("%s: err = %v, want %s", runID, err, want)
		}
	}
}

func TestRunResultCancelledInterruptedAndReport(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-finished", map[string]any{"contract_status": "cancelled", "summary": "by claude"})
	got, err := RunResultCmd(e, "aaaaaaaaaaaa")
	if err != nil || got != "cancelled — by claude" {
		t.Fatalf("cancelled = %q %v", got, err)
	}
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", "p", "builder", "run-finished", map[string]any{"contract_status": "interrupted", "result": "failure", "stage": "runtime", "diagnostic": "sigterm"})
	got, err = RunResultCmd(e, "bbbbbbbbbbbb")
	if err != nil || !strings.Contains(got, "interrupted — failure · runtime — sigterm") {
		t.Fatalf("interrupted = %q %v", got, err)
	}

	runID := "cccccccccccc"
	root := filepath.Join(e.AllowlistRoot, "p-b")
	writeDir := filepath.Join(root, ".local", "reports")
	if err := os.MkdirAll(writeDir, 0o755); err != nil {
		t.Fatal(err)
	}
	report := filepath.Join(writeDir, runID+".md")
	if err := os.WriteFile(report, []byte("# report\nbody\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s"})
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-finished", map[string]any{"contract_status": "ok", "result": "success", "report_path": report})
	got, err = RunResultCmd(e, runID)
	if err != nil || got != report+"\n# report\nbody\n" {
		t.Fatalf("report = %q %v", got, err)
	}
}

func TestRunResultReviewerSameRuntimePrintsNoFallbackLine(t *testing.T) {
	e, out, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	runID := "aaaaaaaaaaaa"
	insertEvent(t, e.DBPath, runID, "p", "reviewer", "run-started", map[string]any{
		"kind": "spec", "repo": repo, "session": "s", "caller": "claude", "runtime": "claude",
	})
	reportDir := filepath.Join(repo, ".local", "reports")
	if err := os.MkdirAll(reportDir, 0o755); err != nil {
		t.Fatal(err)
	}
	reportPath := filepath.Join(reportDir, runID+".md")
	if err := os.WriteFile(reportPath, []byte("# report\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	insertEvent(t, e.DBPath, runID, "p", "reviewer", "run-finished", map[string]any{
		"contract_status": "ok", "verdict": "approve", "report_path": reportPath,
	})
	got, err := RunResultCmd(e, runID)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out.String(), "reviewer_runtime:") || strings.Contains(out.String(), "(fallback") {
		t.Fatalf("fallback line printed: %q", out.String())
	}
	if !strings.Contains(got, "# report") {
		t.Fatalf("report = %q", got)
	}
}

func TestRunCancelWorkerWinsSpoolWinsSynthetic(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s", "caller": "claude", "phase": "ph"})
	e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 0 && argv[0] == "tmux" {
			insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-finished", map[string]any{"contract_status": "ok", "result": "success", "stage": "verify", "diagnostic": "ok"})
		}
		return RunResult{}
	}
	got, err := RunCancel(e, "aaaaaaaaaaaa")
	if err != nil || got != "finalized by worker — success · verify — ok" {
		t.Fatalf("worker-wins = %q %v", got, err)
	}

	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s", "caller": "claude"})
	runDir := filepath.Join(repo, ".local", "runs", "bbbbbbbbbbbb")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	spool := filepath.Join(runDir, "finished.json")
	spoolEvent, _ := json.Marshal(map[string]any{"type": "run-finished", "payload": map[string]any{"contract_status": "ok", "result": "success", "stage": "verify", "diagnostic": "spooled"}})
	if err := os.WriteFile(spool, spoolEvent, 0o644); err != nil {
		t.Fatal(err)
	}
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	got, err = RunCancel(e, "bbbbbbbbbbbb")
	if err != nil || got != "finalized from spool — success · verify — spooled" {
		t.Fatalf("spool-wins = %q %v", got, err)
	}
	if _, err := os.Stat(spool); !os.IsNotExist(err) {
		t.Fatal("spool not removed")
	}

	insertEvent(t, e.DBPath, "cccccccccccc", "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s", "caller": "claude", "phase": "ph"})
	posted = nil
	got, err = RunCancel(e, "cccccccccccc")
	if err != nil || got != "cancelled" {
		t.Fatalf("synthetic = %q %v", got, err)
	}
	if len(posted) != 1 {
		t.Fatalf("posted %d events", len(posted))
	}
	payload := posted[0]["payload"].(map[string]any)
	if payload["contract_status"] != "cancelled" || posted[0]["type"] != "run-finished" {
		t.Fatalf("synthetic payload = %#v", posted[0])
	}
}

func TestRunCancelIgnoresSymlinkedAndFIFOSpool(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	for i, runID := range []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"} {
		insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{"target": "b" + string(rune('1'+i)), "repo": repo, "session": "s", "caller": "claude"})
	}
	runDir := filepath.Join(repo, ".local", "runs")
	target := filepath.Join(t.TempDir(), "real-finished.json")
	body, _ := json.Marshal(map[string]any{"type": "run-finished", "payload": map[string]any{"contract_status": "ok", "result": "success"}})
	if err := os.WriteFile(target, body, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(runDir, "aaaaaaaaaaaa"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, filepath.Join(runDir, "aaaaaaaaaaaa", "finished.json")); err != nil {
		t.Fatal(err)
	}
	e.Run = func([]string, string) RunResult { return RunResult{} }
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": true}, nil
	}
	if got, err := RunCancel(e, "aaaaaaaaaaaa"); err != nil || got != "cancelled" {
		t.Fatalf("symlink spool = %q %v", got, err)
	}
	if data, err := os.ReadFile(target); err != nil || string(data) != string(body) {
		t.Fatal("symlink target changed")
	}

	fifoDir := filepath.Join(runDir, "bbbbbbbbbbbb")
	if err := os.MkdirAll(fifoDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(filepath.Join(fifoDir, "finished.json"), 0o600); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		if got, err := RunCancel(e, "bbbbbbbbbbbb"); err != nil || got != "cancelled" {
			t.Errorf("fifo spool = %q %v", got, err)
		}
	}()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("cancel hung on FIFO")
	}
}

func TestRunCancelSpoolRejectedPreservesSpool(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	runID := "aaaaaaaaaaaa"
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{"target": "b", "repo": repo, "session": "s", "caller": "claude"})
	runDir := filepath.Join(repo, ".local", "runs", runID)
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	spool := filepath.Join(runDir, "finished.json")
	if err := os.WriteFile(spool, []byte(`{"type":"run-finished","payload":{"contract_status":"ok","result":"success"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	e.Run = func([]string, string) RunResult { return RunResult{} }
	calls := 0
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		calls++
		return 200, map[string]any{"ok": false, "error": "nope"}, nil
	}
	_, err := RunCancel(e, runID)
	r, ok := asRefusal(err)
	if !ok || r.Code != "hub-rejected: 200 nope" {
		t.Fatalf("err = %#v", err)
	}
	if calls != 1 {
		t.Fatalf("posts = %d; synthetic posted after refusal", calls)
	}
	if _, err := os.Stat(spool); err != nil {
		t.Fatal("spool was deleted on rejection")
	}
}

func TestRunWaitPrioritiesAndRefusals(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	session := "00000000-0000-4000-8000-000000000001"
	runID := "aaaaaaaaaaaa"
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{
		"kind": "build", "repo": repo, "caller_session": session,
	})
	callbacks := filepath.Join(e.JaxosHome, "callbacks")
	sessionDir := filepath.Join(callbacks, session)
	if err := os.MkdirAll(sessionDir, 0o755); err != nil {
		t.Fatal(err)
	}
	line := filepath.Join(sessionDir, runID+".line")
	if err := os.WriteFile(line, []byte("[JAXFLOW] line first\nsecond\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := RunWait(e, runID, 50*time.Millisecond)
	if err != nil || got != "[JAXFLOW] line first" {
		t.Fatalf("line = %q %v", got, err)
	}
	if _, err := os.Stat(line); !os.IsNotExist(err) {
		t.Fatal("line not unlinked")
	}

	insertEvent(t, e.DBPath, runID, "p", "builder", "run-finished", map[string]any{"contract_status": "ok", "result": "success", "report_path": "/r.md"})
	got, err = RunWait(e, runID, 50*time.Millisecond)
	if err != nil || !strings.Contains(got, "finished — success") || !strings.Contains(got, " — /r.md") || strings.Contains(got, "(fallback") {
		t.Fatalf("db finished = %q %v", got, err)
	}

	// No DB row: spool fallback with ledger pending.
	repo2 := filepath.Join(e.AllowlistRoot, "repo2")
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", "p", "builder", "run-started", map[string]any{"kind": "build", "repo": repo2, "caller_session": session})
	runDir := filepath.Join(repo2, ".local", "runs", "bbbbbbbbbbbb")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runDir, "finished.json"), []byte(`{"type":"run-finished","payload":{"contract_status":"ok","result":"success","report_path":"/s.md"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = RunWait(e, "bbbbbbbbbbbb", 50*time.Millisecond)
	if err != nil || !strings.Contains(got, "ledger pending") {
		t.Fatalf("spool fallback = %q %v", got, err)
	}

	if _, err := RunWait(e, "not-a-run", 10*time.Millisecond); err == nil {
		t.Fatal("bad run id accepted")
	} else if r, _ := asRefusal(err); r.Code != "run-id-invalid" {
		t.Fatalf("code = %s", r.Code)
	}
	if _, err := RunWait(e, "cccccccccccc", 10*time.Millisecond); err == nil {
		t.Fatal("unknown run accepted")
	} else if r, _ := asRefusal(err); r.Code != "unknown-run" {
		t.Fatalf("code = %s", r.Code)
	}
}

func TestRunWaitRejectsSymlinksAndFIFO(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	session := "00000000-0000-4000-8000-000000000002"
	insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-started", map[string]any{"kind": "build", "repo": repo, "caller_session": session})
	callbacks := filepath.Join(e.JaxosHome, "callbacks")
	realCallbacks := filepath.Join(t.TempDir(), "real-callbacks")
	if err := os.MkdirAll(filepath.Join(realCallbacks, session), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(realCallbacks, session, "aaaaaaaaaaaa.line"), []byte("evil"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(callbacks), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(realCallbacks, callbacks); err != nil {
		t.Fatal(err)
	}
	got, err := RunWait(e, "aaaaaaaaaaaa", 10*time.Millisecond)
	if err != nil || !strings.Contains(got, "wait expired") {
		t.Fatalf("symlinked callbacks root = %q %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(realCallbacks, session, "aaaaaaaaaaaa.line")); err != nil {
		t.Fatal("symlinked line was consumed")
	}

	// A FIFO line is skipped; the DB row then resolves the wait.
	if err := os.Remove(callbacks); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(callbacks, session), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(filepath.Join(callbacks, session, "aaaaaaaaaaaa.line"), 0o600); err != nil {
		t.Fatal(err)
	}
	insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-finished", map[string]any{"contract_status": "ok", "result": "success"})
	done := make(chan string, 1)
	go func() {
		line, _ := RunWait(e, "aaaaaaaaaaaa", 50*time.Millisecond)
		done <- line
	}()
	select {
	case line := <-done:
		if !strings.Contains(line, "finished — success") {
			t.Fatalf("fifo line = %q", line)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("wait hung on FIFO")
	}
}

func TestWaitAndCancelRejectOutsideParentSymlinkSpool(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	if err := os.MkdirAll(filepath.Join(repo, ".local"), 0o755); err != nil {
		t.Fatal(err)
	}
	outsideRuns := filepath.Join(t.TempDir(), "outside-runs")
	runID := "dddddddddddd"
	outsideRunDir := filepath.Join(outsideRuns, runID)
	if err := os.MkdirAll(outsideRunDir, 0o755); err != nil {
		t.Fatal(err)
	}
	outsideSpool := filepath.Join(outsideRunDir, "finished.json")
	spoolBody := `{"type":"run-finished","payload":{"contract_status":"ok","result":"success","diagnostic":"leaked-outside","report_path":"/outside/secret.md"}}`
	if err := os.WriteFile(outsideSpool, []byte(spoolBody), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsideRuns, filepath.Join(repo, ".local", "runs")); err != nil {
		t.Fatal(err)
	}

	session := "00000000-0000-4000-8000-000000000003"
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{
		"kind": "build", "repo": repo, "caller_session": session, "caller": "claude", "session": "s", "target": "feat/x",
	})

	// wait must never read outside finished.json; it must expire instead.
	got, err := RunWait(e, runID, 15*time.Millisecond)
	if err != nil {
		t.Fatalf("RunWait err = %v", err)
	}
	if !strings.Contains(got, "wait expired") || strings.Contains(got, "leaked-outside") || strings.Contains(got, "/outside/secret.md") {
		t.Fatalf("RunWait escaped allowlist via .local/runs symlink: %q", got)
	}

	// cancel must never read or delete outside finished.json; it must post synthetic cancelled.
	e.Run = func([]string, string) RunResult { return RunResult{} }
	var posted []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}
	got, err = RunCancel(e, runID)
	if err != nil || got != "cancelled" {
		t.Fatalf("RunCancel = %q %v, want cancelled", got, err)
	}
	if len(posted) != 1 {
		t.Fatalf("posted = %d, want 1", len(posted))
	}
	if payload, _ := posted[0]["payload"].(map[string]any); payload["contract_status"] != "cancelled" {
		t.Fatalf("RunCancel posted spooled payload from outside allowlist: %#v", posted[0])
	}
	if data, err := os.ReadFile(outsideSpool); err != nil || string(data) != spoolBody {
		t.Fatalf("outside spool altered or removed: err=%v data=%q", err, data)
	}
}

func TestRunCancelTmuxTargetAndEmptySession(t *testing.T) {
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	var runs [][]string
	var posted []map[string]any
	e.Run = func(argv []string, _ string) RunResult {
		runs = append(runs, slices.Clone(argv))
		return RunResult{}
	}
	e.Post = func(_ string, payload any) (int, map[string]any, error) {
		posted = append(posted, payload.(map[string]any))
		return 200, map[string]any{"ok": true}, nil
	}

	insertEvent(t, e.DBPath, "aaaaaaaaaaaa", "p", "builder", "run-started", map[string]any{"target": "b1", "repo": repo, "session": "s", "caller": "claude"})
	if got, err := RunCancel(e, "aaaaaaaaaaaa"); err != nil || got != "cancelled" {
		t.Fatalf("named session = %q %v", got, err)
	}
	if len(runs) != 1 || !slices.Equal(runs[0], []string{"tmux", "kill-session", "-t", "=s"}) {
		t.Fatalf("tmux argv = %#v, want [tmux kill-session -t =s]", runs)
	}

	runs, posted = nil, nil
	insertEvent(t, e.DBPath, "bbbbbbbbbbbb", "p", "builder", "run-started", map[string]any{"target": "b2", "repo": repo, "session": "", "caller": "claude"})
	if got, err := RunCancel(e, "bbbbbbbbbbbb"); err != nil || got != "cancelled" {
		t.Fatalf("empty session = %q %v", got, err)
	}
	if len(runs) != 0 || len(posted) != 1 || posted[0]["type"] != "run-finished" || posted[0]["payload"].(map[string]any)["contract_status"] != "cancelled" {
		t.Fatalf("empty session runs=%#v posted=%#v", runs, posted)
	}
}

func seedCancelPostEnv(t *testing.T, withSpool bool) (*Env, string) {
	t.Helper()
	e, _, _ := testEnv(t)
	e.DBPath = makeLedger(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	runID := "aaaaaaaaaaaa"
	insertEvent(t, e.DBPath, runID, "p", "builder", "run-started", map[string]any{
		"target": "b", "repo": repo, "session": "s", "caller": "claude", "phase": "ph",
	})
	e.Run = func([]string, string) RunResult { return RunResult{} }
	if withSpool {
		runDir := filepath.Join(repo, ".local", "runs", runID)
		if err := os.MkdirAll(runDir, 0o755); err != nil {
			t.Fatal(err)
		}
		spoolEvent, _ := json.Marshal(map[string]any{
			"type":    "run-finished",
			"payload": map[string]any{"contract_status": "ok", "result": "success", "stage": "verify", "diagnostic": "spooled"},
		})
		if err := os.WriteFile(filepath.Join(runDir, "finished.json"), spoolEvent, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return e, runID
}

func cancelSpoolPath(e *Env, runID string) string {
	return filepath.Join(e.AllowlistRoot, "repo", ".local", "runs", runID, "finished.json")
}

func TestRunCancelPostTransportFailureHintSanitized(t *testing.T) {
	branches := []struct {
		name    string
		spooled bool
	}{{"spooled", true}, {"direct", false}}
	for _, branch := range branches {
		for _, tc := range postTransportCases() {
			t.Run(branch.name+"/"+tc.name, func(t *testing.T) {
				e, runID := seedCancelPostEnv(t, branch.spooled)
				out, errb := captureStreams(e)
				stubPostTransport(t, e, tc)
				_, err := RunCancel(e, runID)
				if err == nil {
					t.Fatal("cancel accepted a transport failure")
				}
				assertTransportRefusal(t, e, out, errb, err, tc.wantTarget, tc.wantKind, tc.secrets...)
				if out.String() != "" {
					t.Fatalf("stdout = %q", out.String())
				}
				if branch.spooled {
					if _, statErr := os.Stat(cancelSpoolPath(e, runID)); statErr != nil {
						t.Fatalf("spool was not retained: %v", statErr)
					}
				}
			})
		}
	}
}

func TestRunCancelPostResponseHandling(t *testing.T) {
	t.Run("spooled 409 removes spool", func(t *testing.T) {
		e, runID := seedCancelPostEnv(t, true)
		out, errb := captureStreams(e)
		postCalls := 0
		e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 409, nil, nil
		}
		got, err := RunCancel(e, runID)
		if err != nil || got != "finalized from spool — success · verify — spooled" {
			t.Fatalf("cancel = %q, %v", got, err)
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d", postCalls)
		}
		if _, statErr := os.Stat(cancelSpoolPath(e, runID)); !os.IsNotExist(statErr) {
			t.Fatalf("spool survived 409 delivery: %v", statErr)
		}
		if out.String() != "" || errb.String() != "" {
			t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
		}
	})
	t.Run("direct 409 already finished", func(t *testing.T) {
		e, runID := seedCancelPostEnv(t, false)
		out, errb := captureStreams(e)
		postCalls := 0
		e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 409, nil, nil
		}
		_, err := RunCancel(e, runID)
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "already-finished" || refusal.Hint != "" {
			t.Fatalf("refusal = %#v", refusal)
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d", postCalls)
		}
		if code := failRefusal(e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if out.String() != "" || errb.String() != "already-finished\n" {
			t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
		}
	})
	responseCases := []struct {
		name      string
		spooled   bool
		status    int
		decoded   map[string]any
		wantCode  string
		keepSpool bool
	}{
		{"spooled 5xx keeps spool", true, 503, map[string]any{"ok": false, "error": "down"}, "hub-rejected: 503 down", true},
		{"direct 5xx rejected", false, 503, map[string]any{"ok": false, "error": "down"}, "hub-rejected: 503 down", false},
		{"spooled unsuccessful keeps spool", true, 200, map[string]any{"ok": false, "error": "nope"}, "hub-rejected: 200 nope", true},
		{"direct unsuccessful rejected", false, 200, map[string]any{"ok": false, "error": "nope"}, "hub-rejected: 200 nope", false},
	}
	for _, tc := range responseCases {
		t.Run(tc.name, func(t *testing.T) {
			e, runID := seedCancelPostEnv(t, tc.spooled)
			out, errb := captureStreams(e)
			postCalls := 0
			e.Post = func(string, any) (int, map[string]any, error) {
				postCalls++
				return tc.status, tc.decoded, nil
			}
			_, err := RunCancel(e, runID)
			refusal, ok := asRefusal(err)
			if !ok || refusal.Code != tc.wantCode || refusal.Hint != "" {
				t.Fatalf("refusal = %#v, want code %q", refusal, tc.wantCode)
			}
			if postCalls != 1 {
				t.Fatalf("post calls = %d, want 1 (no retry)", postCalls)
			}
			if code := failRefusal(e, err); code != REFUSED {
				t.Fatalf("code = %d", code)
			}
			if out.String() != "" || errb.String() != tc.wantCode+"\n" {
				t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
			}
			_, statErr := os.Stat(cancelSpoolPath(e, runID))
			if tc.keepSpool {
				if statErr != nil {
					t.Fatalf("spool was not retained: %v", statErr)
				}
			} else if !os.IsNotExist(statErr) {
				t.Fatalf("unexpected spool: %v", statErr)
			}
		})
	}
}
