package flow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func waitForFile(t *testing.T, path string, timeout time.Duration) bool {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return true
		}
		time.Sleep(10 * time.Millisecond)
	}
	return false
}

func TestRunChildWritesAndRemovesChildPID(t *testing.T) {
	e, _, _ := testEnv(t)
	work := t.TempDir()
	prompt := filepath.Join(work, "prompt.txt")
	if err := os.WriteFile(prompt, []byte("prompt"), 0o600); err != nil {
		t.Fatal(err)
	}
	pidPath := filepath.Join(work, "child.pid")
	logPath := filepath.Join(work, "child.log")
	done := make(chan childResult, 1)
	go func() {
		done <- runChild(e, childSpec{
			argv: []string{"sh", "-c", "sleep 0.3"}, cwd: work, env: os.Environ(),
			promptPath: prompt, logPath: logPath, pidPath: pidPath,
		})
	}()
	if !waitForFile(t, pidPath, 3*time.Second) {
		t.Fatal("child.pid was not written")
	}
	raw, err := os.ReadFile(pidPath)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || pid <= 0 {
		t.Fatalf("pid file = %q", raw)
	}
	if err := unix.Kill(pid, 0); err != nil {
		t.Fatalf("live child not addressable: %v", err)
	}
	result := <-done
	if result.status != "ok" {
		t.Fatalf("status = %s", result.status)
	}
	if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
		t.Fatal("child.pid survived a clean exit")
	}
}

func TestRunChildPublicationFailureKillsChild(t *testing.T) {
	e, _, _ := testEnv(t)
	work := t.TempDir()
	prompt := filepath.Join(work, "prompt.txt")
	if err := os.WriteFile(prompt, []byte("prompt"), 0o600); err != nil {
		t.Fatal(err)
	}
	pidPath := filepath.Join(work, "child.pid")
	var publishedPID int
	e.ChildPIDWrite = func(path string, pid int) error {
		publishedPID = pid
		return fmt.Errorf("injected publication failure")
	}
	started := time.Now()
	result := runChild(e, childSpec{
		argv: []string{"sh", "-c", "sleep 5"}, cwd: work, env: os.Environ(),
		promptPath: prompt, logPath: filepath.Join(work, "child.log"), pidPath: pidPath,
	})
	if result.status != "pid-failed" {
		t.Fatalf("status = %s", result.status)
	}
	if time.Since(started) > 3*time.Second {
		t.Fatalf("publication failure took %v", time.Since(started))
	}
	if publishedPID <= 0 {
		t.Fatal("pid was never handed to the publisher")
	}
	if err := unix.Kill(publishedPID, 0); err == nil {
		t.Fatalf("child %d survived publication failure", publishedPID)
	}
	if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
		t.Fatal("child.pid artifact left behind")
	}
	entries, _ := os.ReadDir(work)
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), "child.pid.") {
			t.Fatalf("temp artifact left behind: %s", entry.Name())
		}
	}
}

func TestRunChildSignalTeardownSingleEntry(t *testing.T) {
	e, _, _ := testEnv(t)
	var mu sync.Mutex
	var events []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		if event, ok := payload.(map[string]any); ok {
			mu.Lock()
			events = append(events, event)
			mu.Unlock()
		}
		return 200, map[string]any{"ok": true}, nil
	}
	controlRepo := t.TempDir()
	work := t.TempDir()
	prompt := filepath.Join(work, "prompt.txt")
	if err := os.WriteFile(prompt, []byte("prompt"), 0o600); err != nil {
		t.Fatal(err)
	}
	runID := "aaaaaaaaaaaa"
	logPath := filepath.Join(controlRepo, ".local", "runs", runID, "child.log")
	if err := os.MkdirAll(filepath.Dir(logPath), 0o700); err != nil {
		t.Fatal(err)
	}
	sessionID := "11111111-1111-4111-8111-111111111111"
	manifest := map[string]any{
		"run_id": runID, "project": "proj", "kind": "diff", "caller": "claude",
		"caller_session": sessionID, "no_callback": false,
	}
	ctx := &workerSignalContext{
		e: e, manifest: manifest, role: "reviewer", kind: "diff", outcome: "no verdict",
		phase: "p1", runID: runID, project: "proj", spoolRepo: controlRepo, logPath: logPath,
	}
	pidPath := filepath.Join(filepath.Dir(logPath), "child.pid")
	done := make(chan childResult, 1)
	go func() {
		done <- runChild(e, childSpec{
			argv: []string{"sh", "-c", "printf 'API_KEY=supersecretvalue\\n'; sleep 5"}, cwd: work, env: os.Environ(),
			promptPath: prompt, logPath: logPath, pidPath: pidPath, signalContext: ctx,
		})
	}()
	if !waitForFile(t, pidPath, 3*time.Second) {
		t.Fatal("child.pid was not written")
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if info, err := os.Stat(logPath); err == nil && info.Size() > 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatal(err)
	}
	select {
	case result := <-done:
		if result.status != "terminated" {
			t.Fatalf("status = %s", result.status)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("signal teardown deadlocked")
	}
	if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
		t.Fatal("child.pid survived teardown")
	}
	logBytes, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatalf("read child.log: %v", err)
	}
	if strings.Contains(string(logBytes), "supersecretvalue") || !strings.Contains(string(logBytes), "[REDACTED]") {
		t.Fatalf("child.log was not redacted on signal teardown: %q", string(logBytes))
	}
	mu.Lock()
	defer mu.Unlock()
	finished := 0
	for _, event := range events {
		if strValue(event, "type") == "run-finished" {
			finished++
			payload, _ := event["payload"].(map[string]any)
			if strValue(payload, "contract_status") != "interrupted" {
				t.Fatalf("payload = %+v", payload)
			}
		}
	}
	if finished != 1 {
		t.Fatalf("run-finished events = %d", finished)
	}
	if _, err := os.Stat(filepath.Join(controlRepo, ".local", "runs", runID, "finished.json")); !os.IsNotExist(err) {
		t.Fatal("delivered spool survived")
	}
	cbDir := filepath.Join(e.CallbacksRoot, sessionID)
	cbEntries, err := os.ReadDir(cbDir)
	if err != nil {
		t.Fatalf("read callback dir: %v", err)
	}
	lineFiles := 0
	for _, entry := range cbEntries {
		if strings.HasSuffix(entry.Name(), ".line") {
			lineFiles++
		}
	}
	if lineFiles != 1 {
		t.Fatalf(".line callback files = %d (entries=%v)", lineFiles, cbEntries)
	}
	cbContent, err := os.ReadFile(filepath.Join(cbDir, runID+".line"))
	if err != nil {
		t.Fatalf("read callback .line: %v", err)
	}
	if !strings.Contains(string(cbContent), "[JAXFLOW] diff "+runID+" finished") {
		t.Fatalf("callback line = %q", string(cbContent))
	}
}

func TestChildLogRollingTruncationAndRedaction(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "child.log")
	capture, err := newChildLogCapture(path, 10, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := capture.writeChunk([]byte("0123456789ABCDEFGHIJ")); err != nil {
		t.Fatal(err)
	}
	text, err := capture.finalize()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "[jaxflow: 5 bytes omitted]") || !strings.HasSuffix(strings.TrimSpace(text), "FGHIJ") {
		t.Fatalf("rolling log = %q", text)
	}
	redactedPath := filepath.Join(dir, "redacted.log")
	redacted, err := newChildLogCapture(redactedPath, 1024, 1024)
	if err != nil {
		t.Fatal(err)
	}
	if err := redacted.writeChunk([]byte("API_KEY=supersecretvalue\n")); err != nil {
		t.Fatal(err)
	}
	text, err = redacted.finalize()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(text, "supersecretvalue") || !strings.Contains(text, "[REDACTED]") {
		t.Fatalf("redaction = %q", text)
	}
}

func TestWriteVerifyTestsFileKeepsCompleteOutput(t *testing.T) {
	worktree := t.TempDir()
	path := filepath.Join(worktree, ".local", "reports", "aaaaaaaaaaaa.tests.txt")
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	var lines []string
	for i := 1; i <= 60; i++ {
		lines = append(lines, fmt.Sprintf("diagnostic line %d", i))
	}
	frames := []VerifyFrame{
		{Command: "go test ./...", Result: RunResult{Stdout: strings.Join(lines, "\n"), Code: 0}},
		{Command: "go build ./...", Result: RunResult{Stderr: "built", Code: 0}},
	}
	if !writeVerifyTestsFile(path, frames, worktree) {
		t.Fatal("write refused")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	text := string(raw)
	if !strings.Contains(text, "diagnostic line 1\n") || !strings.Contains(text, "diagnostic line 60") {
		t.Fatalf("early/late lines dropped:\n%s", text)
	}
	if !strings.Contains(text, "COMMAND: go build ./...") || !strings.Contains(text, "EXIT: 0") {
		t.Fatalf("frames missing:\n%s", text)
	}
	target := filepath.Join(worktree, "target.txt")
	if err := os.WriteFile(target, []byte("untouched"), 0o600); err != nil {
		t.Fatal(err)
	}
	symlink := filepath.Join(worktree, ".local", "reports", "bbbbbbbbbbbb.tests.txt")
	if err := os.Symlink(target, symlink); err != nil {
		t.Fatal(err)
	}
	if writeVerifyTestsFile(symlink, frames, worktree) {
		t.Fatal("symlink write accepted")
	}
	raw, _ = os.ReadFile(target)
	if string(raw) != "untouched" {
		t.Fatal("symlink target clobbered")
	}
}

func TestRunVerifyCommandsAlwaysRunsBuild(t *testing.T) {
	e, _, _ := testEnv(t)
	worktree := t.TempDir()
	frames := runVerifyCommands(e, worktree, "false", "echo built")
	if len(frames) != 2 {
		t.Fatalf("frames = %d", len(frames))
	}
	if frames[0].Result.Code == 0 {
		t.Fatal("verify command unexpectedly passed")
	}
	if frames[1].Result.Code != 0 || !strings.Contains(frames[1].Result.Stdout, "built") {
		t.Fatalf("build frame = %+v", frames[1])
	}
}

func TestFinalizeReviewerReportLocksReport(t *testing.T) {
	e, _, _ := testEnv(t)
	root := t.TempDir()
	paths := RunPaths{
		Report:         filepath.Join(root, "aaaaaaaaaaaa.md"),
		Tests:          filepath.Join(root, "aaaaaaaaaaaa.tests.txt"),
		ReviewerOutput: filepath.Join(root, "last-message.md"),
		ReportsRoot:    root,
	}
	report := "---\nrun_id: aaaaaaaaaaaa\nproject: demo\nrole: reviewer\nphase: p1\nverdict: approve\nsummary: ok\n---\n\nNo findings.\n"
	if err := os.WriteFile(paths.ReviewerOutput, []byte(report), 0o600); err != nil {
		t.Fatal(err)
	}
	status, summary, verdict, findings := FinalizeReviewerReport(e, paths, "aaaaaaaaaaaa", "demo", "p1")
	if status != "ok" || summary != "ok" || verdict != "approve" || findings != nil {
		t.Fatalf("status=%s summary=%s verdict=%s findings=%v", status, summary, verdict, findings)
	}
	info, err := os.Stat(paths.Report)
	if err != nil || info.Mode().Perm() != 0o444 {
		t.Fatalf("report mode = %v, %v", info.Mode(), err)
	}
}

func TestRunWorkerDocReviewerEndToEnd(t *testing.T) {
	e, out, errb := testEnv(t)
	e.RepoRoot, _ = filepath.Abs("../..")
	root := e.UserHome
	repo := filepath.Join(root, "repo")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(repo, "spec.md")
	if err := os.WriteFile(target, []byte("## Goal\n\nShip it.\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	runID := "aaaaaaaaaaaa"
	testsPath := filepath.Join(repo, ".local", "reports", runID+".tests.txt")
	if err := os.MkdirAll(filepath.Dir(testsPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(testsPath, []byte(DocReviewTestMarker), 0o644); err != nil {
		t.Fatal(err)
	}
	bin := t.TempDir()
	script := filepath.Join(bin, "claude")
	content := "#!/bin/sh\nprintf -- '---\\nrun_id: %s\\nproject: demo\\nrole: reviewer\\nphase: p1\\nverdict: approve\\nsummary: no findings\\n---\\n\\nReport body.\\n' \"$TEST_RUN_ID\"\n"
	if err := os.WriteFile(script, []byte(content), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("TEST_RUN_ID", runID)

	var events []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		if event, ok := payload.(map[string]any); ok {
			events = append(events, event)
		}
		return 200, map[string]any{"ok": true}, nil
	}
	manifest := map[string]any{
		"kind": "spec", "role": "reviewer", "project": "demo", "phase": "p1",
		"repo": repo, "target": target, "caller": "claude",
		"caller_session": "11111111-1111-4111-8111-111111111111",
		"model":          "sonnet", "effort": "high", "runtime": "claude",
		"run_id": runID, "session": "jax-demo-spec-" + runID, "no_callback": true,
		"dispatch_start": ISO8601(e.now()),
	}
	manifestDir := filepath.Join(repo, ".local", "runs", runID)
	if err := os.MkdirAll(manifestDir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	manifestPath := filepath.Join(manifestDir, "manifest.json")
	if err := os.WriteFile(manifestPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	code := RunWorker(e, manifestPath)
	if code != 0 {
		t.Fatalf("worker exit = %d, stdout=%s stderr=%s", code, out.String(), errb.String())
	}
	report := filepath.Join(repo, ".local", "reports", runID+".md")
	info, err := os.Stat(report)
	if err != nil {
		t.Fatalf("report missing: %v (stderr=%s)", err, errb.String())
	}
	if info.Mode().Perm() != 0o444 {
		t.Fatalf("report mode = %v", info.Mode().Perm())
	}
	var finished map[string]any
	for _, event := range events {
		if strValue(event, "type") == "run-finished" {
			finished, _ = event["payload"].(map[string]any)
		}
	}
	if finished == nil || strValue(finished, "contract_status") != "ok" || strValue(finished, "verdict") != "approve" {
		t.Fatalf("finished = %+v", finished)
	}
}

func TestRunBuilderWorkerManagedReachesChildLaunch(t *testing.T) {
	h := newDispatchHarness(t)
	h.e.RepoRoot, _ = filepath.Abs("../..")
	h.runIDs = []string{"aaaaaaaaaaaa"}

	specPath := h.writeFile("spec.md", "## Goal\n\nShip feature.\n", 0o600)
	planPath := h.writeFile("plan.md", "# Plan\n\nSpec: "+specPath+"\n\nImplement it.\n", 0o600)

	// Persist run-started into SQLite (with NO run-finished) as the hub does at dispatch.
	h.e.Post = func(url string, payload any) (int, map[string]any, error) {
		if event, ok := payload.(map[string]any); ok {
			h.posts = append(h.posts, event)
			if strValue(event, "type") == "run-started" {
				if p, ok := event["payload"].(map[string]any); ok {
					h.insertEvent(strValue(event, "run_id"), strValue(event, "project"), strValue(event, "role"), "run-started", p)
				}
			}
		}
		return 200, map[string]any{"ok": true}, nil
	}

	runID, err := DispatchBuild(h.e, BuildArgs{
		Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "work.txt", Verify: "true", NoCallback: true,
	})
	if err != nil {
		t.Fatalf("dispatch build: %v", err)
	}

	worktree := filepath.Join(h.root, "control-feat-p1")
	launchedMarker := filepath.Join(t.TempDir(), "launched")
	bin := t.TempDir()
	fakeOpencode := filepath.Join(bin, "opencode")
	script := `#!/bin/sh
if [ "$1" = "debug" ] && [ "$2" = "config" ]; then
  printf '{"provider":{"xai":{"models":{"jaxflow-builder-default":{"id":"grok-4"}}}}}
'
  exit 0
fi
if [ "$1" = "run" ]; then
  printf 'launched\n' > "$TEST_LAUNCHED_MARKER"
  printf 'hello\n' > "$TEST_WORKTREE/work.txt"
  git -C "$TEST_WORKTREE" add work.txt
  git -C "$TEST_WORKTREE" -c user.name=test -c user.email=test@example.invalid commit -q -m "feat: work"
  mkdir -p "$TEST_WORKTREE/.local/reports"
  cat > "$TEST_WORKTREE/.local/reports/$TEST_RUN_ID.md" <<EOF
---
run_id: $TEST_RUN_ID
project: control
role: builder
phase: p1
result: success
summary: implemented work
---

Done.
EOF
  exit 0
fi
exit 1
`
	if err := os.WriteFile(fakeOpencode, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("TEST_LAUNCHED_MARKER", launchedMarker)
	t.Setenv("TEST_WORKTREE", worktree)
	t.Setenv("TEST_RUN_ID", runID)

	manifestPath := filepath.Join(h.repo, ".local", "runs", runID, "manifest.json")
	code := RunWorker(h.e, manifestPath)
	if code != 0 {
		t.Fatalf("worker exit = %d, stdout=%s stderr=%s", code, h.out.String(), h.errb.String())
	}
	if _, err := os.Stat(launchedMarker); err != nil {
		t.Fatalf("child was never launched: %v (stderr=%s)", err, h.errb.String())
	}
	launched := h.lastPost("builder-launched")
	if launched == nil {
		t.Fatal("builder-launched event missing")
	}
	finished := h.lastPost("run-finished")
	if finished == nil {
		t.Fatal("run-finished event missing")
	}
	payload, _ := finished["payload"].(map[string]any)
	if strValue(payload, "contract_status") != "ok" || strValue(payload, "result") != "success" {
		t.Fatalf("finished payload = %+v", payload)
	}
}

func TestRunWorkerSignalAfterExitBeforeRedactionCompletes(t *testing.T) {
	e, out, errb := testEnv(t)
	e.RepoRoot, _ = filepath.Abs("../..")
	root := e.UserHome
	repo := filepath.Join(root, "repo")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(repo, "spec.md")
	if err := os.WriteFile(target, []byte("## Goal\n\nShip it.\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	runID := "bbbbbbbbbbbb"
	testsPath := filepath.Join(repo, ".local", "reports", runID+".tests.txt")
	if err := os.MkdirAll(filepath.Dir(testsPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(testsPath, []byte(DocReviewTestMarker), 0o644); err != nil {
		t.Fatal(err)
	}
	bin := t.TempDir()
	script := filepath.Join(bin, "claude")
	content := "#!/bin/sh\nprintf 'API_KEY=supersecretvalue\\n' >&2\nprintf -- '---\\nrun_id: %s\\nproject: demo\\nrole: reviewer\\nphase: p1\\nverdict: approve\\nsummary: no findings\\n---\\n\\nReport body.\\n' \"$TEST_RUN_ID\"\n"
	if err := os.WriteFile(script, []byte(content), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("TEST_RUN_ID", runID)

	var signaled atomic.Bool
	e.BeforeLogFinalize = func() {
		signaled.Store(true)
		if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
			t.Errorf("send SIGTERM: %v", err)
		}
		if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
			t.Errorf("send SIGHUP: %v", err)
		}
		time.Sleep(50 * time.Millisecond)
	}

	var mu sync.Mutex
	var events []map[string]any
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		if event, ok := payload.(map[string]any); ok {
			mu.Lock()
			events = append(events, event)
			mu.Unlock()
		}
		return 200, map[string]any{"ok": true}, nil
	}
	sessionID := "22222222-2222-4222-8222-222222222222"
	manifest := map[string]any{
		"kind": "spec", "role": "reviewer", "project": "demo", "phase": "p1",
		"repo": repo, "target": target, "caller": "claude",
		"caller_session": sessionID,
		"model":          "sonnet", "effort": "high", "runtime": "claude",
		"run_id": runID, "session": "jax-demo-spec-" + runID, "no_callback": false,
		"dispatch_start": ISO8601(e.now()),
	}
	manifestDir := filepath.Join(repo, ".local", "runs", runID)
	if err := os.MkdirAll(manifestDir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	manifestPath := filepath.Join(manifestDir, "manifest.json")
	if err := os.WriteFile(manifestPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	code := RunWorker(e, manifestPath)
	if code != 0 {
		t.Fatalf("worker exit = %d, stdout=%s stderr=%s", code, out.String(), errb.String())
	}
	if !signaled.Load() {
		t.Fatal("BeforeLogFinalize hook did not run")
	}
	logPath := filepath.Join(manifestDir, "child.log")
	logBytes, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatalf("read child.log: %v", err)
	}
	if strings.Contains(string(logBytes), "supersecretvalue") || !strings.Contains(string(logBytes), "[REDACTED]") {
		t.Fatalf("child.log was not redacted after post-exit signal: %q", string(logBytes))
	}
	mu.Lock()
	finished := 0
	for _, event := range events {
		if strValue(event, "type") == "run-finished" {
			finished++
		}
	}
	mu.Unlock()
	if finished != 1 {
		t.Fatalf("run-finished events = %d, want 1", finished)
	}
	cbDir := filepath.Join(e.CallbacksRoot, sessionID)
	cbEntries, err := os.ReadDir(cbDir)
	if err != nil {
		t.Fatalf("read callback dir: %v", err)
	}
	lineFiles := 0
	for _, entry := range cbEntries {
		if strings.HasSuffix(entry.Name(), ".line") {
			lineFiles++
		}
	}
	if lineFiles != 1 {
		t.Fatalf(".line callback files = %d, want 1", lineFiles)
	}
}

func TestAssemblePromptFallsBackToEmbeddedContracts(t *testing.T) {
	for _, repoRoot := range []string{"", filepath.Join(t.TempDir(), "standalone-local")} {
		for _, role := range []string{"reviewer", "builder"} {
			e := &Env{RepoRoot: repoRoot}
			prompt, err := AssemblePrompt(e, role, map[string]string{
				"run_id": "abc123def456", "project": "demo", "role": role,
				"phase": "p1", "report": "/tmp/r.md", "tests": "/tmp/t.txt",
				"scratch": "/tmp/s", "repo": "/tmp/repo",
			}, "handoff body")
			if err != nil {
				t.Fatalf("AssemblePrompt(repoRoot=%q, role=%q) failed: %v", repoRoot, role, err)
			}
			if !strings.Contains(prompt, "run_id: abc123def456") || !strings.Contains(prompt, "handoff body") {
				t.Fatalf("AssemblePrompt(repoRoot=%q, role=%q) missing injected handoff", repoRoot, role)
			}
		}
	}
}

func writeDiffWorkerManifest(t *testing.T, f *diffFixture, runID string, manifest map[string]any) string {
	t.Helper()
	manifest["kind"] = "diff"
	manifest["role"] = "reviewer"
	manifest["project"] = "control"
	manifest["phase"] = "p1"
	manifest["repo"] = f.h.repo
	manifest["worktree"] = f.worktree
	manifest["target"] = "feat/p1"
	manifest["branch"] = "feat/p1"
	manifest["builder_run_id"] = "bbbbbbbbbbbb"
	manifest["plan_path"] = f.planPath
	manifest["spec_path"] = f.planPath
	manifest["runtime"] = "claude"
	manifest["caller"] = "claude"
	manifest["caller_session"] = "11111111-1111-4111-8111-111111111111"
	manifest["run_id"] = runID
	manifest["session"] = "jax-control-diff-" + runID
	manifest["no_callback"] = true
	manifest["dispatch_start"] = ISO8601(f.h.e.now())
	dir := filepath.Join(f.h.repo, ".local", "runs", runID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	path := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestUnvalidatedBuilderRefusalHead(t *testing.T) {
	h := newDispatchHarness(t)
	manifestPath := filepath.Join(t.TempDir(), "manifest.json")
	manifest := map[string]any{
		"run_id": "aaaaaaaaaaaa", "project": "control", "role": "reviewer",
		"kind": "build", "no_callback": true,
	}
	if code := refuseUnvalidatedBuilderRun(h.e, "refused", manifest, manifestPath); code != REFUSED {
		t.Fatalf("worker exit = %d, want %d", code, REFUSED)
	}
	finished := h.lastPost("run-finished")
	if finished == nil {
		t.Fatal("run-finished event missing")
	}
	if role := strValue(finished, "role"); role != "builder" {
		t.Fatalf("role = %q, want builder", role)
	}
	payload, _ := finished["payload"].(map[string]any)
	head, present := payload["head_sha"]
	if !present || head != nil {
		t.Fatalf("head_sha = %v (present=%v), want present null", head, present)
	}
}

func TestDiffReviewerWorkerRefusesSecretInRange(t *testing.T) {
	cases := []struct {
		name, path, content, wantCause, forbidden string
	}{
		{"unsupported extension", "credentials.json", "{}\n", "unsupported (non-source) extension", "credentials.json"},
		{"recognized material", "src/credentials.py", "password = \"synthetic-credential-0451\"\n", "recognized credential material", "synthetic-credential-0451"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			testDiffReviewerWorkerRefusal(t, tc.path, tc.content, tc.wantCause, tc.forbidden)
		})
	}
}

func testDiffReviewerWorkerRefusal(t *testing.T, path, content, wantCause, forbidden string) {
	f := newDiffFixture(t)
	head := f.commit(t, map[string]string{path: content})
	f.addBuilder(t, "bbbbbbbbbbbb", head)
	manifestPath := writeDiffWorkerManifest(t, f, "aaaaaaaaaaaa", map[string]any{
		"base_sha": f.baseSHA, "head_sha": head,
	})
	marker := filepath.Join(t.TempDir(), "reviewer-launched")
	bin := t.TempDir()
	script := filepath.Join(bin, "claude")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf launched > \"$TEST_REVIEWER_MARKER\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("TEST_REVIEWER_MARKER", marker)

	code := RunWorker(f.h.e, manifestPath)
	if code != REFUSED {
		t.Fatalf("worker exit = %d, want %d (stderr=%s)", code, REFUSED, f.h.errb.String())
	}
	stderr := f.h.errb.String()
	if !strings.HasPrefix(stderr, "secret-detected\n") {
		t.Fatalf("stderr = %q", stderr)
	}
	if !strings.Contains(stderr, wantCause) || strings.Contains(stderr, forbidden) {
		t.Fatalf("stderr leaked or lost the cause: %q", stderr)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("reviewer was launched: %v", err)
	}
	finished := f.h.lastPost("run-finished")
	if finished == nil {
		t.Fatal("run-finished event missing")
	}
	if role := strValue(finished, "role"); role != "reviewer" {
		t.Fatalf("role = %q, want reviewer", role)
	}
	payload, _ := finished["payload"].(map[string]any)
	if head, present := payload["head_sha"]; present {
		t.Fatalf("head_sha present for reviewer: %v", head)
	}
	summary := strValue(payload, "summary")
	if !strings.Contains(summary, "secret-detected") || strings.Contains(summary, forbidden) {
		t.Fatalf("recorded summary = %q", summary)
	}
}

func TestDiffWorkerInputsAllowsCredentialSource(t *testing.T) {
	f := newDiffFixture(t)
	head := f.commit(t, map[string]string{
		"tools/portal_daemon/credentials.py": "def clean(page):\n    return page.without_password()\n",
	})
	manifest := map[string]any{"plan_path": f.planPath, "spec_path": f.planPath}
	ranges := recordGateRanges(f.h.e)
	message, testsPath, planPath, specPath, err := validateDiffWorkerInputs(f.h.e, manifest, f.worktree, "bbbbbbbbbbbb", f.baseSHA, head)
	if err != nil || message != "" {
		t.Fatalf("message=%q err=%v", message, err)
	}
	if testsPath != filepath.Join(f.worktree, ".local", "reports", "bbbbbbbbbbbb.tests.txt") ||
		planPath != ResolveLoose(f.planPath) || specPath != ResolveLoose(f.planPath) {
		t.Fatalf("paths = %q %q %q", testsPath, planPath, specPath)
	}
	if len(*ranges) != 1 || (*ranges)[0][0] != f.baseSHA || (*ranges)[0][1] != head {
		t.Fatalf("gate ranges = %v, want one %s..%s", *ranges, f.baseSHA, head)
	}
}

func TestDiffWorkerInputsUsesCorrectionRange(t *testing.T) {
	f := newDiffFixture(t)
	priorHead := f.commit(t, map[string]string{"credentials.json": "{}\n"})
	cleanHead := f.commit(t, map[string]string{"work.txt": "two\n"})
	manifest := map[string]any{"plan_path": f.planPath, "spec_path": f.planPath}
	ranges := recordGateRanges(f.h.e)
	if _, _, _, _, err := validateDiffWorkerInputs(f.h.e, manifest, f.worktree, "bbbbbbbbbbbb", priorHead, cleanHead); err != nil {
		t.Fatalf("pre-base secret refused: %v", err)
	}
	if len(*ranges) != 1 || (*ranges)[0][0] != priorHead || (*ranges)[0][1] != cleanHead {
		t.Fatalf("correction gate ranges = %v, want one %s..%s", *ranges, priorHead, cleanHead)
	}
	badHead := f.commit(t, map[string]string{"credentials.json": "{\"a\": 1}\n"})
	if _, _, _, _, err := validateDiffWorkerInputs(f.h.e, manifest, f.worktree, "bbbbbbbbbbbb", cleanHead, badHead); err == nil {
		t.Fatal("in-range secret passed validation")
	} else if refusal, ok := asRefusal(err); !ok || refusal.Code != "secret-detected" {
		t.Fatalf("err = %v", err)
	}
}
