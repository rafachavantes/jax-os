package workers

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

const testCallbackSession = "11111111-1111-4111-8111-111111111111"

type pollRunner struct {
	aliveSessions map[string]bool
	codexCalls    []string
	codexErr      error
}

func (r *pollRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	switch cmd.Name {
	case "tmux":
		session := ""
		for i, arg := range cmd.Args {
			if arg == "-t" && i+1 < len(cmd.Args) {
				session = cmd.Args[i+1]
			}
		}
		if r.aliveSessions[session] {
			return host.CommandResult{ExitCode: 0}, nil
		}
		return host.CommandResult{ExitCode: 1}, nil
	case "codex":
		r.codexCalls = append(r.codexCalls, strings.Join(cmd.Args, " "))
		return host.CommandResult{}, r.codexErr
	default:
		return host.ExecRunner{}.Run(ctx, cmd)
	}
}

type pollHarness struct {
	t          *testing.T
	h          *db.DbHandle
	reposRoot  string
	repo       string
	jaxosHome  string
	userHome   string
	runner     *pollRunner
	now        time.Time
	settings   core.GeneralSettings
	env        map[string]string
	jevURL     string
	fallback   string
	httpClient *http.Client
}

func newPollHarness(t *testing.T) *pollHarness {
	t.Helper()
	h, err := db.OpenInMemory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Close() })
	reposRoot := t.TempDir()
	repo := filepath.Join(reposRoot, "repo")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	home := t.TempDir()
	settings := core.DefaultSettings(t.TempDir())
	settings.ReposRoot = reposRoot
	return &pollHarness{
		t: t, h: h, reposRoot: reposRoot, repo: repo,
		jaxosHome: home, userHome: t.TempDir(),
		runner:   &pollRunner{aliveSessions: map[string]bool{}},
		now:      time.Date(2026, 12, 3, 11, 0, 0, 0, time.UTC),
		settings: settings,
		env:      map[string]string{},
	}
}

func (ph *pollHarness) opts() WorkflowPollOptions {
	return WorkflowPollOptions{
		DB: ph.h, JaxosHome: ph.jaxosHome, UserHome: ph.userHome,
		CodexHome:     filepath.Join(ph.jaxosHome, "codex"),
		Settings:      func() (core.GeneralSettings, error) { return ph.settings, nil },
		Runner:        ph.runner,
		Now:           func() time.Time { return ph.now },
		LookupEnv:     func(key string) (string, bool) { value, ok := ph.env[key]; return value, ok },
		HTTPClient:    ph.httpClient,
		Logger:        discardLogger(),
		JevURL:        ph.jevURL,
		ClassifierURL: ph.fallback,
	}
}

func (ph *pollHarness) tick() {
	ph.t.Helper()
	if err := WorkflowPollWorker(ph.opts()).Run(context.Background()); err != nil {
		ph.t.Fatalf("poll tick: %v", err)
	}
}

func (ph *pollHarness) insertAt(raw map[string]any, at time.Time, webhook, classifier bool) core.WorkflowEventRow {
	ph.t.Helper()
	event, err := workflow.ParseIngress(raw)
	if err != nil {
		ph.t.Fatalf("parse ingress: %v", err)
	}
	row, err := db.InsertWorkflowEvent(context.Background(), ph.h.Writer(), event, webhook, classifier, at)
	if err != nil {
		ph.t.Fatalf("insert event: %v", err)
	}
	return row
}

func (ph *pollHarness) runStarted(runID string, mutate func(map[string]any)) core.WorkflowEventRow {
	ph.t.Helper()
	payload := map[string]any{
		"phase": "p1", "runtime": "codex", "kind": "spec", "target": "x",
		"caller": "claude", "caller_session": testCallbackSession,
		"model": "m", "effort": "high", "session": "sess-" + runID, "repo": ph.repo,
	}
	if mutate != nil {
		mutate(payload)
	}
	return ph.insertAt(map[string]any{
		"project": "proj", "run_id": runID, "role": "builder", "type": "run-started",
		"source": "deterministic", "emitter": "wrapper", "payload": payload,
	}, ph.now, false, false)
}

func (ph *pollHarness) queryString(query string, args ...any) (string, error) {
	var value string
	err := ph.h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), query, args...).Scan(&value)
	})
	return value, err
}

func (ph *pollHarness) queryInt(query string, args ...any) int {
	ph.t.Helper()
	var value int
	if err := ph.h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), query, args...).Scan(&value)
	}); err != nil {
		ph.t.Fatalf("query %q: %v", query, err)
	}
	return value
}

func (ph *pollHarness) finishedPayload(runID string) map[string]any {
	ph.t.Helper()
	raw, err := ph.queryString("SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", runID)
	if err == sql.ErrNoRows {
		return nil
	}
	if err != nil {
		ph.t.Fatalf("finished payload: %v", err)
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(raw), &payload); err != nil {
		ph.t.Fatalf("finished payload decode: %v", err)
	}
	return payload
}

func (ph *pollHarness) runDir(runID string) string {
	ph.t.Helper()
	dir := filepath.Join(ph.repo, ".local", "runs", runID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		ph.t.Fatal(err)
	}
	return dir
}

func (ph *pollHarness) callbackPath(runID string) string {
	return filepath.Join(ph.jaxosHome, "callbacks", testCallbackSession, runID+".line")
}

func (ph *pollHarness) writeFile(path, content string) {
	ph.t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		ph.t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		ph.t.Fatal(err)
	}
}

func TestWorkflowPollForwardSignsAndAcks(t *testing.T) {
	ph := newPollHarness(t)
	var gotBody []byte
	var gotSignature string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotSignature = r.Header.Get("X-Hub-Signature-256")
		gotBody, _ = io.ReadAll(r.Body)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer server.Close()
	ph.settings.Integrations.Webhook = true
	ph.env["NOTIFICATION_WEBHOOK_URL"] = server.URL
	ph.env["NOTIFICATION_WEBHOOK_SECRET"] = "s3cret"
	if err := db.SetAfk(context.Background(), ph.h.Writer(), true, ph.now); err != nil {
		t.Fatal(err)
	}
	row := ph.insertAt(map[string]any{
		"project": "proj", "role": "lead", "type": "attention-needed",
		"source": "behavioral", "emitter": "claude-notification",
		"pane": "%1", "tmux_incarnation": "100:200",
		"payload": map[string]any{"reason": "needs input"},
	}, ph.now, true, false)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()

	if len(gotBody) == 0 {
		t.Fatal("webhook received no body")
	}
	if gotSignature != workflow.SignBody(gotBody, "s3cret") {
		t.Fatalf("signature = %q", gotSignature)
	}
	delivery, err := ph.queryString("SELECT delivery FROM workflow_events WHERE id = ?", row.ID)
	if err != nil {
		t.Fatal(err)
	}
	if delivery != "delivered" {
		t.Fatalf("delivery = %q", delivery)
	}
}

func TestWorkflowPollReapIsolatesPerItemErrors(t *testing.T) {
	ph := newPollHarness(t)
	malformedRun := "aaabbbcccddd"
	if _, err := db.InsertWorkflowEvent(context.Background(), ph.h.Writer(), core.IngressEvent{
		RunID: &malformedRun, Project: "proj", Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{"repo": 123},
	}, false, false, ph.now); err != nil {
		t.Fatal(err)
	}
	goodRun := "aaaaaaaaaaaa"
	ph.runStarted(goodRun, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(goodRun) == nil {
		t.Fatal("later valid candidate was starved by the malformed first item")
	}
}

func TestWorkflowPollReapDeadRunWorkerDiagnosticAndCallback(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	callbackPath := ph.callbackPath(runID)
	ph.writeFile(callbackPath, "stale-sentinel\n")
	if err := os.Chmod(callbackPath, 0o644); err != nil {
		t.Fatal(err)
	}
	ph.runDir(runID)
	ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{}`)
	ph.runStarted(runID, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()

	payload := ph.finishedPayload(runID)
	if payload == nil {
		t.Fatal("run was not reaped")
	}
	if payload["contract_status"] != "interrupted" || payload["stage"] != "worker" ||
		payload["diagnostic"] != "worker interrupted — no cause emitted" {
		t.Fatalf("payload = %+v", payload)
	}
	wantLine := "[JAXFLOW] spec " + runID + " finished — failure · worker — worker interrupted — no cause emitted — no report\n"
	raw, err := os.ReadFile(callbackPath)
	if err != nil {
		t.Fatalf("callback: %v", err)
	}
	if string(raw) != wantLine {
		t.Fatalf("callback line = %q; want %q", string(raw), wantLine)
	}
	info, err := os.Stat(callbackPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("callback mode = %o, want 0600", info.Mode().Perm())
	}
}

func TestWorkflowPollReapRuntimeDiagnostic(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	dir := ph.runDir(runID)
	ph.writeFile(filepath.Join(dir, "manifest.json"), `{}`)
	ph.writeFile(filepath.Join(dir, "child.log"),
		"{\"type\":\"text\",\"part\":{\"text\":\"working\"}}\n"+
			"{\"type\":\"error\",\"error\":{\"name\":\"APIError\",\"data\":{\"statusCode\":402,\"message\":\"insufficient credits\"}}}\n")
	ph.runStarted(runID, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	payload := ph.finishedPayload(runID)
	if payload["stage"] != "runtime" || payload["diagnostic"] != "APIError 402 insufficient credits" {
		t.Fatalf("payload = %+v", payload)
	}
}

func TestWorkflowPollReapRuntimeDiagnosticCases(t *testing.T) {
	multibyteLine := fmt.Sprintf(`{"type":"error","data":{"message":%q}}`, strings.Repeat("🌿", 301))
	multibyteWant := strings.Repeat("🌿", 300)
	cases := []struct {
		name        string
		lastLine    string
		wantRuntime bool
		wantDiag    string
	}{
		{
			name:        "empty error",
			lastLine:    `{"type":"error"}`,
			wantRuntime: true,
			wantDiag:    "runtime error — no cause emitted",
		},
		{
			name:        "nested error overrides outer name",
			lastLine:    `{"type":"error","name":"Outer","error":{"name":"Inner","data":{"message":"boom"}}}`,
			wantRuntime: true,
			wantDiag:    "Inner boom",
		},
		{
			name:        "flat error with controls and numeric status",
			lastLine:    `{"type":"error","name":"APIError","data":{"statusCode":402,"message":"bad\tkey\nnow"}}`,
			wantRuntime: true,
			wantDiag:    "APIError 402 bad key now",
		},
		{
			name:        "missing status",
			lastLine:    `{"type":"error","name":"APIError","data":{"message":"oops"}}`,
			wantRuntime: true,
			wantDiag:    "APIError oops",
		},
		{
			name:        "301 multibyte characters",
			lastLine:    multibyteLine,
			wantRuntime: true,
			wantDiag:    multibyteWant,
		},
		{
			name:     "invalid json",
			lastLine: `{not json`,
		},
		{
			name:     "text event",
			lastLine: `{"type":"text","part":{"text":"working"}}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ph := newPollHarness(t)
			runID := "aaaaaaaaaaaa"
			dir := ph.runDir(runID)
			ph.writeFile(filepath.Join(dir, "manifest.json"), `{}`)
			ph.writeFile(filepath.Join(dir, "child.log"), tc.lastLine+"\n")

			wantStage := "worker"
			wantDiag := "worker interrupted — no cause emitted"
			if tc.wantRuntime {
				wantStage = "runtime"
				wantDiag = tc.wantDiag
			}

			worker := &workflowPoll{opts: ph.opts()}
			stage, diagnostic := worker.streamStageDiagnostic(ph.repo, dir)
			if stage != wantStage || diagnostic != wantDiag {
				t.Fatalf("streamStageDiagnostic = (%q, %q), want (%q, %q)", stage, diagnostic, wantStage, wantDiag)
			}

			ph.runStarted(runID, nil)
			ph.now = ph.now.Add(time.Minute)
			ph.tick()
			payload := ph.finishedPayload(runID)
			if payload == nil {
				t.Fatal("run was not reaped")
			}
			if payload["stage"] != wantStage || payload["diagnostic"] != wantDiag {
				t.Fatalf("payload = %+v, want stage=%q diagnostic=%q", payload, wantStage, wantDiag)
			}
		})
	}
}

func TestWorkflowPollReapLiveRunSkipped(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	ph.runStarted(runID, nil)
	ph.runner.aliveSessions["sess-"+runID] = true
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) != nil {
		t.Fatal("live run was reaped")
	}
}

func TestWorkflowPollReapHonorsLiveChildPID(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	dir := ph.runDir(runID)
	ph.writeFile(filepath.Join(dir, "manifest.json"), `{}`)
	ph.runStarted(runID, nil)
	ph.writeFile(filepath.Join(dir, "child.pid"), strconv.Itoa(os.Getpid())+"\n")
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) != nil {
		t.Fatal("run with a live child.pid was reaped")
	}
	if err := os.Remove(filepath.Join(dir, "child.pid")); err != nil {
		t.Fatal(err)
	}
	ph.tick()
	if ph.finishedPayload(runID) == nil {
		t.Fatal("run was not reaped after child.pid disappeared")
	}
}

func gitRun(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(),
		"GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.com")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v (%s)", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func makeGitRepo(t *testing.T, root string) (string, string, string) {
	t.Helper()
	repo := filepath.Join(root, "git-repo")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	gitRun(t, repo, "init", "-q")
	plan := filepath.Join(repo, "plan.md")
	if err := os.WriteFile(plan, []byte("plan v1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "work.txt"), []byte("one\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	gitRun(t, repo, "add", "-A")
	gitRun(t, repo, "commit", "-q", "-m", "base")
	base := gitRun(t, repo, "rev-parse", "HEAD")
	if err := os.WriteFile(filepath.Join(repo, "work.txt"), []byte("two\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	gitRun(t, repo, "commit", "-q", "-am", "second")
	head := gitRun(t, repo, "rev-parse", "HEAD")
	return repo, base, head
}

func TestWorkflowPollReapBuilderHeadAndCheckpoint(t *testing.T) {
	ph := newPollHarness(t)
	repo, base, head := makeGitRepo(t, ph.reposRoot)
	planPath := filepath.Join(repo, "plan.md")
	runID := "aaaaaaaaaaaa"
	dir := filepath.Join(repo, ".local", "runs", runID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	manifest, _ := json.Marshal(map[string]any{
		"worktree": repo, "base_sha": base, "requested_profile": "default",
		"plan_path": planPath, "target": "feat/x", "root_build_run_id": runID,
	})
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), manifest, 0o600); err != nil {
		t.Fatal(err)
	}
	payload := map[string]any{
		"phase": "p1", "runtime": "codex", "kind": "spec", "target": "feat/x",
		"caller": "claude", "caller_session": testCallbackSession,
		"model": "m", "effort": "high", "session": "sess-" + runID, "repo": repo,
	}
	ph.insertAt(map[string]any{
		"project": "proj", "run_id": runID, "role": "builder", "type": "run-started",
		"source": "deterministic", "emitter": "wrapper", "payload": payload,
	}, ph.now, false, false)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()

	finished := ph.finishedPayload(runID)
	if finished["result"] != "failure" || finished["head_sha"] != head {
		t.Fatalf("finished payload = %+v", finished)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "resume-checkpoint.json"))
	if err != nil {
		t.Fatalf("checkpoint: %v", err)
	}
	info, err := os.Stat(filepath.Join(dir, "resume-checkpoint.json"))
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("checkpoint mode = %v, %v", info, err)
	}
	var checkpoint map[string]any
	if err := json.Unmarshal(raw, &checkpoint); err != nil {
		t.Fatal(err)
	}
	state, _ := checkpoint["work_state"].(map[string]any)
	expectedPlan := sha256Hex([]byte("plan v1\n"))
	if checkpoint["version"] != float64(1) || checkpoint["outcome"] != "failure" ||
		checkpoint["plan_revision"] != expectedPlan || state["head"] != head ||
		checkpoint["base"] != base || checkpoint["branch"] != "feat/x" {
		t.Fatalf("checkpoint = %+v", checkpoint)
	}
	if fingerprint, _ := state["fingerprint"].(string); len(fingerprint) != 64 {
		t.Fatalf("fingerprint = %q", fingerprint)
	}
}

func TestWorkflowPollReapDuplicateAndNoCallback(t *testing.T) {
	ph := newPollHarness(t)
	duplicateRun := "aaaaaaaaaaaa"
	ph.runStarted(duplicateRun, nil)
	finished := map[string]any{
		"project": "proj", "run_id": duplicateRun, "role": "builder", "type": "run-finished",
		"source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"phase": "p1", "exit_code": 0, "contract_status": "ok", "report_path": "/r",
			"summary": "ok", "head_sha": nil, "result": "success",
		},
	}
	ph.insertAt(finished, ph.now, false, false)
	ph.runDir(duplicateRun)
	ph.now = ph.now.Add(time.Minute)
	worker := &workflowPoll{opts: ph.opts()}
	root, _ := canonicalizeWithin(ph.settings.ReposRoot, ph.settings.ReposRoot)
	candidate := db.RunStartedCandidate{
		RunID: duplicateRun, Project: "proj", Role: "builder",
		Ts: db.FormatTS(ph.now.Add(-time.Hour)), Payload: map[string]any{"repo": ph.repo, "phase": "p1"},
	}
	if err := worker.reapRun(context.Background(), ph.settings, root, candidate); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(ph.callbackPath(duplicateRun)); !os.IsNotExist(err) {
		t.Fatal("duplicate claim still delivered a callback")
	}
	if _, err := os.Stat(filepath.Join(ph.runDir(duplicateRun), "finished.json")); !os.IsNotExist(err) {
		t.Fatal("duplicate claim kept the finished spool")
	}

	noCallbackRun := "bbbbbbbbbbbb"
	dir := ph.runDir(noCallbackRun)
	ph.writeFile(filepath.Join(dir, "manifest.json"), `{"no_callback":true}`)
	ph.runStarted(noCallbackRun, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(noCallbackRun) == nil {
		t.Fatal("no_callback run was not reaped")
	}
	if _, err := os.Stat(ph.callbackPath(noCallbackRun)); !os.IsNotExist(err) {
		t.Fatal("no_callback run delivered a callback")
	}
}

func TestWorkflowPollReapPendingSpoolWins(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	dir := ph.runDir(runID)
	spool := map[string]any{
		"project": "proj", "run_id": runID, "role": "builder", "type": "run-finished",
		"source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"phase": "p1", "exit_code": nil, "contract_status": "interrupted",
			"report_path": nil, "summary": "spooled", "head_sha": nil, "result": "failure",
			"stage": "worker", "diagnostic": "worker interrupted — no cause emitted",
		},
	}
	raw, _ := json.Marshal(spool)
	ph.writeFile(filepath.Join(dir, "finished.json"), string(raw))
	ph.runStarted(runID, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) == nil {
		t.Fatal("pending spool was not ingested")
	}
	if _, err := os.Stat(filepath.Join(dir, "finished.json")); !os.IsNotExist(err) {
		t.Fatal("ingested spool was not deleted")
	}
	if _, err := os.Stat(ph.callbackPath(runID)); !os.IsNotExist(err) {
		t.Fatal("pending spool path delivered a callback")
	}
	if got := ph.queryInt("SELECT count(*) FROM workflow_events WHERE run_id = ? AND type = 'run-finished'", runID); got != 1 {
		t.Fatalf("finished rows = %d", got)
	}
}

func TestWorkflowPollRejectsSymlinkedRunDirectory(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	runsDir := filepath.Join(ph.repo, ".local", "runs")
	if err := os.MkdirAll(runsDir, 0o700); err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(runsDir, runID)); err != nil {
		t.Fatal(err)
	}
	ph.runStarted(runID, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) != nil {
		t.Fatal("symlinked run directory was reaped")
	}
	if _, err := os.Stat(filepath.Join(outside, "finished.json")); !os.IsNotExist(err) {
		t.Fatal("reaper wrote outside the repo through the symlink")
	}
}

func TestWorkflowPollLaunchSpoolContainment(t *testing.T) {
	spoolRunID := "bbbbbbbbbbbb"
	launch := map[string]any{
		"project": "proj", "run_id": spoolRunID, "role": "builder", "type": "builder-launched",
		"source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"launched_at": "2026-12-03T10:00:00Z", "worktree": "/w",
			"runtime_model": "opencode-builder", "model": "m", "profile": "default",
		},
	}
	raw, _ := json.Marshal(launch)
	cases := []struct {
		name  string
		setup func(t *testing.T, ph *pollHarness, outside string) string
	}{
		{"symlinked runs dir", func(t *testing.T, ph *pollHarness, outside string) string {
			if err := os.MkdirAll(filepath.Join(outside, "ccdddddddddd"), 0o700); err != nil {
				t.Fatal(err)
			}
			target := filepath.Join(outside, "ccdddddddddd", "launch-01.json")
			if err := os.WriteFile(target, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(filepath.Join(ph.repo, ".local"), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(outside, filepath.Join(ph.repo, ".local", "runs")); err != nil {
				t.Fatal(err)
			}
			return target
		}},
		{"symlinked run id", func(t *testing.T, ph *pollHarness, outside string) string {
			target := filepath.Join(outside, "launch-01.json")
			if err := os.WriteFile(target, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			runsDir := filepath.Join(ph.repo, ".local", "runs")
			if err := os.MkdirAll(runsDir, 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(outside, filepath.Join(runsDir, "ccdddddddddd")); err != nil {
				t.Fatal(err)
			}
			return target
		}},
		{"symlinked leaf", func(t *testing.T, ph *pollHarness, outside string) string {
			target := filepath.Join(outside, "launch-01.json")
			if err := os.WriteFile(target, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			runDir := ph.runDir("ccdddddddddd")
			if err := os.Symlink(target, filepath.Join(runDir, "launch-01.json")); err != nil {
				t.Fatal(err)
			}
			return target
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ph := newPollHarness(t)
			ph.runStarted("aaaaaaaaaaaa", nil)
			outside := t.TempDir()
			target := tc.setup(t, ph, outside)
			ph.now = ph.now.Add(time.Minute)
			ph.tick()
			if got := ph.queryInt("SELECT count(*) FROM workflow_events WHERE type = 'builder-launched'"); got != 0 {
				t.Fatalf("symlinked spool was ingested: %d", got)
			}
			if _, err := os.Stat(target); err != nil {
				t.Fatalf("spool outside the repo was touched: %v", err)
			}
		})
	}
}

func TestWorkflowPollReplayLaunchSpool(t *testing.T) {
	ph := newPollHarness(t)
	ph.runStarted("aaaaaaaaaaaa", nil)
	runDir := ph.runDir("bbbbbbbbbbbb")
	launch := map[string]any{
		"project": "proj", "run_id": "bbbbbbbbbbbb", "role": "builder", "type": "builder-launched",
		"source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"launched_at": "2026-12-03T10:00:00Z", "worktree": "/w",
			"runtime_model": "opencode-builder", "model": "m", "profile": "default",
		},
	}
	raw, _ := json.Marshal(launch)
	spool := filepath.Join(runDir, "launch-01.json")
	ph.writeFile(spool, string(raw))
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if got := ph.queryInt("SELECT count(*) FROM workflow_events WHERE type = 'builder-launched'"); got != 1 {
		t.Fatalf("builder-launched rows = %d", got)
	}
	if _, err := os.Stat(spool); !os.IsNotExist(err) {
		t.Fatal("replayed spool was not deleted")
	}
}

func (ph *pollHarness) insertDeferred() int64 {
	ph.t.Helper()
	row := ph.insertAt(map[string]any{
		"project": "proj", "role": "lead", "type": "turn-stopped",
		"source": "behavioral", "emitter": "claude-stop",
		"pane": "%9", "tmux_incarnation": "900:900",
		"payload": map[string]any{"message_tail": "background work still running"},
	}, ph.now, false, true)
	return row.ID
}

func (ph *pollHarness) deferredState(id int64) (string, string) {
	ph.t.Helper()
	var raw string
	if err := ph.h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(),
			"SELECT payload FROM workflow_events WHERE id = ?", id).Scan(&raw)
	}); err != nil {
		ph.t.Fatal(err)
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(raw), &payload); err != nil {
		ph.t.Fatal(err)
	}
	status, _ := payload["capsule_status"].(string)
	rule, _ := payload["capsule_rule"].(string)
	return status, rule
}

func TestWorkflowPollClassifierDisabledSettlesIndeterminate(t *testing.T) {
	ph := newPollHarness(t)
	id := ph.insertDeferred()
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	status, rule := ph.deferredState(id)
	if status != "unknown" || rule != "abandoned" {
		t.Fatalf("state = %s/%s", status, rule)
	}
	if _, err := os.Stat(filepath.Join(ph.jaxosHome, "jev-shadow.jsonl")); !os.IsNotExist(err) {
		t.Fatal("classifier-off path wrote a shadow line")
	}
}

func TestWorkflowPollDeferredJevPrimary(t *testing.T) {
	ph := newPollHarness(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"status":{"choice":"done","confidence":0.91,"probabilities":{"done":0.91}}},"model":"jev-test","usage":{"input_tokens":12}}`))
	}))
	defer server.Close()
	ph.settings.Integrations.Classifier = true
	ph.jevURL = server.URL
	ph.env["TYPESAFE_API"] = "key"
	id := ph.insertDeferred()
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	status, rule := ph.deferredState(id)
	if status != "done" || rule != "classified" {
		t.Fatalf("state = %s/%s", status, rule)
	}
	raw, err := os.ReadFile(filepath.Join(ph.jaxosHome, "jev-shadow.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var record map[string]any
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(raw))), &record); err != nil {
		t.Fatal(err)
	}
	if record["source"] != "jev" || record["classifier"] != "done" {
		t.Fatalf("shadow = %+v", record)
	}
	jev, _ := record["jev"].(map[string]any)
	if jev["choice"] != "done" {
		t.Fatalf("shadow jev = %+v", jev)
	}
}

func TestWorkflowPollDeferredFallbackOnJevError(t *testing.T) {
	ph := newPollHarness(t)
	jev := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer jev.Close()
	fallback := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"status\":\"waiting\",\"reason\":\"subagent\"}"}}]}`))
	}))
	defer fallback.Close()
	ph.settings.Integrations.Classifier = true
	ph.jevURL = jev.URL
	ph.env["TYPESAFE_API"] = "key"
	ph.env["OPENROUTER_API_KEY_BUILDER"] = "key"
	ph.env["CLASSIFIER_FALLBACK_URL"] = fallback.URL
	id := ph.insertDeferred()
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	status, rule := ph.deferredState(id)
	if status != "waiting" || rule != "classified" {
		t.Fatalf("state = %s/%s", status, rule)
	}
	raw, err := os.ReadFile(filepath.Join(ph.jaxosHome, "jev-shadow.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var record map[string]any
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(raw))), &record); err != nil {
		t.Fatal(err)
	}
	if record["source"] != "deepseek" || record["error"] == nil || record["error"] == "" {
		t.Fatalf("shadow = %+v", record)
	}
}

func TestWorkflowPollDrainIsolatesPerItemErrors(t *testing.T) {
	ph := newPollHarness(t)
	first := ph.insertDeferred()
	second := ph.insertDeferred()
	if err := ph.h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			fmt.Sprintf(`CREATE TRIGGER fail_first BEFORE UPDATE ON workflow_events
			 WHEN OLD.id = %d BEGIN SELECT RAISE(ABORT, 'boom'); END`, first))
		return err
	}); err != nil {
		t.Fatal(err)
	}
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if status, rule := ph.deferredState(first); rule != "deferred" {
		t.Fatalf("first row unexpectedly settled: %s/%s", status, rule)
	}
	if status, rule := ph.deferredState(second); status != "unknown" || rule != "abandoned" {
		t.Fatalf("second row starved: %s/%s", status, rule)
	}
}

func TestWorkflowPollForwardErrorDoesNotStopLaterPhases(t *testing.T) {
	ph := newPollHarness(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer server.Close()
	ph.settings.Integrations.Webhook = true
	ph.env["NOTIFICATION_WEBHOOK_URL"] = server.URL
	ph.env["NOTIFICATION_WEBHOOK_SECRET"] = "s3cret"
	if err := db.SetAfk(context.Background(), ph.h.Writer(), true, ph.now); err != nil {
		t.Fatal(err)
	}
	ph.insertAt(map[string]any{
		"project": "proj", "role": "lead", "type": "attention-needed",
		"source": "behavioral", "emitter": "claude-notification",
		"pane": "%1", "tmux_incarnation": "100:200",
		"payload": map[string]any{"reason": "needs input"},
	}, ph.now, true, false)
	if err := ph.h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`CREATE TRIGGER fail_delivery BEFORE UPDATE ON workflow_events
			 WHEN NEW.delivery = 'delivered' BEGIN SELECT RAISE(ABORT, 'boom'); END`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	runID := "aaaaaaaaaaaa"
	ph.runStarted(runID, nil)
	deferred := ph.insertDeferred()
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) == nil {
		t.Fatal("reap phase did not run after the forward phase failed")
	}
	if _, rule := ph.deferredState(deferred); rule != "abandoned" {
		t.Fatalf("drain phase did not run after the forward phase failed: %s", rule)
	}
}

func TestClassifierURLValidation(t *testing.T) {
	rejected := []string{
		"http://localhost@attacker.example/",
		"http://localhost.attacker.example/",
		"ftp://example.com/",
	}
	for _, raw := range rejected {
		if err := validateClassifierURL(raw); err == nil {
			t.Fatalf("%q must be rejected", raw)
		}
	}
	allowed := []string{
		"https://openrouter.ai/api/v1/chat/completions",
		"http://localhost:9000/classify",
		"http://127.0.0.1:9000/classify",
		"http://[::1]:9000/classify",
	}
	for _, raw := range allowed {
		if err := validateClassifierURL(raw); err != nil {
			t.Fatalf("%q must be allowed: %v", raw, err)
		}
	}
}

func TestClassifierClientRejectsDisallowedRedirect(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://localhost.attacker.example/x", http.StatusFound)
	}))
	defer server.Close()
	ph := newPollHarness(t)
	client := (&workflowPoll{opts: ph.opts()}).classifierClient()
	resp, err := client.Get(server.URL)
	if resp != nil {
		_ = resp.Body.Close()
	}
	if err == nil {
		t.Fatal("redirect to a non-loopback http host must be rejected")
	}
}

func TestWorkflowPollRejectsSymlinkedRunsDirectory(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	outside := t.TempDir()
	outsideRun := filepath.Join(outside, runID)
	if err := os.MkdirAll(outsideRun, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outsideRun, "manifest.json"), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(ph.repo, ".local"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(ph.repo, ".local", "runs")); err != nil {
		t.Fatal(err)
	}
	ph.runStarted(runID, nil)
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) != nil {
		t.Fatal("run behind a symlinked .local/runs was reaped")
	}
	if _, err := os.Stat(filepath.Join(outsideRun, "finished.json")); !os.IsNotExist(err) {
		t.Fatal("reaper wrote outside the repo through .local/runs")
	}
}

func TestWorkflowPollReapCodexCallback(t *testing.T) {
	ph := newPollHarness(t)
	runID := "aaaaaaaaaaaa"
	ph.runDir(runID)
	ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{}`)
	ph.runStarted(runID, func(payload map[string]any) { payload["caller"] = "codex" })
	ph.now = ph.now.Add(time.Minute)
	ph.tick()
	if ph.finishedPayload(runID) == nil {
		t.Fatal("run was not reaped")
	}
	if len(ph.runner.codexCalls) != 1 {
		t.Fatalf("codex calls = %v", ph.runner.codexCalls)
	}
	call := ph.runner.codexCalls[0]
	if !strings.Contains(call, "queue --thread "+testCallbackSession+" --message [JAXFLOW] spec "+runID+" finished — failure") {
		t.Fatalf("codex call = %q", call)
	}
}

func TestWorkflowPollCallbackRejectsSymlinks(t *testing.T) {
	const sentinel = "untouched-outside-content\n"
	runID := "aaaaaaaaaaaa"
	cases := []struct {
		name           string
		setup          func(t *testing.T, ph *pollHarness, outside, outsideFile string)
		expectCallback bool
	}{
		{
			name: "symlinked callbacks dir",
			setup: func(t *testing.T, ph *pollHarness, outside, _ string) {
				if err := os.Symlink(outside, filepath.Join(ph.jaxosHome, "callbacks")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "symlinked session dir",
			setup: func(t *testing.T, ph *pollHarness, outside, _ string) {
				if err := os.MkdirAll(filepath.Join(ph.jaxosHome, "callbacks"), 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outside, filepath.Join(ph.jaxosHome, "callbacks", testCallbackSession)); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "symlinked predictable tmp file",
			setup: func(t *testing.T, ph *pollHarness, _, outsideFile string) {
				dir := filepath.Join(ph.jaxosHome, "callbacks", testCallbackSession)
				if err := os.MkdirAll(dir, 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(dir, runID+".line"), []byte("stale-sentinel\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outsideFile, filepath.Join(dir, runID+".line.tmp")); err != nil {
					t.Fatal(err)
				}
			},
			expectCallback: true,
		},
		{
			name: "symlinked destination file",
			setup: func(t *testing.T, ph *pollHarness, _, outsideFile string) {
				dir := filepath.Join(ph.jaxosHome, "callbacks", testCallbackSession)
				if err := os.MkdirAll(dir, 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outsideFile, filepath.Join(dir, runID+".line")); err != nil {
					t.Fatal(err)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ph := newPollHarness(t)
			outside := t.TempDir()
			outsideFile := filepath.Join(outside, "target.txt")
			if err := os.WriteFile(outsideFile, []byte(sentinel), 0o600); err != nil {
				t.Fatal(err)
			}
			tc.setup(t, ph, outside, outsideFile)
			ph.runDir(runID)
			ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{}`)
			ph.runStarted(runID, nil)
			ph.now = ph.now.Add(time.Minute)
			ph.tick()

			gotOutside, err := os.ReadFile(outsideFile)
			if err != nil {
				t.Fatal(err)
			}
			if string(gotOutside) != sentinel {
				t.Fatalf("outside target modified: %q", string(gotOutside))
			}
			if _, err := os.Stat(filepath.Join(outside, runID+".line")); !os.IsNotExist(err) {
				t.Fatal("callback leaked into outside directory")
			}
			if _, err := os.Stat(filepath.Join(outside, testCallbackSession, runID+".line")); !os.IsNotExist(err) {
				t.Fatal("callback leaked into outside session directory")
			}
			if tc.expectCallback {
				wantLine := "[JAXFLOW] spec " + runID + " finished — failure · worker — worker interrupted — no cause emitted — no report\n"
				raw, err := os.ReadFile(ph.callbackPath(runID))
				if err != nil {
					t.Fatalf("expected valid callback despite stale .tmp symlink: %v", err)
				}
				if string(raw) != wantLine {
					t.Fatalf("callback line = %q; want %q", string(raw), wantLine)
				}
				info, err := os.Stat(ph.callbackPath(runID))
				if err != nil {
					t.Fatal(err)
				}
				if info.Mode().Perm() != 0o600 {
					t.Fatalf("callback mode = %o, want 0600", info.Mode().Perm())
				}
			}
		})
	}
}

func TestWorkflowPollUnreadableSettingsKeepsDeferredPending(t *testing.T) {
	t.Run("malformed settings recovers on next tick", func(t *testing.T) {
		ph := newPollHarness(t)
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{"answers":{"status":{"choice":"done","confidence":0.95,"probabilities":{"done":0.95}}},"model":"jev-test"}`))
		}))
		defer server.Close()
		ph.jevURL = server.URL
		ph.env["TYPESAFE_API"] = "key"
		id := ph.insertDeferred()

		settingsPath := filepath.Join(ph.jaxosHome, "settings.json")
		if err := os.WriteFile(settingsPath, []byte(`{corrupt`), 0o600); err != nil {
			t.Fatal(err)
		}
		opts := ph.opts()
		opts.Settings = nil
		ph.now = ph.now.Add(time.Minute)
		err := WorkflowPollWorker(opts).Run(context.Background())
		if !errors.Is(err, core.ErrSettingsMalformed) {
			t.Fatalf("err = %v, want ErrSettingsMalformed", err)
		}
		if status, rule := ph.deferredState(id); rule != "deferred" {
			t.Fatalf("deferred row settled on malformed settings: %s/%s", status, rule)
		}

		ph.settings.Integrations.Classifier = true
		valid, err := json.Marshal(ph.settings)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(settingsPath, valid, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := WorkflowPollWorker(opts).Run(context.Background()); err != nil {
			t.Fatalf("recovery tick: %v", err)
		}
		if status, rule := ph.deferredState(id); status != "done" || rule != "classified" {
			t.Fatalf("recovery state = %s/%s, want done/classified", status, rule)
		}
	})

	t.Run("unreadable settings file leaves deferred row pending", func(t *testing.T) {
		ph := newPollHarness(t)
		id := ph.insertDeferred()
		if err := os.Mkdir(filepath.Join(ph.jaxosHome, "settings.json"), 0o700); err != nil {
			t.Fatal(err)
		}
		opts := ph.opts()
		opts.Settings = nil
		ph.now = ph.now.Add(time.Minute)
		err := WorkflowPollWorker(opts).Run(context.Background())
		if !errors.Is(err, core.ErrSettingsUnreadable) {
			t.Fatalf("err = %v, want ErrSettingsUnreadable", err)
		}
		if status, rule := ph.deferredState(id); rule != "deferred" {
			t.Fatalf("deferred row settled on unreadable settings: %s/%s", status, rule)
		}
	})
}

type blockingCancelRunner struct {
	mu          sync.Mutex
	tmuxTargets []string
	gitCalls    int
	started     chan struct{}
	once        sync.Once
}

func (r *blockingCancelRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	switch cmd.Name {
	case "tmux":
		for i, arg := range cmd.Args {
			if arg == "-t" && i+1 < len(cmd.Args) {
				r.mu.Lock()
				r.tmuxTargets = append(r.tmuxTargets, cmd.Args[i+1])
				r.mu.Unlock()
			}
		}
		return host.CommandResult{ExitCode: 1}, nil
	case "git":
		r.mu.Lock()
		r.gitCalls++
		r.mu.Unlock()
		r.once.Do(func() { close(r.started) })
		<-ctx.Done()
		return host.CommandResult{}, ctx.Err()
	default:
		return host.CommandResult{ExitCode: 1}, nil
	}
}

func TestWorkflowPollReapCancellationStopsBacklog(t *testing.T) {
	ph := newPollHarness(t)
	cand1 := "aaaaaaaaaaaa"
	cand2 := "bbbbbbbbbbbb"
	for _, runID := range []string{cand1, cand2} {
		dir := ph.runDir(runID)
		manifest, _ := json.Marshal(map[string]any{"worktree": ph.repo})
		ph.writeFile(filepath.Join(dir, "manifest.json"), string(manifest))
		ph.runStarted(runID, nil)
	}
	ph.now = ph.now.Add(time.Minute)

	runner := &blockingCancelRunner{started: make(chan struct{})}
	opts := ph.opts()
	opts.Runner = runner

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- WorkflowPollWorker(opts).Run(ctx)
	}()

	select {
	case <-runner.started:
	case <-time.After(3 * time.Second):
		t.Fatal("git helper for candidate 1 did not start")
	}
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("poll worker did not exit promptly on cancellation")
	}

	if ph.finishedPayload(cand1) != nil || ph.finishedPayload(cand2) != nil {
		t.Fatal("cancelled poll still synthesized run-finished events")
	}
	if _, err := os.Stat(filepath.Join(ph.runDir(cand1), "finished.json")); !os.IsNotExist(err) {
		t.Fatal("cancelled poll wrote finished.json spool for candidate 1")
	}
	if _, err := os.Stat(ph.callbackPath(cand1)); !os.IsNotExist(err) {
		t.Fatal("cancelled poll wrote callback for candidate 1")
	}
	runner.mu.Lock()
	defer runner.mu.Unlock()
	if runner.gitCalls != 1 {
		t.Fatalf("git calls = %d, want 1", runner.gitCalls)
	}
	for _, target := range runner.tmuxTargets {
		if target == "sess-"+cand2 {
			t.Fatalf("candidate 2 was processed after cancellation: tmuxTargets=%v", runner.tmuxTargets)
		}
	}
}

func TestWorkflowPollChildLogBoundedTail(t *testing.T) {
	const secret = "sk-1234567890abcdefghijklmnop"

	t.Run("multi-MB log extracts and redacts final runtime error", func(t *testing.T) {
		ph := newPollHarness(t)
		runID := "aaaaaaaaaaaa"
		dir := ph.runDir(runID)
		ph.writeFile(filepath.Join(dir, "manifest.json"), `{}`)

		var content strings.Builder
		paddingLine := "{\"type\":\"text\",\"part\":{\"text\":\"" + strings.Repeat("x", 1024) + "\"}}\n"
		for content.Len() < 1536*1024 {
			content.WriteString(paddingLine)
		}
		content.WriteString(`{"type":"error","error":{"name":"APIError","data":{"statusCode":401,"message":"bad key ` + secret + `"}}}` + "\n")
		logPath := filepath.Join(dir, "child.log")
		ph.writeFile(logPath, content.String())

		tail, truncated, ok := readTailNoFollow(logPath, childLogTailCap)
		if !ok || !truncated || len(tail) != childLogTailCap {
			t.Fatalf("readTailNoFollow = (len=%d, truncated=%v, ok=%v)", len(tail), truncated, ok)
		}

		ph.runStarted(runID, nil)
		ph.now = ph.now.Add(time.Minute)
		ph.tick()

		payload := ph.finishedPayload(runID)
		if payload == nil {
			t.Fatal("run was not reaped")
		}
		diagnostic, _ := payload["diagnostic"].(string)
		if payload["stage"] != "runtime" || diagnostic != "APIError 401 bad key [REDACTED]" {
			t.Fatalf("payload = %+v", payload)
		}
		if strings.Contains(diagnostic, secret) {
			t.Fatalf("secret leaked into diagnostic: %q", diagnostic)
		}
	})

	t.Run("oversized final line falls back safely", func(t *testing.T) {
		for _, trailingNL := range []bool{true, false} {
			ph := newPollHarness(t)
			runID := "bbbbbbbbbbbb"
			dir := ph.runDir(runID)
			ph.writeFile(filepath.Join(dir, "manifest.json"), `{}`)

			oversized := `{"type":"error","error":{"name":"APIError","data":{"statusCode":500,"message":"` +
				strings.Repeat("a", childLogTailCap+32*1024) + " " + secret + `"}}}`
			if trailingNL {
				oversized += "\n"
			}
			logPath := filepath.Join(dir, "child.log")
			ph.writeFile(logPath, "{\"type\":\"text\"}\n"+oversized)

			tail, truncated, ok := readTailNoFollow(logPath, childLogTailCap)
			if !ok || !truncated || len(tail) > childLogTailCap {
				t.Fatalf("readTailNoFollow = (len=%d, truncated=%v, ok=%v)", len(tail), truncated, ok)
			}

			worker := &workflowPoll{opts: ph.opts()}
			stage, diagnostic := worker.streamStageDiagnostic(ph.repo, dir)
			if stage != "worker" || diagnostic != "worker interrupted — no cause emitted" {
				t.Fatalf("trailingNL=%v got (%q, %q)", trailingNL, stage, diagnostic)
			}
			if strings.Contains(diagnostic, secret) {
				t.Fatalf("secret leaked into fallback diagnostic: %q", diagnostic)
			}
		}
	})

	t.Run("synthetic multiline marker redaction leaves worker fallback", func(t *testing.T) {
		ph := newPollHarness(t)
		runID := "cccccccccccc"
		dir := ph.runDir(runID)
		ph.writeFile(filepath.Join(dir, "manifest.json"), `{}`)
		logText := "-----BEGIN PRIVATE KEY-----\n" +
			`{"type":"error","name":"synthetic-payload -----END PRIVATE KEY-----"}`
		ph.writeFile(filepath.Join(dir, "child.log"), logText)
		ph.runStarted(runID, nil)
		ph.now = ph.now.Add(time.Minute)
		ph.tick()

		payload := ph.finishedPayload(runID)
		if payload == nil {
			t.Fatal("run was not reaped")
		}
		if payload["stage"] != "worker" || payload["diagnostic"] != "worker interrupted — no cause emitted" {
			t.Fatalf("payload = %+v", payload)
		}
		raw, err := json.Marshal(payload)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(raw), "synthetic-payload") {
			t.Fatalf("marker payload leaked into finished event: %s", raw)
		}
	})
}
