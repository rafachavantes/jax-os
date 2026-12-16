package flow

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

type flowFakeAgyRunner struct {
	calls atomic.Int32
	fail  atomic.Bool
}

func (r *flowFakeAgyRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	r.calls.Add(1)
	if r.fail.Load() {
		return host.CommandResult{ExitCode: 1, Stdout: `{"response":{},"error":"rpc unavailable"}`}, fmt.Errorf("exit 1")
	}
	convID := cmd.Args[len(cmd.Args)-2]
	return host.CommandResult{
		Stdout:   fmt.Sprintf(`{"response":{"sendMessage":{"recipientId":%q,"content":"ok"}}}`, convID),
		ExitCode: 0,
	}, nil
}

func shortFlowSocketDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("/tmp", "jx-fl-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

func TestDispatchAgyPreTmuxRegistrationAndWorkerDirectCallback(t *testing.T) {
	const convID = "11111111-1111-4111-8111-111111111111"
	const runID = "aaaaaaaaaaaa"

	sockDir := shortFlowSocketDir(t)
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()

	runner := &flowFakeAgyRunner{}
	reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
		Runner:     runner,
		ResolveAgy: func() string { return "/usr/local/bin/agy" },
		UserHome:   sockDir,
		PathEnv:    "/usr/local/bin",
	})
	srv, err := workflow.StartAgySocketServer(sockDir, reg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srv.Close(context.Background()) }()

	h := newDispatchHarness(t)
	h.runIDs = []string{runID}
	h.e.AgySocketPath = srv.SockPath()
	h.e.LookupEnv = func(key string) string {
		switch key {
		case "ANTIGRAVITY_AGENT":
			return "1"
		case "ANTIGRAVITY_CONVERSATION_ID":
			return convID
		case "ANTIGRAVITY_LS_ADDRESS":
			return ln.Addr().String()
		case "ANTIGRAVITY_CSRF_TOKEN":
			return "csrf-secret-xyz"
		}
		return ""
	}

	// Simulate an immediately-completing worker right when tmux new-session is called.
	var sawTmuxEnvFlags bool
	var deliveredDuringLaunch bool
	h.onTmuxNew = func(argv []string) {
		joined := strings.Join(argv, " ")
		if strings.Contains(joined, "-e ANTIGRAVITY_CSRF_TOKEN= -e ANTIGRAVITY_LS_ADDRESS= -e JAXOS_HOME="+h.jaxosHome) &&
			strings.Contains(joined, "JAXOS_HOME="+shellQuote(h.jaxosHome)) {
			sawTmuxEnvFlags = true
		}
		manifest := map[string]any{
			"caller":         "agy",
			"caller_session": convID,
			"run_id":         runID,
			"kind":           "spec",
			"no_callback":    false,
		}
		sendCallback(h.e, manifest, "spec", "approve", nil, nil, nil, "ok", false)
		if runner.calls.Load() == 1 {
			deliveredDuringLaunch = true
		}
	}

	specPath := h.writeFile("spec.md", "## Goal\n", 0o600)
	gotRunID, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
	if err != nil {
		t.Fatalf("DispatchReview: %v", err)
	}
	if gotRunID != runID {
		t.Fatalf("runID = %q", gotRunID)
	}
	if !sawTmuxEnvFlags {
		t.Fatalf("tmux new-session missing -e flags: %v", h.tmuxCalls)
	}
	if !deliveredDuringLaunch {
		t.Fatal("endpoint was not registered before tmux new-session")
	}
	if _, statErr := os.Stat(filepath.Join(h.e.CallbacksRoot, convID, runID+".line")); !os.IsNotExist(statErr) {
		t.Fatalf(".line file must not be written when direct delivery succeeds: %v", statErr)
	}

	// Worker fallback to .line when direct delivery fails (ok:false or socket unreachable).
	runner.fail.Store(true)
	manifestFail := map[string]any{
		"caller": "agy", "caller_session": convID, "run_id": "bbbbbbbbbbbb", "kind": "spec", "no_callback": false,
	}
	sendCallback(h.e, manifestFail, "spec", "reject", nil, nil, nil, "ok", false)
	if _, err := os.Stat(filepath.Join(h.e.CallbacksRoot, convID, "bbbbbbbbbbbb.line")); err != nil {
		t.Fatalf("expected .line fallback on ok:false: %v", err)
	}

	h.e.AgySocketPath = filepath.Join(sockDir, "missing.sock")
	manifestDown := map[string]any{
		"caller": "agy", "caller_session": convID, "run_id": "cccccccccccc", "kind": "build", "no_callback": false,
	}
	sendCallback(h.e, manifestDown, "build", "success", nil, nil, nil, "ok", false)
	if _, err := os.Stat(filepath.Join(h.e.CallbacksRoot, convID, "cccccccccccc.line")); err != nil {
		t.Fatalf("expected .line fallback when socket unreachable: %v", err)
	}
}

func TestDispatchAgyBestEffortAndSuppression(t *testing.T) {
	const convID = "11111111-1111-4111-8111-111111111111"
	h := newDispatchHarness(t)
	h.runIDs = []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
	h.e.AgySocketPath = filepath.Join(t.TempDir(), "nonexistent.sock")
	h.e.LookupEnv = func(key string) string {
		switch key {
		case "ANTIGRAVITY_AGENT":
			return "1"
		case "ANTIGRAVITY_CONVERSATION_ID":
			return convID
		case "ANTIGRAVITY_LS_ADDRESS":
			return "127.0.0.1:41234"
		case "ANTIGRAVITY_CSRF_TOKEN":
			return "super-secret-token-value"
		}
		return ""
	}
	specPath := h.writeFile("spec.md", "## Goal\n", 0o600)
	if _, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"}); err != nil {
		t.Fatalf("dispatch must succeed when unix socket unavailable: %v", err)
	}
	if strings.Contains(h.errb.String(), "super-secret-token-value") {
		t.Fatalf("stderr leaked CSRF token: %q", h.errb.String())
	}
	if !strings.Contains(h.errb.String(), "agy callback registration skipped") {
		t.Fatalf("expected warning on stderr, got %q", h.errb.String())
	}

	// no_callback suppresses registration warning completely.
	h.errb.Reset()
	if _, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p2", NoCallback: true}); err != nil {
		t.Fatalf("dispatch --no-callback: %v", err)
	}
	if strings.Contains(h.errb.String(), "agy callback registration") {
		t.Fatalf("no_callback must suppress agy registration: %q", h.errb.String())
	}
}

func TestOpenValidatedCallbackSessionDirAncestorSymlinkAndFreshHome(t *testing.T) {
	const convID = "11111111-1111-4111-8111-111111111111"
	const runID = "aaaaaaaaaaaa"

	t.Run("rejects symlinked ancestor above JaxosHome", func(t *testing.T) {
		root := t.TempDir()
		realParent := filepath.Join(root, "real")
		if err := os.MkdirAll(realParent, 0o700); err != nil {
			t.Fatal(err)
		}
		linkParent := filepath.Join(root, "link")
		if err := os.Symlink(realParent, linkParent); err != nil {
			t.Fatal(err)
		}
		e, _, errb := testEnv(t)
		e.JaxosHome = filepath.Join(linkParent, ".jax-os")
		e.CallbacksRoot = filepath.Join(e.JaxosHome, "callbacks")

		if ok := writeCallbackFile(e, convID, runID, ".line", "[JAXFLOW] hi\n", "callback delivery"); ok {
			t.Fatal("expected symlinked ancestor to be rejected")
		}
		if !strings.Contains(errb.String(), "path-unsafe") {
			t.Fatalf("stderr = %q, want path-unsafe", errb.String())
		}
		if _, err := os.Stat(filepath.Join(realParent, ".jax-os")); !os.IsNotExist(err) {
			t.Fatalf("created directory through symlinked ancestor: %v", err)
		}
	})

	t.Run("creates fresh non-existent JaxosHome safely", func(t *testing.T) {
		root := t.TempDir()
		e, _, errb := testEnv(t)
		e.JaxosHome = filepath.Join(root, "fresh-home", ".jax-os")
		e.CallbacksRoot = filepath.Join(e.JaxosHome, "callbacks")

		if ok := writeCallbackFile(e, convID, runID, ".line", "[JAXFLOW] ok\n", "callback delivery"); !ok {
			t.Fatalf("fresh home callback write failed: %q", errb.String())
		}
		raw, err := os.ReadFile(filepath.Join(e.CallbacksRoot, convID, runID+".line"))
		if err != nil || string(raw) != "[JAXFLOW] ok\n" {
			t.Fatalf("written file = %q, %v", raw, err)
		}
	})

	t.Run("bounds directory lock wait and cleans up temp file on timeout", func(t *testing.T) {
		origWait := callbackDirLockWait
		callbackDirLockWait = 50 * time.Millisecond
		defer func() { callbackDirLockWait = origWait }()

		e, _, errb := testEnv(t)
		sessionDir := filepath.Join(e.CallbacksRoot, convID)
		if err := os.MkdirAll(sessionDir, 0o700); err != nil {
			t.Fatal(err)
		}
		lockFD, err := unix.Open(sessionDir, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
		if err != nil {
			t.Fatalf("open sessionDir: %v", err)
		}
		if err := unix.Flock(lockFD, unix.LOCK_EX); err != nil {
			_ = unix.Close(lockFD)
			t.Fatalf("flock sessionDir: %v", err)
		}
		defer func() {
			_ = unix.Flock(lockFD, unix.LOCK_UN)
			_ = unix.Close(lockFD)
		}()

		start := time.Now()
		ok := writeCallbackFile(e, convID, runID, ".line", "[JAXFLOW] locked\n", "callback delivery")
		elapsed := time.Since(start)
		if ok {
			t.Fatal("expected writeCallbackFile to fail under held directory lock")
		}
		if elapsed >= 500*time.Millisecond {
			t.Fatalf("writeCallbackFile stalled for %v under held lock, want < 500ms", elapsed)
		}
		if !strings.Contains(errb.String(), "write-error") {
			t.Fatalf("stderr = %q, want write-error", errb.String())
		}
		entries, err := os.ReadDir(sessionDir)
		if err != nil {
			t.Fatalf("ReadDir: %v", err)
		}
		if len(entries) != 0 {
			t.Fatalf("expected temp file cleaned up on lock timeout, found %d entries", len(entries))
		}

		sentinel := []byte("sentinel-line\n")
		target := filepath.Join(sessionDir, runID+".line")
		if err := os.WriteFile(target, sentinel, 0o600); err != nil {
			t.Fatalf("seed target: %v", err)
		}
		errb.Reset()
		start = time.Now()
		ok = writeCallbackFile(e, convID, runID, ".line", "[JAXFLOW] locked again\n", "callback delivery")
		elapsed = time.Since(start)
		if ok {
			t.Fatal("expected second writeCallbackFile to fail under held directory lock")
		}
		if elapsed >= 500*time.Millisecond {
			t.Fatalf("second writeCallbackFile stalled for %v under held lock, want < 500ms", elapsed)
		}
		if !strings.Contains(errb.String(), "write-error") {
			t.Fatalf("second stderr = %q, want write-error", errb.String())
		}
		entries, err = os.ReadDir(sessionDir)
		if err != nil {
			t.Fatalf("ReadDir after second attempt: %v", err)
		}
		if len(entries) != 1 || entries[0].Name() != runID+".line" {
			t.Fatalf("expected only sentinel target after timeout, got %v", entries)
		}
		raw, err := os.ReadFile(target)
		if err != nil {
			t.Fatalf("read sentinel target: %v", err)
		}
		if string(raw) != string(sentinel) {
			t.Fatalf("sentinel target modified: %q", raw)
		}
		for _, entry := range entries {
			if strings.HasSuffix(entry.Name(), ".tmp") {
				t.Fatalf("temp file left behind: %s", entry.Name())
			}
		}
	})
}

func TestTmuxEnvStrippingFreshAndStaleServers(t *testing.T) {
	if _, err := exec.LookPath("tmux"); err != nil {
		t.Skip("tmux not installed")
	}

	t.Setenv("ANTIGRAVITY_CSRF_TOKEN", "parent-csrf-secret")
	t.Setenv("ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:49999")
	t.Setenv("ANTIGRAVITY_AGENT", "1")

	waitForFile := func(t *testing.T, path string) string {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if raw, err := os.ReadFile(path); err == nil && len(raw) > 0 {
				return string(raw)
			}
			time.Sleep(25 * time.Millisecond)
		}
		t.Fatalf("timed out waiting for %s", path)
		return ""
	}

	t.Run("fresh tmux server via defaultRun inherits zero ANTIGRAVITY vars", func(t *testing.T) {
		sockName := fmt.Sprintf("jx-fresh-%d", time.Now().UnixNano())
		defer func() { _ = exec.Command("tmux", "-L", sockName, "kill-server").Run() }()

		tmpDir := t.TempDir()
		outTmp := filepath.Join(tmpDir, "worker-env.tmp")
		outFile := filepath.Join(tmpDir, "worker-env.txt")
		gateFile := filepath.Join(tmpDir, "keep-alive.gate")
		if err := os.WriteFile(gateFile, []byte("hold"), 0o600); err != nil {
			t.Fatal(err)
		}
		defer func() { _ = os.Remove(gateFile) }()

		// Keep the sole pane alive through show-environment -g (bounded at 10s).
		script := fmt.Sprintf(
			"env > %s && mv %s %s; i=0; while [ -f %s ] && [ $i -lt 200 ]; do sleep 0.05; i=$((i+1)); done",
			shellQuote(outTmp), shellQuote(outTmp), shellQuote(outFile), shellQuote(gateFile),
		)
		cmd := "env -u ANTIGRAVITY_CSRF_TOKEN -u ANTIGRAVITY_LS_ADDRESS JAXFLOW_ONESHOT=1 /bin/sh -c " + shellQuote(script)
		res := defaultRun([]string{
			"tmux", "-L", sockName, "new-session", "-d", "-s", "w1",
			"-e", "ANTIGRAVITY_CSRF_TOKEN=", "-e", "ANTIGRAVITY_LS_ADDRESS=",
			cmd,
		}, "")
		if res.Code != 0 {
			t.Fatalf("tmux new-session failed: %+v", res)
		}
		workerEnv := waitForFile(t, outFile)
		for _, forbidden := range []string{"ANTIGRAVITY_CSRF_TOKEN", "ANTIGRAVITY_LS_ADDRESS", "ANTIGRAVITY_AGENT"} {
			if strings.Contains(workerEnv, forbidden) {
				t.Fatalf("fresh tmux worker env leaked %s:\n%s", forbidden, workerEnv)
			}
		}
		globalEnv := defaultRun([]string{"tmux", "-L", sockName, "show-environment", "-g"}, "")
		if globalEnv.Code != 0 {
			t.Fatalf("tmux show-environment -g failed (code=%d, stderr=%q)", globalEnv.Code, globalEnv.Stderr)
		}
		for _, forbidden := range []string{"ANTIGRAVITY_CSRF_TOKEN", "ANTIGRAVITY_LS_ADDRESS", "ANTIGRAVITY_AGENT"} {
			if strings.Contains(globalEnv.Stdout, forbidden) {
				t.Fatalf("fresh tmux global env leaked %s:\n%s", forbidden, globalEnv.Stdout)
			}
		}
	})

	t.Run("pre-seeded stale tmux server clears vars before shell and worker run", func(t *testing.T) {
		sockName := fmt.Sprintf("jx-stale-%d", time.Now().UnixNano())
		defer func() { _ = exec.Command("tmux", "-L", sockName, "kill-server").Run() }()

		// Start an existing tmux server with stale global credentials.
		if out, err := exec.Command("tmux", "-L", sockName, "new-session", "-d", "-s", "anchor", "sleep 30").CombinedOutput(); err != nil {
			t.Fatalf("seed tmux server: %v (%s)", err, out)
		}
		for _, kv := range [][2]string{
			{"ANTIGRAVITY_CSRF_TOKEN", "stale-global-csrf"},
			{"ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:48888"},
		} {
			if out, err := exec.Command("tmux", "-L", sockName, "set-environment", "-g", kv[0], kv[1]).CombinedOutput(); err != nil {
				t.Fatalf("set-environment %s: %v (%s)", kv[0], err, out)
			}
		}

		shellFile := filepath.Join(t.TempDir(), "shell-env.txt")
		workerFile := filepath.Join(t.TempDir(), "worker-env.txt")
		// Record what /bin/sh sees BEFORE env -u, then what worker sees AFTER env -u.
		cmd := fmt.Sprintf(
			"printf 'shell=%%s|%%s\\n' \"$ANTIGRAVITY_CSRF_TOKEN\" \"$ANTIGRAVITY_LS_ADDRESS\" > %s; env -u ANTIGRAVITY_CSRF_TOKEN -u ANTIGRAVITY_LS_ADDRESS JAXFLOW_ONESHOT=1 /bin/sh -c %s",
			shellQuote(shellFile),
			shellQuote("env > "+shellQuote(workerFile)),
		)
		res := defaultRun([]string{
			"tmux", "-L", sockName, "new-session", "-d", "-s", "w2",
			"-e", "ANTIGRAVITY_CSRF_TOKEN=", "-e", "ANTIGRAVITY_LS_ADDRESS=",
			cmd,
		}, "")
		if res.Code != 0 {
			t.Fatalf("tmux new-session on stale server failed: %+v", res)
		}
		shellSeen := waitForFile(t, shellFile)
		if strings.TrimSpace(shellSeen) != "shell=|" {
			t.Fatalf("shell saw stale tmux global env: %q", shellSeen)
		}
		workerEnv := waitForFile(t, workerFile)
		for _, forbidden := range []string{"ANTIGRAVITY_CSRF_TOKEN", "ANTIGRAVITY_LS_ADDRESS", "stale-global-csrf", "48888"} {
			if strings.Contains(workerEnv, forbidden) {
				t.Fatalf("worker env leaked %s:\n%s", forbidden, workerEnv)
			}
		}
	})
}

func TestHelperFlowWorkerCallback(t *testing.T) {
	if os.Getenv("GO_WANT_HELPER_WORKER") != "1" {
		t.Skip("helper process for TestDispatchStaleTmuxJaxosHomeReachesRegisteredSocket")
	}
	var manifestPath string
	for i := 0; i < len(os.Args)-1; i++ {
		if os.Args[i] == "--run-worker" {
			manifestPath = os.Args[i+1]
			break
		}
	}
	if manifestPath == "" {
		t.Fatalf("missing --run-worker <manifest> in args: %v", os.Args)
	}
	if os.Getenv("JAXFLOW_ONESHOT") != "1" {
		t.Fatalf("detached worker missing JAXFLOW_ONESHOT=1")
	}
	if os.Getenv("ANTIGRAVITY_CSRF_TOKEN") != "" || os.Getenv("ANTIGRAVITY_LS_ADDRESS") != "" {
		t.Fatalf("detached worker inherited ANTIGRAVITY_* vars")
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("read manifest %s: %v", manifestPath, err)
	}
	var manifest map[string]any
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatalf("decode manifest: %v", err)
	}
	// Resolve JAXOS_HOME from the actual detached worker process environment.
	e := DefaultEnv()
	sendCallback(e, manifest, strValue(manifest, "kind"), "approve", nil, nil, nil, "ok", false)
}

func TestDispatchStaleTmuxJaxosHomeReachesRegisteredSocket(t *testing.T) {
	if _, err := exec.LookPath("tmux"); err != nil {
		t.Skip("tmux not installed")
	}

	const convID = "22222222-2222-4222-8222-222222222222"
	const runID = "dddddddddddd"

	sockDir := shortFlowSocketDir(t)
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()

	runner := &flowFakeAgyRunner{}
	reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
		Runner:     runner,
		ResolveAgy: func() string { return "/usr/local/bin/agy" },
		UserHome:   sockDir,
		PathEnv:    "/usr/local/bin",
	})
	srv, err := workflow.StartAgySocketServer(sockDir, reg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srv.Close(context.Background()) }()

	sockName := fmt.Sprintf("jx-home-%d", time.Now().UnixNano())
	defer func() { _ = exec.Command("tmux", "-L", sockName, "kill-server").Run() }()
	if out, err := exec.Command("tmux", "-L", sockName, "new-session", "-d", "-s", "anchor", "sleep 30").CombinedOutput(); err != nil {
		t.Fatalf("seed tmux server: %v (%s)", err, out)
	}
	for _, kv := range [][2]string{
		{"JAXOS_HOME", "/tmp/stale-wrong-jaxos-home"},
		{"ANTIGRAVITY_CSRF_TOKEN", "stale-global-csrf"},
		{"ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:48888"},
	} {
		if out, err := exec.Command("tmux", "-L", sockName, "set-environment", "-g", kv[0], kv[1]).CombinedOutput(); err != nil {
			t.Fatalf("set-environment %s: %v (%s)", kv[0], err, out)
		}
	}

	// Build a wrapper named "jaxflow" that execs this compiled test binary into
	// TestHelperFlowWorkerCallback inside the real detached tmux worker session.
	testBin, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	wrapperPath := filepath.Join(t.TempDir(), "jaxflow")
	wrapperScript := fmt.Sprintf(
		"#!/bin/sh\nexec env GO_WANT_HELPER_WORKER=1 %s -test.run='^TestHelperFlowWorkerCallback$' -- \"$@\"\n",
		shellQuote(testBin),
	)
	if err := os.WriteFile(wrapperPath, []byte(wrapperScript), 0o700); err != nil {
		t.Fatal(err)
	}

	h := newDispatchHarness(t)
	h.runIDs = []string{runID}
	h.jaxosHome = sockDir
	h.writeAgentSettings()
	h.e.JaxosHome = sockDir
	h.e.CallbacksRoot = filepath.Join(sockDir, "callbacks")
	h.e.AgySocketPath = ""
	h.e.Executable = func() (string, error) { return wrapperPath, nil }
	h.e.LookupEnv = func(key string) string {
		switch key {
		case "ANTIGRAVITY_AGENT":
			return "1"
		case "ANTIGRAVITY_CONVERSATION_ID":
			return convID
		case "ANTIGRAVITY_LS_ADDRESS":
			return ln.Addr().String()
		case "ANTIGRAVITY_CSRF_TOKEN":
			return "tok-stale-home"
		}
		return ""
	}
	h.e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 0 && argv[0] == "tmux" {
			rewritten := append([]string{"tmux", "-L", sockName}, argv[1:]...)
			return defaultRun(rewritten, cwd)
		}
		return defaultRun(argv, cwd)
	}

	specPath := h.writeFile("spec.md", "## Goal\n", 0o600)
	if _, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"}); err != nil {
		t.Fatalf("DispatchReview: %v (stderr=%q)", err, h.errb.String())
	}

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if runner.calls.Load() == 1 {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if runner.calls.Load() != 1 {
		lineRaw, _ := os.ReadFile(filepath.Join(sockDir, "callbacks", convID, runID+".line"))
		t.Fatalf("detached worker did not reach registered socket via process JAXOS_HOME: calls=%d fallback_line=%q", runner.calls.Load(), lineRaw)
	}
	if _, err := os.Stat(filepath.Join(sockDir, "callbacks", convID, runID+".line")); !os.IsNotExist(err) {
		t.Fatalf(".line file must not be written when direct worker delivery succeeds: %v", err)
	}
}
