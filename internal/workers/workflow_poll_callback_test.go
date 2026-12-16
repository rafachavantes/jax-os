package workers

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

type workersFakeAgyRunner struct {
	calls atomic.Int32
	fail  bool
}

func (r *workersFakeAgyRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	r.calls.Add(1)
	if r.fail {
		return host.CommandResult{ExitCode: 1, Stdout: `{"response":{},"error":"rpc unavailable"}`}, errors.New("exit 1")
	}
	convID := cmd.Args[len(cmd.Args)-2]
	return host.CommandResult{
		Stdout:   fmt.Sprintf(`{"response":{"sendMessage":{"recipientId":%q,"content":"ok"}}}`, convID),
		ExitCode: 0,
	}, nil
}

func newWorkersAgyRegistry(t *testing.T, runner host.CmdRunner) (*workflow.AgyEndpointRegistry, func()) {
	t.Helper()
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
		Runner:     runner,
		ResolveAgy: func() string { return "/usr/local/bin/agy" },
		UserHome:   t.TempDir(),
		PathEnv:    "/usr/local/bin",
		Logger:     slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err := reg.Register(testCallbackSession, ln.Addr().String(), "tok-reaper"); err != nil {
		_ = ln.Close()
		t.Fatalf("Register: %v", err)
	}
	return reg, func() { _ = ln.Close() }
}

func TestWorkflowPollReapAgyDirectCallbackAndFallback(t *testing.T) {
	t.Run("direct delivery succeeds and skips .line file", func(t *testing.T) {
		ph := newPollHarness(t)
		runner := &workersFakeAgyRunner{}
		reg, cleanup := newWorkersAgyRegistry(t, runner)
		defer cleanup()

		runID := "aaaaaaaaaaaa"
		ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{}`)
		ph.runStarted(runID, func(payload map[string]any) { payload["caller"] = "agy" })
		ph.now = ph.now.Add(time.Minute)

		opts := ph.opts()
		opts.AgyEndpoints = reg
		if err := WorkflowPollWorker(opts).Run(context.Background()); err != nil {
			t.Fatalf("poll run: %v", err)
		}
		if runner.calls.Load() != 1 {
			t.Fatalf("agy runner calls = %d, want 1", runner.calls.Load())
		}
		if _, err := os.Stat(ph.callbackPath(runID)); !os.IsNotExist(err) {
			t.Fatalf(".line file must not be written when direct delivery succeeds: %v", err)
		}
	})

	t.Run("direct delivery failure falls back to .line", func(t *testing.T) {
		ph := newPollHarness(t)
		runner := &workersFakeAgyRunner{fail: true}
		reg, cleanup := newWorkersAgyRegistry(t, runner)
		defer cleanup()

		runID := "bbbbbbbbbbbb"
		ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{}`)
		ph.runStarted(runID, func(payload map[string]any) { payload["caller"] = "agy" })
		ph.now = ph.now.Add(time.Minute)

		opts := ph.opts()
		opts.AgyEndpoints = reg
		if err := WorkflowPollWorker(opts).Run(context.Background()); err != nil {
			t.Fatalf("poll run: %v", err)
		}
		raw, err := os.ReadFile(ph.callbackPath(runID))
		if err != nil || !strings.Contains(string(raw), "[JAXFLOW] spec "+runID) {
			t.Fatalf("fallback .line = %q, %v", raw, err)
		}
	})

	t.Run("nil AgyEndpoints registry falls back to .line", func(t *testing.T) {
		ph := newPollHarness(t)
		runID := "cccccccccccc"
		ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{}`)
		ph.runStarted(runID, func(payload map[string]any) { payload["caller"] = "agy" })
		ph.now = ph.now.Add(time.Minute)

		ph.tick()
		raw, err := os.ReadFile(ph.callbackPath(runID))
		if err != nil || !strings.Contains(string(raw), "[JAXFLOW] spec "+runID) {
			t.Fatalf("fallback .line with nil registry = %q, %v", raw, err)
		}
	})
}

func TestWorkflowPollReapCanceledCtxStillWritesFallbackLine(t *testing.T) {
	ph := newPollHarness(t)
	runner := &workersFakeAgyRunner{}
	reg, cleanup := newWorkersAgyRegistry(t, runner)
	defer cleanup()

	opts := ph.opts()
	opts.AgyEndpoints = reg
	w := &workflowPoll{opts: opts}

	canceledCtx, cancel := context.WithCancel(context.Background())
	cancel()

	// Agy caller with canceled ctx skips direct Deliver and writes .line.
	w.sendCallback(canceledCtx, map[string]any{
		"caller": "agy", "caller_session": testCallbackSession, "kind": "build",
	}, "aaaaaaaaaaaa", "builder", "worker", "interrupted", false)
	if runner.calls.Load() != 0 {
		t.Fatalf("canceled ctx must skip direct agy Deliver, got %d calls", runner.calls.Load())
	}
	rawAgy, err := os.ReadFile(ph.callbackPath("aaaaaaaaaaaa"))
	if err != nil || !strings.Contains(string(rawAgy), "[JAXFLOW] build aaaaaaaaaaaa") {
		t.Fatalf("agy post-cancel .line = %q, %v", rawAgy, err)
	}

	// Codex caller with canceled ctx skips codex queue subprocess and writes .line.
	w.sendCallback(canceledCtx, map[string]any{
		"caller": "codex", "caller_session": testCallbackSession, "kind": "spec",
	}, "bbbbbbbbbbbb", "reviewer", "worker", "interrupted", false)
	if len(ph.runner.codexCalls) != 0 {
		t.Fatalf("canceled ctx must skip codex queue, got %v", ph.runner.codexCalls)
	}
	rawCodex, err := os.ReadFile(ph.callbackPath("bbbbbbbbbbbb"))
	if err != nil || !strings.Contains(string(rawCodex), "[JAXFLOW] spec bbbbbbbbbbbb") {
		t.Fatalf("codex post-cancel .line = %q, %v", rawCodex, err)
	}
}

func TestWorkflowPollReapNoCallbackSuppressesAgyDirectAndFile(t *testing.T) {
	ph := newPollHarness(t)
	runner := &workersFakeAgyRunner{}
	reg, cleanup := newWorkersAgyRegistry(t, runner)
	defer cleanup()

	runID := "aaaaaaaaaaaa"
	ph.writeFile(filepath.Join(ph.runDir(runID), "manifest.json"), `{"no_callback":true}`)
	// The ingress schema rejects unknown run-started keys, so seed the legacy
	// no_callback payload directly (the reaper still honors candidate payloads).
	legacyPayload := map[string]any{
		"phase": "p1", "runtime": "codex", "kind": "spec", "target": "x",
		"caller": "agy", "caller_session": testCallbackSession,
		"model": "m", "effort": "high", "session": "sess-" + runID, "repo": ph.repo,
		"no_callback": true,
	}
	if _, err := db.InsertWorkflowEvent(context.Background(), ph.h.Writer(), core.IngressEvent{
		RunID: &runID, Project: "proj", Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper", Payload: legacyPayload,
	}, false, false, ph.now); err != nil {
		t.Fatal(err)
	}
	ph.now = ph.now.Add(time.Minute)

	opts := ph.opts()
	opts.AgyEndpoints = reg
	if err := WorkflowPollWorker(opts).Run(context.Background()); err != nil {
		t.Fatalf("poll run: %v", err)
	}
	// Defense-in-depth direct sendCallback call with no_callback: true.
	w := &workflowPoll{opts: opts}
	w.sendCallback(context.Background(), map[string]any{
		"caller": "agy", "caller_session": testCallbackSession, "kind": "spec", "no_callback": true,
	}, "bbbbbbbbbbbb", "reviewer", "worker", "interrupted", false)

	if runner.calls.Load() != 0 {
		t.Fatalf("no_callback must suppress direct agy delivery, got %d calls", runner.calls.Load())
	}
	if _, err := os.Stat(ph.callbackPath(runID)); !os.IsNotExist(err) {
		t.Fatalf("no_callback wrote .line for %s", runID)
	}
	if _, err := os.Stat(ph.callbackPath("bbbbbbbbbbbb")); !os.IsNotExist(err) {
		t.Fatalf("no_callback wrote .line for direct sendCallback")
	}
}

func TestWorkflowPollCallbackRejectsAncestorSymlinkAndPostValidationSwap(t *testing.T) {
	t.Run("rejects symlinked ancestor above JaxosHome", func(t *testing.T) {
		root := t.TempDir()
		realAnc := filepath.Join(root, "real")
		realHome := filepath.Join(realAnc, ".jax-os")
		if err := os.MkdirAll(realHome, 0o700); err != nil {
			t.Fatal(err)
		}
		linkAnc := filepath.Join(root, "link")
		if err := os.Symlink(realAnc, linkAnc); err != nil {
			t.Fatal(err)
		}
		if fd, err := ensureCallbackDir(filepath.Join(linkAnc, ".jax-os"), testCallbackSession); !errors.Is(err, workflow.ErrUnsafePath) {
			if err == nil {
				_ = unix.Close(fd)
			}
			t.Fatalf("ensureCallbackDir through symlinked ancestor err = %v, want ErrUnsafePath", err)
		}
		if _, err := os.Stat(filepath.Join(realHome, "callbacks")); !os.IsNotExist(err) {
			t.Fatalf("ensureCallbackDir created callbacks through symlinked ancestor: %v", err)
		}
	})

	t.Run("post-validation ancestor swap cannot redirect writeAtomicNoFollowAt", func(t *testing.T) {
		root := t.TempDir()
		origAnc := filepath.Join(root, "anc")
		home := filepath.Join(origAnc, ".jax-os")
		if err := os.MkdirAll(home, 0o700); err != nil {
			t.Fatal(err)
		}
		dirFD, err := ensureCallbackDir(home, testCallbackSession)
		if err != nil {
			t.Fatalf("ensureCallbackDir: %v", err)
		}
		defer func() { _ = unix.Close(dirFD) }()

		// Move original ancestor aside and plant a symlink at origAnc pointing to outside.
		movedAnc := filepath.Join(root, "anc-moved")
		outside := t.TempDir()
		if err := os.MkdirAll(filepath.Join(outside, ".jax-os", "callbacks", testCallbackSession), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.Rename(origAnc, movedAnc); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, origAnc); err != nil {
			t.Fatal(err)
		}

		if err := workflow.WriteCallbackFileAt(dirFD, "aaaaaaaaaaaa.line", []byte("[JAXFLOW] pinned\n"), callbackDirLockWait); err != nil {
			t.Fatalf("WriteCallbackFileAt: %v", err)
		}
		// File MUST land inside the originally opened (now moved) directory, NEVER outside.
		if _, err := os.Stat(filepath.Join(outside, ".jax-os", "callbacks", testCallbackSession, "aaaaaaaaaaaa.line")); !os.IsNotExist(err) {
			t.Fatal("writeAtomicNoFollowAt followed swapped ancestor symlink into outside dir")
		}
		raw, err := os.ReadFile(filepath.Join(movedAnc, ".jax-os", "callbacks", testCallbackSession, "aaaaaaaaaaaa.line"))
		if err != nil || string(raw) != "[JAXFLOW] pinned\n" {
			t.Fatalf("pinned dir content = %q, %v", raw, err)
		}
	})

	t.Run("bounds directory lock wait and cleans up temp file on timeout", func(t *testing.T) {
		origWait := callbackDirLockWait
		callbackDirLockWait = 50 * time.Millisecond
		defer func() { callbackDirLockWait = origWait }()

		home := t.TempDir()
		dirFD, err := ensureCallbackDir(home, testCallbackSession)
		if err != nil {
			t.Fatalf("ensureCallbackDir: %v", err)
		}
		defer func() { _ = unix.Close(dirFD) }()

		sessionDir := filepath.Join(home, "callbacks", testCallbackSession)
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
		writeErr := workflow.WriteCallbackFileAt(dirFD, "aaaaaaaaaaaa.line", []byte("[JAXFLOW] locked\n"), callbackDirLockWait)
		elapsed := time.Since(start)
		if !errors.Is(writeErr, context.DeadlineExceeded) {
			t.Fatalf("WriteCallbackFileAt err = %v, want DeadlineExceeded", writeErr)
		}
		if elapsed >= 500*time.Millisecond {
			t.Fatalf("WriteCallbackFileAt stalled for %v under held lock, want < 500ms", elapsed)
		}
		entries, err := os.ReadDir(sessionDir)
		if err != nil {
			t.Fatalf("ReadDir: %v", err)
		}
		if len(entries) != 0 {
			t.Fatalf("expected temp file cleaned up on lock timeout, found %d entries", len(entries))
		}

		sentinel := []byte("sentinel-line\n")
		target := filepath.Join(sessionDir, "aaaaaaaaaaaa.line")
		if err := os.WriteFile(target, sentinel, 0o600); err != nil {
			t.Fatalf("seed target: %v", err)
		}
		start = time.Now()
		writeErr = workflow.WriteCallbackFileAt(dirFD, "aaaaaaaaaaaa.line", []byte("[JAXFLOW] locked again\n"), callbackDirLockWait)
		elapsed = time.Since(start)
		if !errors.Is(writeErr, context.DeadlineExceeded) {
			t.Fatalf("second WriteCallbackFileAt err = %v, want DeadlineExceeded", writeErr)
		}
		if elapsed >= 500*time.Millisecond {
			t.Fatalf("second WriteCallbackFileAt stalled for %v under held lock, want < 500ms", elapsed)
		}
		entries, err = os.ReadDir(sessionDir)
		if err != nil {
			t.Fatalf("ReadDir after second attempt: %v", err)
		}
		if len(entries) != 1 || entries[0].Name() != "aaaaaaaaaaaa.line" {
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
