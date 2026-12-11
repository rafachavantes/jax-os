package hook

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func writeAgyLine(t *testing.T, home, convID, name, content string, mtime time.Time) string {
	t.Helper()
	dir := filepath.Join(home, "callbacks", convID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	if !mtime.IsZero() {
		if err := os.Chtimes(p, mtime, mtime); err != nil {
			t.Fatal(err)
		}
	}
	return p
}

func decodeInjectedMessage(t *testing.T, stdout string) (string, bool) {
	t.Helper()
	var parsed map[string]any
	if err := json.Unmarshal([]byte(stdout), &parsed); err != nil {
		t.Fatalf("invalid stdout JSON %q: %v", stdout, err)
	}
	steps, ok := parsed["injectSteps"].([]any)
	if !ok || len(steps) == 0 {
		return "", false
	}
	step0 := steps[0].(map[string]any)
	sm := step0["systemMessage"].(map[string]any)
	return sm["systemMessage"].(string), true
}

func shortHookSocketDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("/tmp", "jx-hk-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

type hookFakeAgyRunner struct {
	started chan struct{}
	release chan struct{}
	fail    bool
	calls   atomic.Int32
}

func (r *hookFakeAgyRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	r.calls.Add(1)
	if r.started != nil {
		select {
		case <-r.started:
		default:
			close(r.started)
		}
	}
	if r.release != nil {
		<-r.release
	}
	if r.fail {
		return host.CommandResult{ExitCode: 1, Stdout: `{"response":{},"error":"rpc unavailable"}`}, errors.New("exit 1")
	}
	convID := cmd.Args[len(cmd.Args)-2]
	return host.CommandResult{
		Stdout:   fmt.Sprintf(`{"response":{"sendMessage":{"recipientId":%q}}}`, convID),
		ExitCode: 0,
	}, nil
}

func TestAgyUserpromptOrderingAndTelemetryEarlyReturnsStillDrain(t *testing.T) {
	cases := []struct {
		name      string
		env       envMap
		stdin     string
		postErr   error
		wantPosts int
	}{
		{
			name:  "no tmux still drains",
			env:   envMap{},
			stdin: `{"conversationId":"` + testUUID + `","cwd":"/repos/app","invocationNum":0}`,
		},
		{
			name:  "invocationNum 0 drains",
			env:   envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%1"},
			stdin: `{"conversationId":"` + testUUID + `","cwd":"/repos/app","invocationNum":0}`,
		},
		{
			name:  "empty cwd still drains",
			env:   envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%1"},
			stdin: `{"conversationId":"` + testUUID + `","cwd":"","invocationNum":1}`,
		},
		{
			name:      "telemetry post failure still drains",
			env:       envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%1"},
			stdin:     `{"conversationId":"` + testUUID + `","cwd":"/repos/app","invocationNum":1}`,
			postErr:   errors.New("hub down"),
			wantPosts: 2,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := baseOptions(t, tc.env)
			runner, _ := testRunner(t, "/repos/app", "proj-lead")
			opts.Run = runner
			linePath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] spec aaaaaaaaaaaa finished — approve\n", time.Now())
			postCalls := 0
			opts.Post = func(url string, payload map[string]any) (map[string]any, error) {
				postCalls++
				if _, err := os.Stat(linePath); err != nil {
					t.Errorf("drain ran before telemetry POST: %v", err)
				}
				if tc.postErr != nil {
					return nil, tc.postErr
				}
				return map[string]any{"ok": true}, nil
			}

			code, stdout, _ := runHook(t, opts, tc.stdin, "agy-userprompt")
			if code != 0 {
				t.Fatalf("code = %d", code)
			}
			if tc.wantPosts > 0 && postCalls != tc.wantPosts {
				t.Fatalf("postCalls = %d, want %d", postCalls, tc.wantPosts)
			}
			msg, ok := decodeInjectedMessage(t, stdout.String())
			if !ok || msg != "[JAXFLOW] spec aaaaaaaaaaaa finished — approve" {
				t.Fatalf("stdout = %q", stdout.String())
			}
			if _, err := os.Stat(linePath); !os.IsNotExist(err) {
				t.Fatalf(".line file not unlinked after drain: %v", err)
			}
		})
	}
}

func TestAgyUserpromptSharedTelemetryDeadlineAndPipeHoldingDescendants(t *testing.T) {
	t.Run("stalled mock runner hits shared telemetryCtx deadline and drains", func(t *testing.T) {
		opts := baseOptions(t, envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%1"})
		opts.TelemetryTimeout = 150 * time.Millisecond
		opts.Run = func(ctx context.Context, argv []string, cwd string) (Result, error) {
			<-ctx.Done()
			return Result{}, ctx.Err()
		}
		writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] from-stalled-run\n", time.Now())

		start := time.Now()
		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`","cwd":"/repos/app","invocationNum":1}`, "agy-userprompt")
		elapsed := time.Since(start)
		if code != 0 || elapsed > 1500*time.Millisecond {
			t.Fatalf("code=%d elapsed=%v", code, elapsed)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg != "[JAXFLOW] from-stalled-run" {
			t.Fatalf("stdout = %q", stdout.String())
		}
	})

	t.Run("production execRun kills running child plus pipe-holding descendant at deadline", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
		defer cancel()
		start := time.Now()
		_, err := execRun(ctx, []string{"/bin/sh", "-c", "sleep 30 & wait"}, "")
		elapsed := time.Since(start)
		if err == nil {
			t.Fatal("expected deadline error")
		}
		if elapsed > 1500*time.Millisecond {
			t.Fatalf("execRun hung on pipe-holding descendant: %v", elapsed)
		}
	})

	t.Run("production execRun bounds wait when direct child exits early leaving pipe-holding descendant", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		start := time.Now()
		_, err := execRun(ctx, []string{"/bin/sh", "-c", "sleep 2 & exit 0"}, "")
		elapsed := time.Since(start)
		if err == nil {
			t.Fatal("expected WaitDelay error when descendant holds pipe")
		}
		if elapsed > 1200*time.Millisecond {
			t.Fatalf("execRun failed to return promptly via WaitDelay: %v", elapsed)
		}
	})

	t.Run("stalled hub HTTP POST respects shared telemetryCtx and still drains", func(t *testing.T) {
		unblock := make(chan struct{})
		reached := make(chan struct{}, 1)
		hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case reached <- struct{}{}:
			default:
			}
			_, _ = io.Copy(io.Discard, r.Body)
			select {
			case <-unblock:
			case <-r.Context().Done():
			}
		}))
		// Register hub.Close BEFORE close(unblock) so LIFO execution releases the
		// active handler FIRST, then waits for hub.Close without deadlocking.
		defer hub.Close()
		defer close(unblock)

		opts := baseOptions(t, envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%1", "JAXOS_API_URL": hub.URL})
		opts.TelemetryTimeout = 180 * time.Millisecond
		runner, _ := testRunner(t, "/repos/app", "proj-lead")
		opts.Run = runner
		opts.Post = nil // exercise production httpPostWithContext
		writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] from-stalled-http\n", time.Now())

		start := time.Now()
		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`","cwd":"/repos/app","invocationNum":1}`, "agy-userprompt")
		elapsed := time.Since(start)
		select {
		case <-reached:
		default:
			t.Fatal("stalled hub server never received the telemetry POST")
		}
		if code != 0 || elapsed > 1500*time.Millisecond {
			t.Fatalf("code=%d elapsed=%v", code, elapsed)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg != "[JAXFLOW] from-stalled-http" {
			t.Fatalf("stdout = %q", stdout.String())
		}
	})
}

type partialFailWriter struct {
	buf bytes.Buffer
}

func (w *partialFailWriter) Write(p []byte) (int, error) {
	if len(p) > 4 {
		_, _ = w.buf.Write(p[:4])
		return 4, errors.New("broken pipe")
	}
	_, _ = w.buf.Write(p)
	return len(p), errors.New("broken pipe")
}

func TestAgyUserpromptPartialStdoutWriteAndDeletionSemantics(t *testing.T) {
	sockDir := shortHookSocketDir(t)
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()

	reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
		Runner:     &hookFakeAgyRunner{},
		ResolveAgy: func() string { return "/usr/local/bin/agy" },
		Logger:     slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err := reg.Register(testUUID, ln.Addr().String(), "tok"); err != nil {
		t.Fatal(err)
	}
	if _, err := reg.Deliver(context.Background(), testUUID, "aaaaaaaaaaaa", "[JAXFLOW] already-done"); err != nil {
		t.Fatal(err)
	}
	srv, err := workflow.StartAgySocketServer(sockDir, reg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srv.Close(context.Background()) }()

	opts := baseOptions(t, envMap{})
	opts.AgySocketPath = srv.SockPath()
	pw := &partialFailWriter{}
	opts.Stdout = pw
	opts.Stdin = strings.NewReader(`{"conversationId":"` + testUUID + `"}`)

	deliveredPath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] already-done\n", time.Now())
	pendingPath := writeAgyLine(t, opts.Home, testUUID, "bbbbbbbbbbbb.line", "[JAXFLOW] still-pending\n", time.Now().Add(time.Second))

	if code := Run([]string{"agy-userprompt"}, opts); code != 0 {
		t.Fatalf("code = %d", code)
	}
	if strings.Contains(pw.buf.String(), "{}") {
		t.Fatalf("partial write must suppress trailing {}: got %q", pw.buf.String())
	}
	if _, err := os.Stat(deliveredPath); !os.IsNotExist(err) {
		t.Fatalf("already-delivered .line should be unlinked pre-stdout: %v", err)
	}
	if _, err := os.Stat(pendingPath); err != nil {
		t.Fatalf("pending .line must stay intact on stdout write error: %v", err)
	}
}

func TestAgyUserpromptSymlinkSafetyAndFirstPhysicalLineNormalization(t *testing.T) {
	t.Run("rejects symlinked ancestor, home, callbacks, session, and file", func(t *testing.T) {
		root := t.TempDir()
		realTarget := filepath.Join(root, "real")
		writeAgyLine(t, realTarget, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] secret\n", time.Now())

		// Symlinked ancestor above Home
		linkAnc := filepath.Join(root, "link-anc")
		if err := os.Symlink(root, linkAnc); err != nil {
			t.Fatal(err)
		}
		opts := baseOptions(t, envMap{})
		opts.Home = filepath.Join(linkAnc, "real")
		code, stdout, stderr := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 || stdout.String() != "{}\n" {
			t.Fatalf("symlinked ancestor leaked: code=%d stdout=%q", code, stdout.String())
		}
		if !strings.Contains(stderr.String(), "unsafe agy callback directory skipped") {
			t.Fatalf("symlinked ancestor stderr = %q, want unsafe-dir warning", stderr.String())
		}
		if _, err := os.Stat(filepath.Join(realTarget, "callbacks", testUUID, "aaaaaaaaaaaa.line")); err != nil {
			t.Fatalf("outside symlink target .line was modified/unlinked: %v", err)
		}

		// Symlinked .line file skipped without following
		opts2 := baseOptions(t, envMap{})
		sessionDir := filepath.Join(opts2.Home, "callbacks", testUUID)
		if err := os.MkdirAll(sessionDir, 0o700); err != nil {
			t.Fatal(err)
		}
		secretFile := filepath.Join(root, "secret.txt")
		if err := os.WriteFile(secretFile, []byte("secret-line\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(secretFile, filepath.Join(sessionDir, "aaaaaaaaaaaa.line")); err != nil {
			t.Fatal(err)
		}
		code, stdout, _ = runHook(t, opts2, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 || stdout.String() != "{}\n" {
			t.Fatalf("symlinked .line leaked: code=%d stdout=%q", code, stdout.String())
		}
		if raw, err := os.ReadFile(secretFile); err != nil || string(raw) != "secret-line\n" {
			t.Fatalf("symlinked secret file modified: %q, %v", raw, err)
		}
	})

	t.Run("first-physical-line rule and exact wait.go CR normalization", func(t *testing.T) {
		opts := baseOptions(t, envMap{})
		baseTime := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)

		corruptPath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa1.line", "\n[JAXFLOW] line2-must-not-promote\n", baseTime)
		writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa2.line", "[JAXFLOW] crlf\r\nignored\n", baseTime.Add(1*time.Second))
		writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa3.line", "[JAXFLOW] doublecr\r\r\n", baseTime.Add(2*time.Second))
		writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa4.line", "[JAXFLOW] unterminated-cr\r", baseTime.Add(3*time.Second))

		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 {
			t.Fatalf("code = %d", code)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok {
			t.Fatalf("expected injection, got %q", stdout.String())
		}
		want := strings.Join([]string{
			"[JAXFLOW] crlf",
			"[JAXFLOW] doublecr\r",
			"[JAXFLOW] unterminated-cr\r",
		}, "\n")
		if msg != want {
			t.Fatalf("msg = %q, want %q", msg, want)
		}
		if _, err := os.Stat(corruptPath); !os.IsNotExist(err) {
			t.Fatalf("corrupt blank-first-line file was not unlinked: %v", err)
		}
	})

	t.Run("preserves newer inode replaced between read and cleanup", func(t *testing.T) {
		opts := baseOptions(t, envMap{})
		linePath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] old-reaper-no-report\n", time.Now())

		origCleanupHook := agyBeforeCleanupHook
		agyBeforeCleanupHook = func() {
			tmpPath := linePath + ".new"
			if err := os.WriteFile(tmpPath, []byte("[JAXFLOW] new-worker-final-outcome\n"), 0o600); err != nil {
				t.Errorf("write replacement: %v", err)
				return
			}
			if err := os.Rename(tmpPath, linePath); err != nil {
				t.Errorf("rename replacement: %v", err)
			}
		}
		defer func() { agyBeforeCleanupHook = origCleanupHook }()

		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 {
			t.Fatalf("first code = %d", code)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg != "[JAXFLOW] old-reaper-no-report" {
			t.Fatalf("first stdout = %q, want old line", stdout.String())
		}
		raw, err := os.ReadFile(linePath)
		if err != nil || string(raw) != "[JAXFLOW] new-worker-final-outcome\n" {
			t.Fatalf("replacement file not preserved on disk: %q, %v", raw, err)
		}

		// Clear hook and run a second invocation: it drains the preserved newer line and unlinks it.
		agyBeforeCleanupHook = origCleanupHook
		opts2 := baseOptions(t, envMap{})
		opts2.Home = opts.Home
		code, stdout, _ = runHook(t, opts2, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 {
			t.Fatalf("second code = %d", code)
		}
		msg2, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg2 != "[JAXFLOW] new-worker-final-outcome" {
			t.Fatalf("second stdout = %q, want new line", stdout.String())
		}
		if _, err := os.Stat(linePath); !os.IsNotExist(err) {
			t.Fatalf("drained replacement file was not unlinked on second invocation: %v", err)
		}
	})

	t.Run("accepts 4096-byte LF and CRLF lines while preserving 4097-byte, overlong, and batch-capped files", func(t *testing.T) {
		baseTime := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)

		// (a) Exact 4,096-byte content lines terminated by LF (4,097 bytes) and CRLF (4,098 bytes) succeed.
		exactLF := "[JAXFLOW] " + strings.Repeat("a", maxDeliveryBytes-len("[JAXFLOW] "))
		exactCRLF := "[JAXFLOW] " + strings.Repeat("b", maxDeliveryBytes-len("[JAXFLOW] "))
		if len(exactLF) != maxDeliveryBytes || len(exactCRLF) != maxDeliveryBytes {
			t.Fatalf("unexpected exact lengths: %d, %d", len(exactLF), len(exactCRLF))
		}
		optsExact := baseOptions(t, envMap{})
		lfPath := writeAgyLine(t, optsExact.Home, testUUID, "aaaaaaaaaaa1.line", exactLF+"\n", baseTime)
		crlfPath := writeAgyLine(t, optsExact.Home, testUUID, "aaaaaaaaaaa2.line", exactCRLF+"\r\n", baseTime.Add(time.Second))

		code, stdout, _ := runHook(t, optsExact, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 {
			t.Fatalf("exact 4096-byte hook code = %d", code)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg != exactLF+"\n"+exactCRLF {
			t.Fatalf("exact 4096-byte hook ok=%v len(msg)=%d, want %d", ok, len(msg), len(exactLF)+1+len(exactCRLF))
		}
		if _, err := os.Stat(lfPath); !os.IsNotExist(err) {
			t.Fatalf("exact 4096+LF .line was not unlinked: %v", err)
		}
		if _, err := os.Stat(crlfPath); !os.IsNotExist(err) {
			t.Fatalf("exact 4096+CRLF .line was not unlinked: %v", err)
		}

		// (b) 4,097-byte first lines (with or without newline) and >4096 overlong lines are skipped and preserved untouched.
		opts := baseOptions(t, envMap{})
		over4097NoNL := "[JAXFLOW] " + strings.Repeat("c", maxDeliveryBytes+1-len("[JAXFLOW] "))
		over4097LF := "[JAXFLOW] " + strings.Repeat("d", maxDeliveryBytes+1-len("[JAXFLOW] ")) + "\n"
		overlong := "[JAXFLOW] " + strings.Repeat("x", 5000)
		over4097NoNLPath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa1.line", over4097NoNL, baseTime)
		over4097LFPath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa2.line", over4097LF, baseTime.Add(time.Second))
		overlongPath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaa3.line", overlong, baseTime.Add(2*time.Second))

		code, stdout, _ = runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 || stdout.String() != "{}\n" {
			t.Fatalf("overlong line hook = (%d, %q), want {}", code, stdout.String())
		}
		if raw, err := os.ReadFile(over4097NoNLPath); err != nil || string(raw) != over4097NoNL {
			t.Fatalf("4097-byte no-NL .line modified or deleted: len=%d, err=%v", len(raw), err)
		}
		if raw, err := os.ReadFile(over4097LFPath); err != nil || string(raw) != over4097LF {
			t.Fatalf("4097-byte+LF .line modified or deleted: len=%d, err=%v", len(raw), err)
		}
		if raw, err := os.ReadFile(overlongPath); err != nil || string(raw) != overlong {
			t.Fatalf("overlong .line file was modified or deleted: len=%d, err=%v", len(raw), err)
		}

		// (c) Batch byte cap enforced on the very first candidate too: oversized candidate stays on disk.
		origCap := agyDrainByteCap
		agyDrainByteCap = 16
		defer func() { agyDrainByteCap = origCap }()

		opts2 := baseOptions(t, envMap{})
		cappedLine := "[JAXFLOW] exceeds-small-batch-cap\n"
		cappedPath := writeAgyLine(t, opts2.Home, testUUID, "aaaaaaaaaaa4.line", cappedLine, time.Now())
		code, stdout, _ = runHook(t, opts2, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 || stdout.String() != "{}\n" {
			t.Fatalf("batch-capped first candidate hook = (%d, %q), want {}", code, stdout.String())
		}
		if raw, err := os.ReadFile(cappedPath); err != nil || string(raw) != cappedLine {
			t.Fatalf("batch-capped .line file was modified or deleted: %q, %v", raw, err)
		}
	})

	t.Run("bounds cleanup flock acquisition and leaves file on disk when directory lock is held", func(t *testing.T) {
		origWait := agyCleanupLockWait
		agyCleanupLockWait = 50 * time.Millisecond
		defer func() { agyCleanupLockWait = origWait }()

		opts := baseOptions(t, envMap{})
		lineContent := "[JAXFLOW] locked-dir-line\n"
		linePath := writeAgyLine(t, opts.Home, testUUID, "aaaaaaaaaaaa.line", lineContent, time.Now())

		sessionDir := filepath.Dir(linePath)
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
		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		elapsed := time.Since(start)
		if code != 0 {
			t.Fatalf("locked cleanup hook code = %d", code)
		}
		if elapsed > 500*time.Millisecond {
			t.Fatalf("locked cleanup hook stalled for %v, expected bounded exit", elapsed)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg != "[JAXFLOW] locked-dir-line" {
			t.Fatalf("locked cleanup stdout = %q, want injected line", stdout.String())
		}
		raw, err := os.ReadFile(linePath)
		if err != nil || string(raw) != lineContent {
			t.Fatalf(".line file must remain untouched on disk when cleanup lock times out: %q, %v", raw, err)
		}
	})

	t.Run("shares one lock-wait budget across many blank .line files and still emits valid callbacks", func(t *testing.T) {
		origWait := agyCleanupLockWait
		agyCleanupLockWait = 30 * time.Millisecond
		defer func() { agyCleanupLockWait = origWait }()

		opts := baseOptions(t, envMap{})
		baseTime := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
		for i := 0; i < 20; i++ {
			name := fmt.Sprintf("b%011x.line", i)
			writeAgyLine(t, opts.Home, testUUID, name, "\n", baseTime.Add(time.Duration(i)*time.Second))
		}
		validPath := writeAgyLine(t, opts.Home, testUUID, "ffffffffffff.line", "[JAXFLOW] valid-under-contention\n", baseTime.Add(time.Hour))

		sessionDir := filepath.Dir(validPath)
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
		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		elapsed := time.Since(start)
		if code != 0 {
			t.Fatalf("shared-budget hook code = %d", code)
		}
		if elapsed >= 250*time.Millisecond {
			t.Fatalf("shared-budget hook spent %v across 20 blank .line files, want < 250ms", elapsed)
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || msg != "[JAXFLOW] valid-under-contention" {
			t.Fatalf("shared-budget hook stdout = %q, want valid-under-contention", stdout.String())
		}
	})
}

func TestAgyUserpromptInFlightDeferralInterleavingLostAckAndBacklog(t *testing.T) {
	t.Run("in-flight deferral, lost-ack cleanup, and snapshot-to-inject interleaving", func(t *testing.T) {
		sockDir := shortHookSocketDir(t)
		ln, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()

		started := make(chan struct{})
		release := make(chan struct{})
		runner := &hookFakeAgyRunner{started: started, release: release}
		reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
			Runner:     runner,
			ResolveAgy: func() string { return "/usr/local/bin/agy" },
			Logger:     slog.New(slog.NewTextHandler(io.Discard, nil)),
		})
		if err := reg.Register(testUUID, ln.Addr().String(), "tok"); err != nil {
			t.Fatal(err)
		}
		srv, err := workflow.StartAgySocketServer(sockDir, reg)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = srv.Close(context.Background()) }()

		// Launch in-flight delivery for run aaaaaaaaaaaa.
		deliverDone := make(chan error, 1)
		go func() {
			_, err := reg.Deliver(context.Background(), testUUID, "aaaaaaaaaaaa", "[JAXFLOW] inflight")
			deliverDone <- err
		}()
		<-started

		home := t.TempDir()
		linePath := writeAgyLine(t, home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] inflight\n", time.Now())

		// While in flight: hook defers ({}) and leaves .line untouched on disk.
		opts := baseOptions(t, envMap{})
		opts.Home = home
		opts.AgySocketPath = srv.SockPath()
		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 || stdout.String() != "{}\n" {
			t.Fatalf("in-flight hook = (%d, %q), want deferred {}", code, stdout.String())
		}
		if _, err := os.Stat(linePath); err != nil {
			t.Fatalf("in-flight .line was removed prematurely: %v", err)
		}

		// Finish delivery -> next invocation sees delivered and unlinks .line without injecting.
		close(release)
		if err := <-deliverDone; err != nil {
			t.Fatal(err)
		}
		opts2 := baseOptions(t, envMap{})
		opts2.Home = home
		opts2.AgySocketPath = srv.SockPath()
		code, stdout, _ = runHook(t, opts2, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 || stdout.String() != "{}\n" {
			t.Fatalf("lost-ack dedup hook = (%d, %q), want {}", code, stdout.String())
		}
		if _, err := os.Stat(linePath); !os.IsNotExist(err) {
			t.Fatalf("delivered .line was not unlinked: %v", err)
		}

		// Snapshot-to-inject interleaving: Deliver starts right after POST /agy-delivered snapshot.
		// POST /agy-delivered is a point-in-time snapshot without reservation, so a concurrent
		// Deliver starting after the snapshot can cause the same completion to appear once via
		// direct delivery and once via hook injection (explicit at-least-once contract, spec §3.5/§4).
		runner.started = nil
		runner.release = nil
		writeAgyLine(t, home, testUUID, "bbbbbbbbbbbb.line", "[JAXFLOW] race-window\n", time.Now())
		interleaveDone := make(chan error, 1)
		origHook := agyAfterDeliveredCheckHook
		agyAfterDeliveredCheckHook = func() {
			_, err := reg.Deliver(context.Background(), testUUID, "bbbbbbbbbbbb", "[JAXFLOW] race-window")
			select {
			case interleaveDone <- err:
			default:
			}
		}
		defer func() { agyAfterDeliveredCheckHook = origHook }()

		opts3 := baseOptions(t, envMap{})
		opts3.Home = home
		opts3.AgySocketPath = srv.SockPath()
		code, stdout, _ = runHook(t, opts3, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		select {
		case err := <-interleaveDone:
			if err != nil {
				t.Fatalf("concurrent Deliver failed: %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for concurrent Deliver")
		}
		msg, ok := decodeInjectedMessage(t, stdout.String())
		if code != 0 || !ok || msg != "[JAXFLOW] race-window" {
			t.Fatalf("interleaved hook = (%d, %q)", code, stdout.String())
		}
	})

	t.Run("bounded scan, slot accounting, full 16 in_flight deferral, and 256-entry cap", func(t *testing.T) {
		home := t.TempDir()
		sessionDir := filepath.Join(home, "callbacks", testUUID)
		if err := os.MkdirAll(sessionDir, 0o700); err != nil {
			t.Fatal(err)
		}
		// Plant 200 ignored entries (<= 255) + 18 valid .line files: ignored entries must NOT consume the 16 drain slots.
		for i := 0; i < 200; i++ {
			if err := os.WriteFile(filepath.Join(sessionDir, fmt.Sprintf("ignored-%03d.tmp", i)), []byte("x"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		baseTime := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
		for i := 0; i < 18; i++ {
			id := fmt.Sprintf("%012x", i+1)
			writeAgyLine(t, home, testUUID, id+".line", fmt.Sprintf("[JAXFLOW] run-%02d\n", i+1), baseTime.Add(time.Duration(i)*time.Second))
		}
		opts := baseOptions(t, envMap{})
		opts.Home = home
		code, stdout, _ := runHook(t, opts, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 {
			t.Fatalf("code = %d", code)
		}
		msg1, ok := decodeInjectedMessage(t, stdout.String())
		if !ok || len(strings.Split(msg1, "\n")) != 16 {
			t.Fatalf("first batch lines = %d, want 16", len(strings.Split(msg1, "\n")))
		}
		// Second invocation drains the remaining 2 files.
		opts2 := baseOptions(t, envMap{})
		opts2.Home = home
		code, stdout, _ = runHook(t, opts2, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		msg2, ok := decodeInjectedMessage(t, stdout.String())
		if code != 0 || !ok || len(strings.Split(msg2, "\n")) != 2 {
			t.Fatalf("second batch = (%d, %q), want 2 lines", code, stdout.String())
		}

		// Full 16-file in_flight batch deferral: 16 in_flight + 1 ready file (#17).
		sockDir := shortHookSocketDir(t)
		ln, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		releaseAll := make(chan struct{})
		reg := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
			Runner:     &hookFakeAgyRunner{release: releaseAll},
			ResolveAgy: func() string { return "/usr/local/bin/agy" },
			Logger:     slog.New(slog.NewTextHandler(io.Discard, nil)),
		})
		if err := reg.Register(testUUID, ln.Addr().String(), "tok"); err != nil {
			t.Fatal(err)
		}
		srv, err := workflow.StartAgySocketServer(sockDir, reg)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = srv.Close(context.Background()) }()

		homeIF := t.TempDir()
		for i := 0; i < 16; i++ {
			id := fmt.Sprintf("a000000000%02x", i)
			writeAgyLine(t, homeIF, testUUID, id+".line", "[JAXFLOW] inflight\n", baseTime.Add(time.Duration(i)*time.Second))
			go func(rid string) {
				_, _ = reg.Deliver(context.Background(), testUUID, rid, "[JAXFLOW] inflight")
			}(id)
		}
		// Wait until all 16 are reported in_flight.
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			ids := make([]string, 16)
			for i := range ids {
				ids[i] = fmt.Sprintf("a000000000%02x", i)
			}
			_, inFlight, _ := reg.DeliveryStatus(testUUID, ids)
			if len(inFlight) == 16 {
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		readyID := "ffffffffffff"
		readyPath := writeAgyLine(t, homeIF, testUUID, readyID+".line", "[JAXFLOW] ready-17\n", baseTime.Add(time.Hour))

		// Invoke while all 16 are in_flight: none of the 16 in_flight files may be injected or unlinked.
		oInFlight := baseOptions(t, envMap{})
		oInFlight.Home = homeIF
		oInFlight.AgySocketPath = srv.SockPath()
		codeIF, outIF, _ := runHook(t, oInFlight, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if codeIF != 0 {
			t.Fatalf("in-flight batch code = %d", codeIF)
		}
		var drainedReady bool
		if msgIF, ok := decodeInjectedMessage(t, outIF.String()); ok {
			if strings.Contains(msgIF, "[JAXFLOW] inflight") {
				t.Fatalf("in_flight entry was prematurely injected: %q", msgIF)
			}
			if msgIF == "[JAXFLOW] ready-17" {
				drainedReady = true
			}
		}
		for i := 0; i < 16; i++ {
			id := fmt.Sprintf("a000000000%02x", i)
			if _, err := os.Stat(filepath.Join(homeIF, "callbacks", testUUID, id+".line")); err != nil {
				t.Fatalf("in_flight file %s was removed prematurely: %v", id, err)
			}
		}

		// Release all 16 in_flight deliveries and verify subsequent invocations clean them and drain #17.
		close(releaseAll)
		deadline = time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			ids := make([]string, 16)
			for i := range ids {
				ids[i] = fmt.Sprintf("a000000000%02x", i)
			}
			deliv, _, _ := reg.DeliveryStatus(testUUID, ids)
			if len(deliv) == 16 {
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		for attempt := 0; attempt < 3 && !drainedReady; attempt++ {
			o := baseOptions(t, envMap{})
			o.Home = homeIF
			o.AgySocketPath = srv.SockPath()
			_, out, _ := runHook(t, o, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
			if msg, ok := decodeInjectedMessage(t, out.String()); ok && strings.Contains(msg, "[JAXFLOW] ready-17") {
				drainedReady = true
				break
			}
		}
		if !drainedReady {
			t.Fatal("ready file #17 was not drained after in_flight batch cleared")
		}
		if _, err := os.Stat(readyPath); !os.IsNotExist(err) {
			t.Fatalf("ready file #17 still on disk: %v", err)
		}

		// 300 ignored entries (> 256 scan cap): hook stays bounded and never deletes an unreached valid file.
		homeCap := t.TempDir()
		capDir := filepath.Join(homeCap, "callbacks", testUUID)
		if err := os.MkdirAll(capDir, 0o700); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 300; i++ {
			if err := os.WriteFile(filepath.Join(capDir, fmt.Sprintf("zzz-ignored-%04d.tmp", i)), []byte("x"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		validPath := writeAgyLine(t, homeCap, testUUID, "abcdef012345.line", "[JAXFLOW] valid\n", time.Now())
		oCap := baseOptions(t, envMap{})
		oCap.Home = homeCap
		code, outCap, _ := runHook(t, oCap, `{"conversationId":"`+testUUID+`"}`, "agy-userprompt")
		if code != 0 {
			t.Fatalf("bounded scan code = %d", code)
		}
		if _, ok := decodeInjectedMessage(t, outCap.String()); !ok {
			if _, err := os.Stat(validPath); err != nil {
				t.Fatalf("unreached valid .line past 256-entry cap must stay intact on disk: %v", err)
			}
		}
	})
}

func TestAgyUserpromptFastExitBudgetAndOneshot(t *testing.T) {
	home := t.TempDir()
	stdinBytes := []byte(`{"conversationId":"` + testUUID + `","cwd":"/repos/app","invocationNum":0}`)

	// JAXFLOW_ONESHOT=1 skips both telemetry and .line drain.
	linePath := writeAgyLine(t, home, testUUID, "aaaaaaaaaaaa.line", "[JAXFLOW] oneshot-skip\n", time.Now())
	oneshotOpts := baseOptions(t, envMap{"JAXFLOW_ONESHOT": "1"})
	oneshotOpts.Home = home
	code, stdout, _ := runHook(t, oneshotOpts, string(stdinBytes), "agy-userprompt")
	if code != 0 || stdout.String() != "{}\n" {
		t.Fatalf("oneshot = (%d, %q)", code, stdout.String())
	}
	if _, err := os.Stat(linePath); err != nil {
		t.Fatalf("oneshot must not drain .line: %v", err)
	}
	_ = os.Remove(linePath)

	// Fast-exit latency budget (< 5 ms median) when no .line files exist.
	reader := bytes.NewReader(stdinBytes)
	opts := Options{
		LookupEnv: envMap{}.lookup,
		Home:      home,
		Stdin:     reader,
		Stdout:    io.Discard,
		Stderr:    io.Discard,
	}
	samples := make([]time.Duration, 0, 200)
	for i := 0; i < 200; i++ {
		reader.Reset(stdinBytes)
		start := time.Now()
		if code := Run([]string{"agy-userprompt"}, opts); code != 0 {
			t.Fatalf("exit = %d", code)
		}
		samples = append(samples, time.Since(start))
	}
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	if median := samples[len(samples)/2]; median >= 5*time.Millisecond {
		t.Fatalf("agy-userprompt fast-exit median = %v, want < 5ms", median)
	}
}
