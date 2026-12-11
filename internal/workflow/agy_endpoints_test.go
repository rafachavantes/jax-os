package workflow

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	testConvA = "11111111-1111-4111-8111-111111111111"
	testConvB = "22222222-2222-4222-8222-222222222222"
	testRunA  = "aaaaaaaaaaaa"
	testRunB  = "bbbbbbbbbbbb"
)

type fakeBindingResolver struct {
	mu        sync.Mutex
	resolveFn func(address string) (AgyLSBinding, error)
	verifyFn  func(binding AgyLSBinding) error
}

func (f *fakeBindingResolver) Resolve(address string) (AgyLSBinding, error) {
	f.mu.Lock()
	fn := f.resolveFn
	f.mu.Unlock()
	if fn != nil {
		return fn(address)
	}
	return AgyLSBinding{Address: address, PID: 1001, StartTicks: 42, SocketInode: 9001}, nil
}

func (f *fakeBindingResolver) Verify(binding AgyLSBinding) error {
	f.mu.Lock()
	fn := f.verifyFn
	f.mu.Unlock()
	if fn != nil {
		return fn(binding)
	}
	return nil
}

type fakeAgyRunner struct {
	mu    sync.Mutex
	calls []host.Command
	runFn func(ctx context.Context, cmd host.Command) (host.CommandResult, error)
}

func (r *fakeAgyRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	r.mu.Lock()
	r.calls = append(r.calls, cmd)
	fn := r.runFn
	r.mu.Unlock()
	if fn != nil {
		return fn(ctx, cmd)
	}
	convID := cmd.Args[len(cmd.Args)-2]
	return host.CommandResult{
		Stdout:   fmt.Sprintf(`{"response":{"sendMessage":{"recipientId":%q,"content":"ok"}}}`, convID),
		ExitCode: 0,
	}, nil
}

func (r *fakeAgyRunner) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.calls)
}

func newTestAgyRegistry(runner host.CmdRunner, resolver LSBindingResolver) *AgyEndpointRegistry {
	return NewAgyEndpointRegistry(AgyEndpointRegistryOptions{
		Runner:          runner,
		BindingResolver: resolver,
		ResolveAgy:      func() string { return "/usr/local/bin/agy" },
		UserHome:        "/home/testuser",
		PathEnv:         "/usr/local/bin:/usr/bin",
		DeliverTimeout:  2 * time.Second,
		Logger:          slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
}

func TestAgyEndpointRegistryValidationReasonCodes(t *testing.T) {
	reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{
		resolveFn: func(address string) (AgyLSBinding, error) {
			if address == "127.0.0.1:41234" {
				return AgyLSBinding{Address: address, PID: 100, StartTicks: 1, SocketInode: 2}, nil
			}
			return AgyLSBinding{}, errors.New("bad address")
		},
	})

	if err := reg.Register("not-a-uuid", "127.0.0.1:41234", "tok123"); err == nil || err.Error() != "invalid-conversation-id" {
		t.Fatalf("Register bad conv = %v, want invalid-conversation-id", err)
	}
	if err := reg.Register(testConvA, "192.168.1.1:41234", "tok123"); err == nil || err.Error() != "invalid-address" {
		t.Fatalf("Register bad addr = %v, want invalid-address", err)
	}
	for _, badTok := range []string{"", "has space", "bad\ntok", "bad\rtok", "bad\x00tok", strings.Repeat("a", AgyEndpointMaxTokenLen+1)} {
		if err := reg.Register(testConvA, "127.0.0.1:41234", badTok); err == nil || err.Error() != "invalid-token" {
			t.Fatalf("Register bad token %q = %v, want invalid-token", badTok, err)
		}
	}

	if reason, err := reg.Deliver(context.Background(), "not-uuid", testRunA, "[JAXFLOW] ok"); reason != "invalid-conversation-id" || err == nil {
		t.Fatalf("Deliver bad conv = (%q, %v)", reason, err)
	}
	if reason, err := reg.Deliver(context.Background(), testConvA, "bad-run", "[JAXFLOW] ok"); reason != "invalid-run-id" || err == nil {
		t.Fatalf("Deliver bad run = (%q, %v)", reason, err)
	}
	for _, badLine := range []string{"", "a\nb", "a\rb", "a\x00b", strings.Repeat("x", AgyCallbackMaxLineLen+1)} {
		if reason, err := reg.Deliver(context.Background(), testConvA, testRunA, badLine); reason != "invalid-line" || err == nil {
			t.Fatalf("Deliver bad line %q = (%q, %v)", badLine, reason, err)
		}
	}

	if _, _, err := reg.DeliveryStatus("not-uuid", []string{testRunA}); err == nil || err.Error() != "invalid-conversation-id" {
		t.Fatalf("DeliveryStatus bad conv = %v", err)
	}
	if _, _, err := reg.DeliveryStatus(testConvA, nil); err == nil || err.Error() != "invalid-payload" {
		t.Fatalf("DeliveryStatus empty runIDs = %v", err)
	}
	tooMany := make([]string, AgyDeliveredBatchMax+1)
	for i := range tooMany {
		tooMany[i] = fmt.Sprintf("%012x", i+1)
	}
	if _, _, err := reg.DeliveryStatus(testConvA, tooMany); err == nil || err.Error() != "invalid-payload" {
		t.Fatalf("DeliveryStatus >16 runIDs = %v", err)
	}
	if _, _, err := reg.DeliveryStatus(testConvA, []string{testRunA, "not-a-run"}); err == nil || err.Error() != "invalid-run-id" {
		t.Fatalf("DeliveryStatus bad runID = %v", err)
	}
}

func TestAgyEndpointRegistryPortReuseZeroCredentialLeak(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	runner := &fakeAgyRunner{}
	reg := newTestAgyRegistry(runner, NewProcLSBindingResolver())

	if err := reg.Register(testConvA, addr, "super-secret-csrf-token"); err != nil {
		_ = ln.Close()
		t.Fatalf("Register live listener: %v", err)
	}

	// Close original listener and immediately bind a replacement on the exact same port.
	_ = ln.Close()
	replacement, err := net.Listen("tcp4", addr)
	if err != nil {
		t.Fatalf("bind replacement: %v", err)
	}
	defer func() { _ = replacement.Close() }()

	reason, err := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] build "+testRunA+" finished — success")
	if reason != "ls-binding-lost" || err == nil {
		t.Fatalf("Deliver after port reuse = (%q, %v), want ls-binding-lost", reason, err)
	}
	if runner.count() != 0 {
		t.Fatalf("runner invoked %d times on port reuse, want 0", runner.count())
	}
	// Endpoint must have been evicted so subsequent call returns no-endpoint.
	reason2, _ := reg.Deliver(context.Background(), testConvA, testRunB, "[JAXFLOW] build "+testRunB+" finished — success")
	if reason2 != "no-endpoint" {
		t.Fatalf("second Deliver after eviction = %q, want no-endpoint", reason2)
	}
}

func TestAgyEndpointRegistryIsolationAndMinimalEnv(t *testing.T) {
	t.Setenv("HTTP_PROXY", "http://198.51.100.1:8080")
	t.Setenv("HTTPS_PROXY", "http://198.51.100.1:8080")
	t.Setenv("ALL_PROXY", "socks5://198.51.100.1:1080")
	t.Setenv("ANTIGRAVITY_AGENT", "1")
	t.Setenv("ANTIGRAVITY_CONVERSATION_ID", testConvB)

	runner := &fakeAgyRunner{}
	reg := newTestAgyRegistry(runner, &fakeBindingResolver{
		resolveFn: func(address string) (AgyLSBinding, error) {
			return AgyLSBinding{Address: "127.0.0.1:41234", PID: 100, StartTicks: 1, SocketInode: 2}, nil
		},
	})
	if err := reg.Register(testConvA, "localhost:41234", "tok-secret-123"); err != nil {
		t.Fatalf("Register: %v", err)
	}

	// Strict 1:1 isolation: convB must never use convA's endpoint.
	if reason, err := reg.Deliver(context.Background(), testConvB, testRunA, "[JAXFLOW] hi"); reason != "no-endpoint" || err == nil {
		t.Fatalf("Deliver(convB) = (%q, %v), want no-endpoint", reason, err)
	}

	// Deliver to convA verifies ReplaceEnv: true, numeric address, and no token in Args.
	reason, err := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] build "+testRunA+" finished")
	if reason != "" || err != nil {
		t.Fatalf("Deliver(convA) = (%q, %v)", reason, err)
	}
	if runner.count() != 1 {
		t.Fatalf("runner count = %d, want 1", runner.count())
	}
	cmd := runner.calls[0]
	if !cmd.ReplaceEnv {
		t.Fatal("expected ReplaceEnv: true")
	}
	for _, arg := range cmd.Args {
		if strings.Contains(arg, "tok-secret-123") {
			t.Fatalf("token leaked into CLI args: %v", cmd.Args)
		}
	}
	envMap := map[string]string{}
	for _, entry := range cmd.Env {
		k, v, _ := strings.Cut(entry, "=")
		envMap[k] = v
	}
	if envMap["ANTIGRAVITY_LS_ADDRESS"] != "127.0.0.1:41234" {
		t.Fatalf("LS address = %q, want verified numeric 127.0.0.1:41234", envMap["ANTIGRAVITY_LS_ADDRESS"])
	}
	if envMap["ANTIGRAVITY_CSRF_TOKEN"] != "tok-secret-123" {
		t.Fatalf("CSRF token missing in env")
	}
	if len(envMap) != 4 {
		t.Fatalf("expected exactly 4 minimal env vars, got %v", envMap)
	}
}

func TestAgyEndpointRegistryReceiptAndPrecedence(t *testing.T) {
	cases := []struct {
		name       string
		res        host.CommandResult
		runErr     error
		wantReason string
		wantEvict  bool
	}{
		{
			name:       "valid receipt",
			res:        host.CommandResult{Stdout: `{"response":{"sendMessage":{"recipientId":"` + testConvA + `","content":"ok"}}}`, ExitCode: 0},
			wantReason: "",
		},
		{
			name:       "rc0 error null rejected",
			res:        host.CommandResult{Stdout: `{"error":null,"response":{"sendMessage":{"recipientId":"` + testConvA + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "rc0 error empty string rejected",
			res:        host.CommandResult{Stdout: `{"error":"","response":{"sendMessage":{"recipientId":"` + testConvA + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "rc0 error whitespace rejected",
			res:        host.CommandResult{Stdout: `{"error":"   ","response":{"sendMessage":{"recipientId":"` + testConvA + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "rc0 error non-string rejected",
			res:        host.CommandResult{Stdout: `{"error":{"msg":"x"},"response":{"sendMessage":{"recipientId":"` + testConvA + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "rc0 error non-empty string returns send-rpc-error",
			res:        host.CommandResult{Stdout: `{"error":"rpc unavailable","response":{}}`, ExitCode: 0},
			wantReason: "send-rpc-error",
			wantEvict:  true,
		},
		{
			name:       "rc1 with JSON rpc error returns send-rpc-error",
			res:        host.CommandResult{Stdout: `{"response":{},"error":"rpc error: code = Unavailable"}`, Stderr: "raw stderr secret", ExitCode: 1},
			runErr:     errors.New("exit status 1"),
			wantReason: "send-rpc-error",
			wantEvict:  true,
		},
		{
			name:       "rc1 non-JSON returns send-failed",
			res:        host.CommandResult{Stdout: "not json", Stderr: "raw stderr secret", ExitCode: 1},
			runErr:     errors.New("exit status 1"),
			wantReason: "send-failed",
			wantEvict:  true,
		},
		{
			name:       "mismatched recipientId rejected",
			res:        host.CommandResult{Stdout: `{"response":{"sendMessage":{"recipientId":"` + testConvB + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "duplicate recipientId rejected",
			res:        host.CommandResult{Stdout: `{"response":{"sendMessage":{"recipientId":"` + testConvB + `","recipientId":"` + testConvA + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "duplicate error key rejected",
			res:        host.CommandResult{Stdout: `{"error":"first","error":"second","response":{"sendMessage":{"recipientId":"` + testConvA + `"}}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "missing sendMessage rejected",
			res:        host.CommandResult{Stdout: `{"response":{}}`, ExitCode: 0},
			wantReason: "send-invalid-response",
			wantEvict:  true,
		},
		{
			name:       "timeout returns send-timeout",
			runErr:     host.ErrTimeout,
			wantReason: "send-timeout",
			wantEvict:  true,
		},
		{
			name:       "output cap returns send-failed",
			runErr:     host.ErrOutputCapExceeded,
			wantReason: "send-failed",
			wantEvict:  true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runner := &fakeAgyRunner{
				runFn: func(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
					return tc.res, tc.runErr
				},
			}
			reg := newTestAgyRegistry(runner, &fakeBindingResolver{})
			if err := reg.Register(testConvA, "127.0.0.1:41234", "secret-tok-xyz"); err != nil {
				t.Fatal(err)
			}
			reason, err := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] test")
			if reason != tc.wantReason {
				t.Fatalf("reason = %q, want %q (err=%v)", reason, tc.wantReason, err)
			}
			if tc.wantReason == "" && err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			if err != nil && (strings.Contains(err.Error(), "secret-tok-xyz") || strings.Contains(err.Error(), "raw stderr secret")) {
				t.Fatalf("error leaked secret/stderr: %v", err)
			}
			if tc.wantEvict {
				r2, _ := reg.Deliver(context.Background(), testConvA, testRunB, "[JAXFLOW] test2")
				if r2 != "no-endpoint" {
					t.Fatalf("expected evicted endpoint, got %q", r2)
				}
			}
		})
	}

	t.Run("missing agy binary does not evict endpoint", func(t *testing.T) {
		reg := NewAgyEndpointRegistry(AgyEndpointRegistryOptions{
			Runner:          &fakeAgyRunner{},
			BindingResolver: &fakeBindingResolver{},
			ResolveAgy:      func() string { return "" },
			Logger:          slog.New(slog.NewTextHandler(io.Discard, nil)),
		})
		if err := reg.Register(testConvA, "127.0.0.1:41234", "tok"); err != nil {
			t.Fatal(err)
		}
		if reason, _ := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] test"); reason != "agy-not-found" {
			t.Fatalf("reason = %q, want agy-not-found", reason)
		}
		// Endpoint stays registered.
		if reason, _ := reg.Deliver(context.Background(), testConvA, testRunB, "[JAXFLOW] test"); reason != "agy-not-found" {
			t.Fatalf("second reason = %q, want agy-not-found (not evicted)", reason)
		}
	})
}

func TestAgyEndpointRegistryGenerationCompareAndEvict(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var calls atomic.Int32

	runner := &fakeAgyRunner{
		runFn: func(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
			if calls.Add(1) == 1 {
				close(started)
				<-release
				return host.CommandResult{ExitCode: 1}, errors.New("stale failure")
			}
			return host.CommandResult{
				Stdout:   fmt.Sprintf(`{"response":{"sendMessage":{"recipientId":%q}}}`, testConvA),
				ExitCode: 0,
			}, nil
		},
	}
	reg := newTestAgyRegistry(runner, &fakeBindingResolver{})
	if err := reg.Register(testConvA, "127.0.0.1:41234", "same-token"); err != nil {
		t.Fatal(err)
	}

	done1 := make(chan string, 1)
	go func() {
		reason, _ := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] old")
		done1 <- reason
	}()
	<-started

	// Refresh with IDENTICAL (address, token) while first delivery is in flight.
	if err := reg.Register(testConvA, "127.0.0.1:41234", "same-token"); err != nil {
		t.Fatal(err)
	}
	close(release)
	if r1 := <-done1; r1 != "send-failed" {
		t.Fatalf("first deliver = %q, want send-failed", r1)
	}

	// Refreshed entry must NOT have been evicted.
	if r2, err := reg.Deliver(context.Background(), testConvA, testRunB, "[JAXFLOW] new"); r2 != "" || err != nil {
		t.Fatalf("second deliver after identical refresh = (%q, %v), want success", r2, err)
	}
}

func TestAgyEndpointRegistryPreResolutionRegistrationOrdering(t *testing.T) {
	oldEntered := make(chan struct{})
	releaseOld := make(chan struct{})

	resolver := &fakeBindingResolver{
		resolveFn: func(address string) (AgyLSBinding, error) {
			if address == "127.0.0.1:41001" {
				close(oldEntered)
				<-releaseOld
				return AgyLSBinding{Address: address, PID: 1001, StartTicks: 11, SocketInode: 101}, nil
			}
			return AgyLSBinding{Address: address, PID: 2002, StartTicks: 22, SocketInode: 202}, nil
		},
	}
	runner := &fakeAgyRunner{}
	reg := newTestAgyRegistry(runner, resolver)

	oldDone := make(chan error, 1)
	go func() {
		oldDone <- reg.Register(testConvA, "127.0.0.1:41001", "old-token")
	}()
	<-oldEntered

	// Newer registration starts after older entered Resolve, and completes first.
	if err := reg.Register(testConvA, "127.0.0.1:41002", "new-token"); err != nil {
		close(releaseOld)
		t.Fatalf("newer Register failed: %v", err)
	}

	// Release older registration; it must NOT overwrite the newer endpoint.
	close(releaseOld)
	if err := <-oldDone; err != nil {
		t.Fatalf("older Register failed: %v", err)
	}

	reg.mu.RLock()
	ep, ok := reg.entries[testConvA]
	reg.mu.RUnlock()
	if !ok {
		t.Fatal("expected registered endpoint for testConvA")
	}
	if ep.Binding.Address != "127.0.0.1:41002" || ep.Token != "new-token" {
		t.Fatalf("endpoint overwritten by stale registration: got (%q, %q), want (127.0.0.1:41002, new-token)", ep.Binding.Address, ep.Token)
	}

	// Confirm Deliver uses the newer endpoint.
	if reason, err := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] ok"); reason != "" || err != nil {
		t.Fatalf("Deliver = (%q, %v)", reason, err)
	}
	cmd := runner.calls[0]
	var sawAddr, sawTok bool
	for _, kv := range cmd.Env {
		if kv == "ANTIGRAVITY_LS_ADDRESS=127.0.0.1:41002" {
			sawAddr = true
		}
		if kv == "ANTIGRAVITY_CSRF_TOKEN=new-token" {
			sawTok = true
		}
	}
	if !sawAddr || !sawTok {
		t.Fatalf("Deliver used wrong endpoint env: %v", cmd.Env)
	}
}

func TestAgyEndpointRegistryStaleRegisterDoesNotReinsertAfterNewerEviction(t *testing.T) {
	oldEntered := make(chan struct{})
	releaseOld := make(chan struct{})

	resolver := &fakeBindingResolver{
		resolveFn: func(address string) (AgyLSBinding, error) {
			if address == "127.0.0.1:41001" {
				close(oldEntered)
				<-releaseOld
				return AgyLSBinding{Address: address, PID: 1001, StartTicks: 11, SocketInode: 101}, nil
			}
			return AgyLSBinding{Address: address, PID: 2002, StartTicks: 22, SocketInode: 202}, nil
		},
	}
	runner := &fakeAgyRunner{
		runFn: func(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
			return host.CommandResult{ExitCode: 1}, errors.New("delivery failed")
		},
	}
	reg := newTestAgyRegistry(runner, resolver)

	oldDone := make(chan error, 1)
	go func() {
		oldDone <- reg.Register(testConvA, "127.0.0.1:41001", "old-token")
	}()
	<-oldEntered

	// Newer registration commits while older registration is paused in Resolve.
	if err := reg.Register(testConvA, "127.0.0.1:41002", "new-token"); err != nil {
		close(releaseOld)
		t.Fatalf("newer Register failed: %v", err)
	}

	// Delivery against the newer endpoint fails and evicts it.
	if reason, err := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] fail"); reason != "send-failed" || err == nil {
		close(releaseOld)
		t.Fatalf("Deliver = (%q, %v), want send-failed", reason, err)
	}

	// Release older registration: it must return nil WITHOUT re-inserting the stale endpoint.
	close(releaseOld)
	if err := <-oldDone; err != nil {
		t.Fatalf("older Register failed: %v", err)
	}

	if reason, err := reg.Deliver(context.Background(), testConvA, testRunB, "[JAXFLOW] after-evict"); reason != "no-endpoint" || err == nil {
		t.Fatalf("Deliver after stale Register resumed = (%q, %v), want no-endpoint", reason, err)
	}
	reg.mu.RLock()
	pendingLen := len(reg.pendingRegs)
	maxGenLen := len(reg.maxCommittedGen)
	reg.mu.RUnlock()
	if pendingLen != 0 || maxGenLen != 0 {
		t.Fatalf("expected generation tracking maps cleaned up, got pendingRegs=%d maxCommittedGen=%d", pendingLen, maxGenLen)
	}
}

func TestAgyEndpointRegistrySingleflightCancelShutdownAndCapacity(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	runner := &fakeAgyRunner{
		runFn: func(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
			close(started)
			<-release
			return host.CommandResult{
				Stdout:   fmt.Sprintf(`{"response":{"sendMessage":{"recipientId":%q}}}`, testConvA),
				ExitCode: 0,
			}, nil
		},
	}
	reg := newTestAgyRegistry(runner, &fakeBindingResolver{})
	if err := reg.Register(testConvA, "127.0.0.1:41234", "tok"); err != nil {
		t.Fatal(err)
	}

	// Caller 1 starts delivery, caller 2 joins same (convA, runA).
	ctx1, cancel1 := context.WithCancel(context.Background())
	res1 := make(chan string, 1)
	go func() {
		reason, _ := reg.Deliver(ctx1, testConvA, testRunA, "[JAXFLOW] line")
		res1 <- reason
	}()
	<-started

	// DeliveryStatus reports runA as in_flight.
	deliv, inflight, err := reg.DeliveryStatus(testConvA, []string{testRunA, testRunB})
	if err != nil {
		t.Fatal(err)
	}
	if len(deliv) != 0 || len(inflight) != 1 || inflight[0] != testRunA {
		t.Fatalf("DeliveryStatus during flight = (%v, %v)", deliv, inflight)
	}

	res2 := make(chan string, 1)
	go func() {
		reason, _ := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] line")
		res2 <- reason
	}()
	time.Sleep(20 * time.Millisecond)

	// Cancel caller 1: returns immediately without aborting caller 2 or evicting endpoint.
	cancel1()
	if r1 := <-res1; r1 != "send-failed" {
		t.Fatalf("canceled caller 1 = %q, want send-failed", r1)
	}

	// Start Shutdown while caller 2 is still waiting on flight.done.
	shutDone := make(chan error, 1)
	go func() {
		shutDone <- reg.Shutdown(context.Background())
	}()
	time.Sleep(20 * time.Millisecond)

	// Post-Shutdown Deliver calls on in-flight and new keys fail fast with shutting-down.
	if r, _ := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] line"); r != "shutting-down" {
		t.Fatalf("post-shutdown Deliver(in-flight) = %q, want shutting-down", r)
	}
	if r, _ := reg.Deliver(context.Background(), testConvA, testRunB, "[JAXFLOW] line"); r != "shutting-down" {
		t.Fatalf("post-shutdown Deliver(new) = %q, want shutting-down", r)
	}

	// Release active delivery: pre-shutdown waiter (caller 2) finishes and receipt is recorded.
	close(release)
	if r2 := <-res2; r2 != "" {
		t.Fatalf("caller 2 = %q, want success", r2)
	}
	if err := <-shutDone; err != nil {
		t.Fatalf("Shutdown err = %v", err)
	}
	if runner.count() != 1 {
		t.Fatalf("singleflight runner count = %d, want 1", runner.count())
	}

	// Post-Shutdown Deliver on already-cached (delivered) key ALSO returns shutting-down.
	if r, _ := reg.Deliver(context.Background(), testConvA, testRunA, "[JAXFLOW] line"); r != "shutting-down" {
		t.Fatalf("post-shutdown Deliver(cached) = %q, want shutting-down", r)
	}

	// DeliveryStatus still reports recorded receipt.
	deliv, inflight, err = reg.DeliveryStatus(testConvA, []string{testRunA})
	if err != nil || len(deliv) != 1 || deliv[0] != testRunA || len(inflight) != 0 {
		t.Fatalf("DeliveryStatus after finish = (%v, %v, %v)", deliv, inflight, err)
	}

	// Non-closing idempotency + capacity eviction.
	t.Run("idempotency and capacity caps", func(t *testing.T) {
		r2 := &fakeAgyRunner{}
		nowVal := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
		reg2 := NewAgyEndpointRegistry(AgyEndpointRegistryOptions{
			Runner:          r2,
			BindingResolver: &fakeBindingResolver{},
			ResolveAgy:      func() string { return "/usr/local/bin/agy" },
			Now: func() time.Time {
				nowVal = nowVal.Add(time.Second)
				return nowVal
			},
			Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		})
		for i := 0; i < AgyEndpointMaxEntries+5; i++ {
			id := fmt.Sprintf("11111111-1111-4111-8111-%012d", i)
			if err := reg2.Register(id, "127.0.0.1:41234", "tok"); err != nil {
				t.Fatalf("Register %d: %v", i, err)
			}
		}
		if len(reg2.entries) != AgyEndpointMaxEntries {
			t.Fatalf("entries len = %d, want %d", len(reg2.entries), AgyEndpointMaxEntries)
		}
		oldestID := fmt.Sprintf("11111111-1111-4111-8111-%012d", 0)
		if _, ok := reg2.entries[oldestID]; ok {
			t.Fatalf("oldest entry %s was not evicted", oldestID)
		}

		activeID := fmt.Sprintf("11111111-1111-4111-8111-%012d", AgyEndpointMaxEntries+4)
		for i := 0; i < AgyDeliveredMaxEntries+5; i++ {
			runID := fmt.Sprintf("%012x", i+1)
			if reason, err := reg2.Deliver(context.Background(), activeID, runID, "[JAXFLOW] ok"); reason != "" || err != nil {
				t.Fatalf("Deliver %d: %q %v", i, reason, err)
			}
		}
		if len(reg2.delivered) != AgyDeliveredMaxEntries {
			t.Fatalf("delivered len = %d, want %d", len(reg2.delivered), AgyDeliveredMaxEntries)
		}
		// Second Deliver for still-cached run is an idempotent no-op.
		before := r2.count()
		lastRun := fmt.Sprintf("%012x", AgyDeliveredMaxEntries+5)
		if reason, err := reg2.Deliver(context.Background(), activeID, lastRun, "[JAXFLOW] ok"); reason != "" || err != nil {
			t.Fatalf("idempotent Deliver = (%q, %v)", reason, err)
		}
		if r2.count() != before {
			t.Fatalf("idempotent Deliver re-invoked runner")
		}
	})
}
