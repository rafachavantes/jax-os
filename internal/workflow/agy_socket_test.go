package workflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func shortSocketDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("/tmp", "jx-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

func TestAgySocketStartupHygieneFlockAndClose(t *testing.T) {
	t.Run("binds 0600 inside private 0700 home and cleans up own socket on Close", func(t *testing.T) {
		dir := shortSocketDir(t)
		reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{})
		srv, err := StartAgySocketServer(dir, reg)
		if err != nil {
			t.Fatalf("StartAgySocketServer: %v", err)
		}
		dirInfo, err := os.Stat(dir)
		if err != nil || dirInfo.Mode().Perm() != 0o700 {
			t.Fatalf("dir perm = %o, want 0700 (err=%v)", dirInfo.Mode().Perm(), err)
		}
		sockPath := filepath.Join(dir, AgySocketName)
		sockInfo, err := os.Lstat(sockPath)
		if err != nil || sockInfo.Mode().Perm() != 0o600 {
			t.Fatalf("sock perm = %o, want 0600 (err=%v)", sockInfo.Mode().Perm(), err)
		}
		if err := srv.Close(context.Background()); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if _, err := os.Lstat(sockPath); !os.IsNotExist(err) {
			t.Fatalf("socket not removed after Close: %v", err)
		}
	})

	t.Run("refuses group- or world-accessible home and preserves existing permissions on failure", func(t *testing.T) {
		reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{})

		dir750 := shortSocketDir(t)
		if err := os.Chmod(dir750, 0o750); err != nil {
			t.Fatal(err)
		}
		if _, err := StartAgySocketServer(dir750, reg); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("StartAgySocketServer(0750) err = %v, want ErrUnsafePath", err)
		}
		info750, err := os.Stat(dir750)
		if err != nil || info750.Mode().Perm() != 0o750 {
			t.Fatalf("dir750 perm mutated on failed startup: got %o, want 0750 (err=%v)", info750.Mode().Perm(), err)
		}
		if _, err := os.Lstat(filepath.Join(dir750, AgyLockName)); !os.IsNotExist(err) {
			t.Fatalf("lock file created inside rejected 0750 home: %v", err)
		}

		// Even with an unexpected file at socket path inside a 0755 home, home permissions stay untouched.
		dir755 := shortSocketDir(t)
		if err := os.WriteFile(filepath.Join(dir755, AgySocketName), []byte("keep"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(dir755, 0o755); err != nil {
			t.Fatal(err)
		}
		if _, err := StartAgySocketServer(dir755, reg); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("StartAgySocketServer(0755) err = %v, want ErrUnsafePath", err)
		}
		info755, err := os.Stat(dir755)
		if err != nil || info755.Mode().Perm() != 0o755 {
			t.Fatalf("dir755 perm mutated on failed startup: got %o, want 0755 (err=%v)", info755.Mode().Perm(), err)
		}
	})

	t.Run("refuses regular file, symlink, live listener, and probe timeout without unlinking", func(t *testing.T) {
		// Regular file
		dir1 := shortSocketDir(t)
		reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{})
		fileSock := filepath.Join(dir1, AgySocketName)
		if err := os.WriteFile(fileSock, []byte("keep"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := StartAgySocketServer(dir1, reg); err == nil {
			t.Fatal("expected refusal for regular file at socket path")
		}
		if raw, err := os.ReadFile(fileSock); err != nil || string(raw) != "keep" {
			t.Fatalf("regular file was modified/unlinked: %q, %v", raw, err)
		}

		// Symlink at socket path
		dir2 := shortSocketDir(t)
		target := filepath.Join(dir2, "target")
		if err := os.WriteFile(target, []byte("keep"), 0o600); err != nil {
			t.Fatal(err)
		}
		linkSock := filepath.Join(dir2, AgySocketName)
		if err := os.Symlink(target, linkSock); err != nil {
			t.Fatal(err)
		}
		if _, err := StartAgySocketServer(dir2, reg); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("StartAgySocketServer symlink socket err = %v, want ErrUnsafePath", err)
		}
		if _, err := os.Lstat(linkSock); err != nil {
			t.Fatalf("symlink was unlinked: %v", err)
		}
		if raw, err := os.ReadFile(target); err != nil || string(raw) != "keep" {
			t.Fatalf("symlink target modified: %q, %v", raw, err)
		}

		// Symlinked parent directory
		outsideDir := shortSocketDir(t)
		parentRoot := shortSocketDir(t)
		linkHome := filepath.Join(parentRoot, "home-link")
		if err := os.Symlink(outsideDir, linkHome); err != nil {
			t.Fatal(err)
		}
		if _, err := StartAgySocketServer(linkHome, reg); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("StartAgySocketServer symlink home err = %v, want ErrUnsafePath", err)
		}
		if _, err := os.Lstat(filepath.Join(outsideDir, AgySocketName)); !os.IsNotExist(err) {
			t.Fatalf("socket created inside outside symlink target: %v", err)
		}

		// Live listener
		dir3 := shortSocketDir(t)
		srv, err := StartAgySocketServer(dir3, reg)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = srv.Close(context.Background()) }()
		if _, err := StartAgySocketServer(dir3, reg); err == nil {
			t.Fatal("expected refusal when live server owns socket")
		}

		// Non-ECONNREFUSED probe error (timeout) must fail closed without unlinking
		dir4 := shortSocketDir(t)
		staleLn, err := net.ListenUnix("unix", &net.UnixAddr{Name: filepath.Join(dir4, AgySocketName), Net: "unix"})
		if err != nil {
			t.Fatal(err)
		}
		staleLn.SetUnlinkOnClose(false)
		_ = staleLn.Close()
		if _, err := startAgySocketServerWithOptions(dir4, reg, agySocketOptions{
			probeDial: func(string, time.Duration) (net.Conn, error) {
				return nil, context.DeadlineExceeded
			},
		}); err == nil {
			t.Fatal("expected fail-closed refusal on probe timeout")
		}
		if _, err := os.Lstat(filepath.Join(dir4, AgySocketName)); err != nil {
			t.Fatalf("socket unlinked on non-ECONNREFUSED probe error: %v", err)
		}
		// Now real startup reclaims definitive ECONNREFUSED stale socket.
		srv4, err := StartAgySocketServer(dir4, reg)
		if err != nil {
			t.Fatalf("reclaim ECONNREFUSED stale socket: %v", err)
		}
		_ = srv4.Close(context.Background())
	})

	t.Run("startup and Close respect flock deadline when lock held externally", func(t *testing.T) {
		dir := shortSocketDir(t)
		reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{})
		srv, err := StartAgySocketServer(dir, reg)
		if err != nil {
			t.Fatal(err)
		}
		sockPath := filepath.Join(dir, AgySocketName)

		lockPath := filepath.Join(dir, AgyLockName)
		lockFD, err := unix.Open(lockPath, unix.O_CREAT|unix.O_RDWR|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
		if err != nil {
			t.Fatal(err)
		}
		if err := unix.Flock(lockFD, unix.LOCK_EX|unix.LOCK_NB); err != nil {
			_ = unix.Close(lockFD)
			t.Fatal(err)
		}
		defer func() {
			_ = unix.Flock(lockFD, unix.LOCK_UN)
			_ = unix.Close(lockFD)
		}()

		// Startup fails fast within startupLockTimeout.
		start := time.Now()
		if _, err := startAgySocketServerWithOptions(dir, reg, agySocketOptions{
			startupLockTimeout: 120 * time.Millisecond,
		}); err == nil {
			t.Fatal("expected startup lock timeout error")
		}
		if elapsed := time.Since(start); elapsed > time.Second {
			t.Fatalf("startup lock timeout took too long: %v", elapsed)
		}

		// Close respects ctx deadline, skips unlinkat, and closes listener.
		closeCtx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
		defer cancel()
		cStart := time.Now()
		_ = srv.Close(closeCtx)
		if elapsed := time.Since(cStart); elapsed > time.Second {
			t.Fatalf("Close blocked past deadline: %v", elapsed)
		}
		if _, err := os.Lstat(sockPath); err != nil {
			t.Fatalf("Close unlinked socket without holding flock: %v", err)
		}
	})

	t.Run("concurrent startups serialize cleanly and Close does not unlink new server", func(t *testing.T) {
		dir := shortSocketDir(t)
		reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{})

		var wg sync.WaitGroup
		var okMu sync.Mutex
		var winners []*AgySocketServer
		for i := 0; i < 4; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				srv, err := StartAgySocketServer(dir, reg)
				if err == nil {
					okMu.Lock()
					winners = append(winners, srv)
					okMu.Unlock()
				}
			}()
		}
		wg.Wait()
		if len(winners) != 1 {
			t.Fatalf("expected exactly 1 concurrent startup winner, got %d", len(winners))
		}

		// Close winner and immediately start replacement in parallel; replacement socket must remain intact.
		var wg2 sync.WaitGroup
		wg2.Add(2)
		var nextSrv *AgySocketServer
		var nextErr error
		go func() {
			defer wg2.Done()
			_ = winners[0].Close(context.Background())
		}()
		go func() {
			defer wg2.Done()
			for i := 0; i < 20; i++ {
				nextSrv, nextErr = StartAgySocketServer(dir, reg)
				if nextErr == nil {
					return
				}
				time.Sleep(15 * time.Millisecond)
			}
		}()
		wg2.Wait()
		if nextErr != nil || nextSrv == nil {
			t.Fatalf("replacement startup failed: %v", nextErr)
		}
		defer func() { _ = nextSrv.Close(context.Background()) }()
		if err := RegisterAgyEndpoint(context.Background(), nextSrv.SockPath(), testConvA, "127.0.0.1:41234", "tok123"); err != nil {
			t.Fatalf("replacement server unusable after concurrent close: %v", err)
		}
	})
}

func TestAgySocketServerPeerAuthAndClosedSchemaRoutes(t *testing.T) {
	dir := shortSocketDir(t)
	runner := &fakeAgyRunner{}
	reg := newTestAgyRegistry(runner, &fakeBindingResolver{})
	srv, err := StartAgySocketServer(dir, reg)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srv.Close(context.Background()) }()

	sock := srv.SockPath()
	client := newAgyUnixClient(sock, 2*time.Second)

	// Non-POST returns 405 with Cache-Control: no-store.
	for _, route := range []string{"/agy-endpoint", "/agy-callback", "/agy-delivered"} {
		resp, err := client.Get("http://unix" + route)
		if err != nil {
			t.Fatalf("GET %s: %v", route, err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusMethodNotAllowed {
			t.Fatalf("GET %s status = %d, want 405", route, resp.StatusCode)
		}
		if resp.Header.Get("Cache-Control") != "no-store" {
			t.Fatalf("GET %s Cache-Control = %q", route, resp.Header.Get("Cache-Control"))
		}
	}

	// Unknown field, case-mismatched alias, duplicate key, and wrong-typed field all rejected without echoing token.
	for _, tc := range []struct {
		name  string
		route string
		body  string
	}{
		{
			name:  "unknown field",
			route: "/agy-endpoint",
			body:  `{"conversation_id":"` + testConvA + `","address":"127.0.0.1:41234","token":"super-secret-tok","extra":1}`,
		},
		{
			name:  "case-mismatched alias",
			route: "/agy-endpoint",
			body:  `{"Conversation_ID":"` + testConvA + `","address":"127.0.0.1:41234","token":"super-secret-tok"}`,
		},
		{
			name:  "duplicate key",
			route: "/agy-endpoint",
			body:  `{"conversation_id":"` + testConvB + `","conversation_id":"` + testConvA + `","address":"127.0.0.1:41234","token":"super-secret-tok"}`,
		},
		{
			name:  "wrong field type",
			route: "/agy-endpoint",
			body:  `{"conversation_id":123,"address":"127.0.0.1:41234","token":"super-secret-tok"}`,
		},
		{
			name:  "wrong run_ids element type",
			route: "/agy-delivered",
			body:  `{"caller_session":"` + testConvA + `","run_ids":[123]}`,
		},
		{
			name:  "null run_ids rejected",
			route: "/agy-delivered",
			body:  `{"caller_session":"` + testConvA + `","run_ids":null}`,
		},
	} {
		resp, err := client.Post("http://unix"+tc.route, "application/json", strings.NewReader(tc.body))
		if err != nil {
			t.Fatalf("%s POST: %v", tc.name, err)
		}
		var decoded map[string]any
		_ = json.NewDecoder(resp.Body).Decode(&decoded)
		_ = resp.Body.Close()
		if decoded["ok"] != false || decoded["error"] != "invalid-payload" {
			t.Fatalf("%s resp = %v, want invalid-payload", tc.name, decoded)
		}
		if strings.Contains(decoded["error"].(string), "super-secret-tok") {
			t.Fatalf("%s: token leaked in response", tc.name)
		}
	}

	// Happy path: Register -> Deliver -> CheckAgyDeliveredBatch.
	if err := RegisterAgyEndpoint(context.Background(), sock, testConvA, "127.0.0.1:41234", "tok-123"); err != nil {
		t.Fatalf("RegisterAgyEndpoint: %v", err)
	}
	ok, err := DeliverAgyCallback(context.Background(), sock, testConvA, testRunA, "[JAXFLOW] spec "+testRunA+" finished")
	if err != nil || !ok {
		t.Fatalf("DeliverAgyCallback = (%v, %v)", ok, err)
	}
	status, err := CheckAgyDeliveredBatch(context.Background(), sock, testConvA, []string{testRunA, testRunB})
	if err != nil {
		t.Fatalf("CheckAgyDeliveredBatch: %v", err)
	}
	if !status.Delivered[testRunA] || status.Delivered[testRunB] || len(status.InFlight) != 0 {
		t.Fatalf("status = %+v", status)
	}

	// Server SO_PEERCRED rejects mismatched UID via peerUIDFunc seam.
	dirMismatch := shortSocketDir(t)
	srvMismatch, err := startAgySocketServerWithOptions(dirMismatch, reg, agySocketOptions{
		expectedUID: uint32(os.Getuid()),
		peerUIDFunc: func(*net.UnixConn) (uint32, error) {
			return uint32(os.Getuid()) + 999, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = srvMismatch.Close(context.Background()) }()
	if err := RegisterAgyEndpoint(context.Background(), srvMismatch.SockPath(), testConvA, "127.0.0.1:41234", "tok"); err == nil {
		t.Fatal("expected server SO_PEERCRED UID mismatch rejection")
	}

	// Off-host JAXOS_API_URL + HTTP_PROXY trap receives zero requests.
	var trapHits atomic.Int32
	trap := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		trapHits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer trap.Close()
	t.Setenv("JAXOS_API_URL", trap.URL)
	t.Setenv("HTTP_PROXY", trap.URL)
	t.Setenv("HTTPS_PROXY", trap.URL)
	if err := RegisterAgyEndpoint(context.Background(), sock, testConvA, "127.0.0.1:41234", "tok-2"); err != nil {
		t.Fatalf("RegisterAgyEndpoint with proxy env: %v", err)
	}
	if trapHits.Load() != 0 {
		t.Fatalf("trap server received %d requests, want 0", trapHits.Load())
	}

	// Suppress unused bytes import lint check if needed by testing trailing JSON bytes.
	trailResp, err := client.Post("http://unix/agy-callback", "application/json", bytes.NewBufferString(`{"caller_session":"`+testConvA+`","run_id":"`+testRunA+`","line":"hi"}{"extra":1}`))
	if err != nil {
		t.Fatal(err)
	}
	var trailDecoded map[string]any
	_ = json.NewDecoder(trailResp.Body).Decode(&trailDecoded)
	_ = trailResp.Body.Close()
	if trailDecoded["ok"] != false || trailDecoded["error"] != "invalid-payload" {
		t.Fatalf("trailing json resp = %v", trailDecoded)
	}
}
