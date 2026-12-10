package workflow

import (
	"context"
	"errors"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func TestAgyClientRejectsSymlinkParentSymlinkSocketPeerUIDMismatchAndRedirects(t *testing.T) {
	t.Run("rejects symlinked parent directory before dialing", func(t *testing.T) {
		realDir := shortSocketDir(t)
		reg := newTestAgyRegistry(&fakeAgyRunner{}, &fakeBindingResolver{})
		srv, err := StartAgySocketServer(realDir, reg)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = srv.Close(context.Background()) }()

		linkParent := shortSocketDir(t)
		symlinkDir := filepath.Join(linkParent, "alias")
		if err := os.Symlink(realDir, symlinkDir); err != nil {
			t.Fatal(err)
		}
		if err := RegisterAgyEndpoint(context.Background(), filepath.Join(symlinkDir, AgySocketName), testConvA, "127.0.0.1:41234", "tok"); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("symlinked parent err = %v, want ErrUnsafePath", err)
		}

		// Symlink at final socket path rejected before dialing.
		symSock := filepath.Join(linkParent, AgySocketName)
		if err := os.Symlink(srv.SockPath(), symSock); err != nil {
			t.Fatal(err)
		}
		if err := RegisterAgyEndpoint(context.Background(), symSock, testConvA, "127.0.0.1:41234", "tok"); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("symlinked socket err = %v, want ErrUnsafePath", err)
		}
	})

	t.Run("client SO_PEERCRED rejects mismatched server UID before sending any bytes", func(t *testing.T) {
		dir := shortSocketDir(t)
		sockPath := filepath.Join(dir, AgySocketName)
		ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: sockPath, Net: "unix"})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()

		var bytesRead atomic.Int64
		done := make(chan struct{})
		go func() {
			defer close(done)
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			buf := make([]byte, 1024)
			n, _ := conn.Read(buf)
			bytesRead.Add(int64(n))
		}()

		origPeerFn := clientPeerUIDFunc
		clientPeerUIDFunc = func(*net.UnixConn) (uint32, error) {
			return uint32(os.Getuid()) + 777, nil
		}
		t.Cleanup(func() { clientPeerUIDFunc = origPeerFn })

		err = RegisterAgyEndpoint(context.Background(), sockPath, testConvA, "127.0.0.1:41234", "never-send-this-token")
		_ = ln.Close()
		<-done
		if err == nil || !strings.Contains(err.Error(), "peer uid mismatch") {
			t.Fatalf("client SO_PEERCRED err = %v, want peer uid mismatch", err)
		}
		if bytesRead.Load() != 0 {
			t.Fatalf("client sent %d bytes before verifying server peer UID, want 0", bytesRead.Load())
		}
	})

	t.Run("rejects 3xx redirect responses and never follows them", func(t *testing.T) {
		dir := shortSocketDir(t)
		sockPath := filepath.Join(dir, AgySocketName)
		ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: sockPath, Net: "unix"})
		if err != nil {
			t.Fatal(err)
		}
		var followed atomic.Int32
		srv := &http.Server{
			Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/redirected" {
					followed.Add(1)
					w.WriteHeader(http.StatusOK)
					return
				}
				http.Redirect(w, r, "http://unix/redirected", http.StatusFound)
			}),
		}
		go func() { _ = srv.Serve(ln) }()
		defer func() { _ = srv.Close() }()

		if err := RegisterAgyEndpoint(context.Background(), sockPath, testConvA, "127.0.0.1:41234", "tok"); err == nil {
			t.Fatal("expected 3xx redirect rejection")
		}
		if followed.Load() != 0 {
			t.Fatalf("redirect target hit %d times, want 0", followed.Load())
		}
	})
}
