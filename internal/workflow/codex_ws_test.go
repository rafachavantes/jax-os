package workflow

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

type testWSConn struct {
	conn net.Conn
	r    *bufio.Reader
}

func startTestWSServer(t *testing.T, handler func(*testWSConn)) string {
	t.Helper()
	dir := t.TempDir()
	socketPath := filepath.Join(dir, "test.sock")
	listener, err := net.Listen("unix", socketPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		r := bufio.NewReader(conn)
		key := ""
		for {
			line, err := r.ReadString('\n')
			if err != nil {
				return
			}
			line = strings.TrimRight(line, "\r\n")
			if line == "" {
				break
			}
			if strings.HasPrefix(strings.ToLower(line), "sec-websocket-key:") {
				key = strings.TrimSpace(line[len("sec-websocket-key:"):])
			}
		}
		mac := sha1.Sum([]byte(key + wsGUID))
		accept := base64.StdEncoding.EncodeToString(mac[:])
		_, _ = fmt.Fprintf(conn, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n", accept)
		handler(&testWSConn{conn: conn, r: r})
	}()
	return socketPath
}

func (c *testWSConn) readFrame() (bool, byte, []byte, error) {
	head := make([]byte, 2)
	if _, err := io.ReadFull(c.r, head); err != nil {
		return false, 0, nil, err
	}
	fin := head[0]&0x80 != 0
	opcode := head[0] & 0x0f
	masked := head[1]&0x80 != 0
	length := uint64(head[1] & 0x7f)
	switch length {
	case 126:
		var ext [2]byte
		if _, err := io.ReadFull(c.r, ext[:]); err != nil {
			return false, 0, nil, err
		}
		length = uint64(binary.BigEndian.Uint16(ext[:]))
	case 127:
		var ext [8]byte
		if _, err := io.ReadFull(c.r, ext[:]); err != nil {
			return false, 0, nil, err
		}
		length = binary.BigEndian.Uint64(ext[:])
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(c.r, mask[:]); err != nil {
			return false, 0, nil, err
		}
	}
	payload := make([]byte, length)
	if _, err := io.ReadFull(c.r, payload); err != nil {
		return false, 0, nil, err
	}
	if masked {
		for i := range payload {
			payload[i] ^= mask[i%4]
		}
	}
	return fin, opcode, payload, nil
}

func (c *testWSConn) writeFrame(fin bool, opcode byte, payload []byte) error {
	first := opcode
	if fin {
		first |= 0x80
	}
	header := []byte{first}
	n := len(payload)
	switch {
	case n <= 125:
		header = append(header, byte(n))
	case n <= 0xFFFF:
		header = append(header, 126, byte(n>>8), byte(n))
	default:
		header = append(header, 127)
		var length [8]byte
		binary.BigEndian.PutUint64(length[:], uint64(n))
		header = append(header, length[:]...)
	}
	_, err := c.conn.Write(append(header, payload...))
	return err
}

func (c *testWSConn) readMessage() ([]byte, error) {
	var message []byte
	for {
		fin, opcode, payload, err := c.readFrame()
		if err != nil {
			return nil, err
		}
		switch opcode {
		case wsOpcodeText, wsOpcodeContinuation:
			message = append(message, payload...)
		case wsOpcodePing, wsOpcodePong:
			continue
		case wsOpcodeClose:
			return nil, io.EOF
		}
		if fin {
			return message, nil
		}
	}
}

type rpcRequest struct {
	Method string         `json:"method"`
	ID     *int64         `json:"id"`
	Params map[string]any `json:"params"`
}

func (c *testWSConn) reply(id int64, result any) error {
	payload, _ := json.Marshal(map[string]any{"id": id, "result": result})
	return c.writeFrame(true, wsOpcodeText, payload)
}

func readRPCRequest(t *testing.T, c *testWSConn) rpcRequest {
	t.Helper()
	raw, err := c.readMessage()
	if err != nil {
		return rpcRequest{}
	}
	var req rpcRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		t.Fatalf("bad rpc json: %v", err)
	}
	return req
}

func TestCollectCodexSnapshotFragmentedResponseAndPing(t *testing.T) {
	const id = "0191f0aa-dddd-7000-8000-00000000000a"
	socketPath := startTestWSServer(t, func(c *testWSConn) {
		for {
			req := readRPCRequest(t, c)
			if req.Method == "" {
				return
			}
			switch req.Method {
			case "initialize":
				_ = c.reply(*req.ID, map[string]any{})
			case "thread/loaded/list":
				response, _ := json.Marshal(map[string]any{
					"id": *req.ID, "result": map[string]any{"data": []string{id}, "nextCursor": nil},
				})
				half := len(response) / 2
				_ = c.writeFrame(false, wsOpcodeText, response[:half])
				_ = c.writeFrame(true, wsOpcodePing, []byte("hb"))
				_, opcode, payload, err := c.readFrame()
				if err != nil || opcode != wsOpcodePong || string(payload) != "hb" {
					t.Errorf("pong missing opcode=%d payload=%q err=%v", opcode, payload, err)
				}
				_ = c.writeFrame(true, wsOpcodeContinuation, response[half:])
			case "thread/read":
				_ = c.reply(*req.ID, map[string]any{"thread": map[string]any{
					"id": id, "source": "cli", "status": map[string]any{"type": "idle"}, "cwd": "",
				}})
			}
		}
	})
	snapshot, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{SocketPath: socketPath, Timeout: 2 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if !snapshot.Ok || snapshot.Truncated || len(snapshot.Threads) != 1 || snapshot.Threads[0].ThreadID != id {
		t.Fatalf("snapshot = %#v", snapshot)
	}
	if len(snapshot.LoadedThreadIDs) != 1 || snapshot.LoadedThreadIDs[0] != id {
		t.Fatalf("loaded ids = %v", snapshot.LoadedThreadIDs)
	}
}

func TestCollectCodexSnapshotRejectsOversizeFrames(t *testing.T) {
	for name, send := range map[string]func(*testWSConn){
		"single": func(c *testWSConn) {
			_ = c.writeFrame(true, wsOpcodeText, make([]byte, wsMaxMessageBytes+1))
		},
		"aggregate": func(c *testWSConn) {
			_ = c.writeFrame(false, wsOpcodeText, make([]byte, 600*1024))
			_ = c.writeFrame(true, wsOpcodeContinuation, make([]byte, 600*1024))
		},
	} {
		t.Run(name, func(t *testing.T) {
			socketPath := startTestWSServer(t, func(c *testWSConn) {
				req := readRPCRequest(t, c)
				if req.Method == "initialize" {
					_ = c.reply(*req.ID, map[string]any{})
					req = readRPCRequest(t, c)
				}
				send(c)
				select {}
			})
			snapshot, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{SocketPath: socketPath, Timeout: 2 * time.Second})
			if err != nil {
				t.Fatal(err)
			}
			if snapshot.Ok {
				t.Fatalf("oversize frame accepted: %#v", snapshot)
			}
		})
	}
}

func TestCollectCodexSnapshotPreDedupTruncation(t *testing.T) {
	const idA = "0191f0aa-dddd-7000-8000-00000000000a"
	const idB = "0191f0aa-dddd-7000-8000-00000000000b"
	pages := [][]string{make([]string, 60), make([]string, 40)}
	for i := range pages[0] {
		pages[0][i] = idA
	}
	for i := range pages[1] {
		pages[1][i] = idB
	}
	socketPath := startTestWSServer(t, func(c *testWSConn) {
		page := 0
		for {
			req := readRPCRequest(t, c)
			if req.Method == "" {
				return
			}
			switch req.Method {
			case "initialize":
				_ = c.reply(*req.ID, map[string]any{})
			case "thread/loaded/list":
				var ids []string
				if page < len(pages) {
					ids = pages[page]
				}
				page++
				_ = c.reply(*req.ID, map[string]any{"data": ids, "nextCursor": "more"})
			case "thread/read":
				_ = c.reply(*req.ID, map[string]any{})
			}
		}
	})
	snapshot, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{SocketPath: socketPath, Timeout: 2 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if !snapshot.Ok || !snapshot.Truncated || snapshot.LoadedThreadIDs != nil {
		t.Fatalf("snapshot = %#v", snapshot)
	}
}

func TestCollectCodexSnapshotOwnerCacheAndConcurrentReads(t *testing.T) {
	const idA = "0191f0aa-dddd-7000-8000-00000000000a"
	const idB = "0191f0aa-dddd-7000-8000-00000000000b"
	ids := []string{idA, idB}
	serve := func(c *testWSConn) {
		for {
			req := readRPCRequest(t, c)
			if req.Method == "" {
				return
			}
			switch req.Method {
			case "initialize":
				_ = c.reply(*req.ID, map[string]any{})
			case "thread/loaded/list":
				_ = c.reply(*req.ID, map[string]any{"data": ids, "nextCursor": nil})
			case "thread/read":
				threadID, _ := req.Params["threadId"].(string)
				_ = c.reply(*req.ID, map[string]any{"thread": map[string]any{
					"id": threadID, "source": "vscode", "status": map[string]any{"type": "idle"}, "cwd": "/repo",
				}})
			}
		}
	}
	var callsMu sync.Mutex
	calls := 0
	ownerFor := func(_ context.Context, cwd string) (string, bool) {
		callsMu.Lock()
		calls++
		callsMu.Unlock()
		return "jax-os", true
	}
	cache := core.NewSingleFlightCache[string, string](60*time.Second, 8)
	for i := 0; i < 2; i++ {
		socketPath := startTestWSServer(t, serve)
		snapshot, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{
			SocketPath: socketPath, Timeout: 2 * time.Second, OwnerFor: ownerFor, OwnerCache: cache,
		})
		if err != nil {
			t.Fatal(err)
		}
		if !snapshot.Ok || len(snapshot.Threads) != 2 {
			t.Fatalf("snapshot = %#v", snapshot)
		}
		for _, thread := range snapshot.Threads {
			if thread.Owner == nil || *thread.Owner != "jax-os" {
				t.Fatalf("owner = %#v", thread.Owner)
			}
		}
	}
	if calls != 1 {
		t.Fatalf("owner resolver calls = %d, want 1 cached", calls)
	}
}

func TestCollectCodexSnapshotSharedDeadline(t *testing.T) {
	socketPath := startTestWSServer(t, func(c *testWSConn) {
		time.Sleep(300 * time.Millisecond)
	})
	started := time.Now()
	snapshot, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{SocketPath: socketPath, Timeout: 50 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if snapshot.Ok || time.Since(started) > 250*time.Millisecond {
		t.Fatalf("snapshot = %#v after %v", snapshot, time.Since(started))
	}
}

type fakeRunner struct {
	err host.CommandResult
	e   error
}

func (f fakeRunner) Run(context.Context, host.Command) (host.CommandResult, error) {
	return f.err, f.e
}

func TestCodexQueueMessageErrorMapping(t *testing.T) {
	if err := CodexQueueMessage(context.Background(), fakeRunner{}, "id", "x"); err != nil {
		t.Fatalf("success: %v", err)
	}
	if err := CodexQueueMessage(context.Background(), fakeRunner{e: host.ErrTimeout}, "id", "x"); err == nil || err.Error() != "codex queue timeout" {
		t.Fatalf("timeout err = %v", err)
	}
	if err := CodexQueueMessage(context.Background(), fakeRunner{e: &exec.Error{Name: "codex", Err: exec.ErrNotFound}}, "id", "x"); err == nil || err.Error() != "codex queue cli missing" {
		t.Fatalf("missing err = %v", err)
	}
	if err := CodexQueueMessage(context.Background(), fakeRunner{e: &exec.ExitError{}}, "id", "x"); err == nil || err.Error() != "codex queue failed" {
		t.Fatalf("exit err = %v", err)
	}
}

func TestParseCodexSourceAndStatus(t *testing.T) {
	if got := parseCodexSource(map[string]any{"subAgent": true}); got != "subAgent" {
		t.Fatalf("source = %s", got)
	}
	status, flags := parseCodexStatus(map[string]any{"type": "active", "activeFlags": []any{"x", 2}})
	if status != "active" || len(flags) != 1 || flags[0] != "x" {
		t.Fatalf("status = %s flags = %v", status, flags)
	}
	if status, _ := parseCodexStatus(map[string]any{"type": "bogus"}); status != "unknown" {
		t.Fatalf("status = %s", status)
	}
}

func TestCodexThreadFromRawAdmitsOnlyKnownSources(t *testing.T) {
	id := "0191f0aa-dddd-7000-8000-00000000000a"
	if thread := codexThreadFromRaw(map[string]any{"id": id, "source": "exec"}); thread != nil {
		t.Fatal("exec source must be dropped")
	}
	thread := codexThreadFromRaw(map[string]any{"id": id, "source": "appServer", "cwd": "/x"})
	if thread == nil || thread.ThreadID != id || thread.Cwd != "/x" {
		t.Fatalf("thread = %#v", thread)
	}
}

func TestCollectCodexSnapshotQuietWhenDaemonStopped(t *testing.T) {
	t.Parallel()
	fixedNow := func() time.Time { return time.Date(2026, 12, 14, 9, 0, 0, 0, time.UTC) }

	t.Run("enoent", func(t *testing.T) {
		t.Parallel()
		snap, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{
			SocketPath: filepath.Join(t.TempDir(), "missing.sock"),
			Connect:    nil, // exercises production DialCodexRPC
			Now:        fixedNow,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !snap.Ok || snap.Error != "" {
			t.Fatalf("expected Ok:true quiet snapshot, got %+v", snap)
		}
		if snap.Threads == nil || len(snap.Threads) != 0 {
			t.Fatalf("expected non-nil empty Threads, got %#v", snap.Threads)
		}
		if snap.LoadedThreadIDs == nil || len(snap.LoadedThreadIDs) != 0 {
			t.Fatalf("expected non-nil empty LoadedThreadIDs, got %#v", snap.LoadedThreadIDs)
		}
	})

	t.Run("econnrefused", func(t *testing.T) {
		t.Parallel()
		sockPath := filepath.Join(t.TempDir(), "stale.sock")
		ln, err := net.Listen("unix", sockPath)
		if err != nil {
			t.Fatalf("listen unix: %v", err)
		}
		ln.(*net.UnixListener).SetUnlinkOnClose(false)
		_ = ln.Close()

		snap, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{
			SocketPath: sockPath,
			Connect:    nil, // exercises production DialCodexRPC
			Now:        fixedNow,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !snap.Ok || snap.Error != "" {
			t.Fatalf("expected Ok:true quiet snapshot, got %+v", snap)
		}
		if snap.Threads == nil || len(snap.Threads) != 0 {
			t.Fatalf("expected non-nil empty Threads, got %#v", snap.Threads)
		}
		if snap.LoadedThreadIDs == nil || len(snap.LoadedThreadIDs) != 0 {
			t.Fatalf("expected non-nil empty LoadedThreadIDs, got %#v", snap.LoadedThreadIDs)
		}
	})
}

func TestCollectCodexSnapshotFailsOnRealErrorsAndEmptySocketPath(t *testing.T) {
	fixedNow := func() time.Time { return time.Date(2026, 12, 14, 9, 0, 0, 0, time.UTC) }

	t.Run("empty socket path when home resolution fails", func(t *testing.T) {
		t.Setenv("HOME", "")
		connectCalled := false
		snap, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{
			SocketPath: "",
			CodexHome:  "",
			Connect: func(context.Context, string) (CodexRPC, error) {
				connectCalled = true
				return nil, os.ErrNotExist
			},
			Now: fixedNow,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if connectCalled {
			t.Fatal("expected connect not to be called when socketPath is empty")
		}
		if snap.Ok || snap.Error != "codex runtime unavailable" {
			t.Fatalf("expected fail snapshot, got %+v", snap)
		}
	})

	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "permission denied", err: fmt.Errorf("dial unix: %w", syscall.EACCES)},
		{name: "handshake error", err: errors.New("websocket upgrade failed")},
		{name: "deadline exceeded", err: context.DeadlineExceeded},
	} {
		t.Run(tc.name, func(t *testing.T) {
			snap, err := CollectCodexSnapshot(context.Background(), CodexSnapshotOptions{
				SocketPath: "/tmp/codex-broken.sock",
				Connect: func(context.Context, string) (CodexRPC, error) {
					return nil, tc.err
				},
				Now: fixedNow,
			})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if snap.Ok || snap.Error != "codex runtime unavailable" {
				t.Fatalf("expected fail snapshot for %s, got %+v", tc.name, snap)
			}
		})
	}
}
