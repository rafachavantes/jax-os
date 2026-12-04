package workflow

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	CodexSocketDir       = "app-server-control"
	CodexSocketFile      = "app-server-control.sock"
	CodexTimeout         = 5 * time.Second
	CodexLoadedLimit     = 100
	CodexReadConcurrency = 4
	CodexQueueTimeout    = 10 * time.Second
)

// DefaultCodexSocketPath returns $CODEX_HOME/app-server-control/app-server-control.sock.
func DefaultCodexSocketPath(codexHome string) string {
	if codexHome == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		codexHome = filepath.Join(home, ".codex")
	}
	return filepath.Join(codexHome, CodexSocketDir, CodexSocketFile)
}

// CodexRPC is the narrow JSON-RPC surface the collector needs.
type CodexRPC interface {
	Call(ctx context.Context, method string, params map[string]any) (json.RawMessage, error)
	Notify(method string, params map[string]any) error
	Close() error
}

// CodexConnector dials one RPC session over the Unix socket.
type CodexConnector func(ctx context.Context, socketPath string) (CodexRPC, error)

// DialCodexRPC performs the RFC 6455 upgrade over a Unix socket.
func DialCodexRPC(ctx context.Context, socketPath string) (CodexRPC, error) {
	dialer := net.Dialer{}
	conn, err := dialer.DialContext(ctx, "unix", socketPath)
	if err != nil {
		return nil, err
	}
	if deadline, ok := ctx.Deadline(); ok {
		_ = conn.SetDeadline(deadline)
	}
	frameConn, err := upgradeWS(conn, bufio.NewReader(conn))
	if err != nil {
		_ = conn.Close()
		return nil, err
	}
	rpc := &wsCodexRPC{ws: frameConn, pending: make(map[int64]chan rpcReply)}
	go rpc.readLoop()
	return rpc, nil
}

type rpcReply struct {
	result json.RawMessage
	err    error
}

type wsCodexRPC struct {
	ws      *wsFrameConn
	mu      sync.Mutex
	pending map[int64]chan rpcReply
	nextID  int64
	once    sync.Once
	readErr error
}

type rpcEnvelope struct {
	ID     json.RawMessage `json:"id"`
	Result json.RawMessage `json:"result"`
	Error  json.RawMessage `json:"error"`
}

func (r *wsCodexRPC) readLoop() {
	defer r.failAll(errWSClosed)
	for {
		message, err := r.ws.readMessage()
		if err != nil {
			r.failAll(err)
			return
		}
		var env rpcEnvelope
		if err := json.Unmarshal(message, &env); err != nil {
			continue
		}
		if len(env.ID) == 0 || string(env.ID) == "null" {
			continue
		}
		var id int64
		if err := json.Unmarshal(env.ID, &id); err != nil {
			continue
		}
		r.mu.Lock()
		ch, ok := r.pending[id]
		delete(r.pending, id)
		r.mu.Unlock()
		if !ok {
			continue
		}
		if len(env.Error) > 0 && string(env.Error) != "null" {
			ch <- rpcReply{err: errors.New("codex rpc failed")}
			continue
		}
		ch <- rpcReply{result: env.Result}
	}
}

func (r *wsCodexRPC) failAll(err error) {
	r.mu.Lock()
	if r.readErr == nil {
		r.readErr = err
	}
	pending := r.pending
	r.pending = make(map[int64]chan rpcReply)
	r.mu.Unlock()
	for _, ch := range pending {
		ch <- rpcReply{err: err}
	}
}

func (r *wsCodexRPC) Call(ctx context.Context, method string, params map[string]any) (json.RawMessage, error) {
	r.mu.Lock()
	if r.readErr != nil {
		err := r.readErr
		r.mu.Unlock()
		return nil, err
	}
	r.nextID++
	id := r.nextID
	ch := make(chan rpcReply, 1)
	r.pending[id] = ch
	r.mu.Unlock()

	payload, err := json.Marshal(map[string]any{"method": method, "id": id, "params": params})
	if err != nil {
		r.mu.Lock()
		delete(r.pending, id)
		r.mu.Unlock()
		return nil, err
	}
	if err := r.ws.sendText(payload); err != nil {
		r.mu.Lock()
		delete(r.pending, id)
		r.mu.Unlock()
		return nil, err
	}
	select {
	case <-ctx.Done():
		r.mu.Lock()
		delete(r.pending, id)
		r.mu.Unlock()
		return nil, ctx.Err()
	case reply := <-ch:
		return reply.result, reply.err
	}
}

func (r *wsCodexRPC) Notify(method string, params map[string]any) error {
	payload, err := json.Marshal(map[string]any{"method": method, "params": params})
	if err != nil {
		return err
	}
	return r.ws.sendText(payload)
}

func (r *wsCodexRPC) Close() error {
	r.once.Do(func() { _ = r.ws.Close() })
	return nil
}

// CodexQueueMessage runs `codex queue --thread <id> --message <text>`.
func CodexQueueMessage(ctx context.Context, runner host.CmdRunner, threadID, text string) error {
	if runner == nil {
		runner = host.ExecRunner{}
	}
	_, err := runner.Run(ctx, host.Command{
		Name:     "codex",
		Args:     []string{"queue", "--thread", threadID, "--message", text},
		Timeout:  CodexQueueTimeout,
		MaxBytes: 1 << 20,
	})
	if err == nil {
		return nil
	}
	if errors.Is(err, host.ErrTimeout) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return errors.New("codex queue timeout")
	}
	var execErr *exec.Error
	if errors.As(err, &execErr) || errors.Is(err, exec.ErrNotFound) || errors.Is(err, os.ErrNotExist) {
		return errors.New("codex queue cli missing")
	}
	return errors.New("codex queue failed")
}
