package workflow

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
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

// OwnerResolver resolves the canonical project owner for a thread cwd.
type OwnerResolver func(ctx context.Context, cwd string) (string, bool)

type CodexSnapshotOptions struct {
	SocketPath string
	CodexHome  string
	Timeout    time.Duration
	Connect    CodexConnector
	OwnerFor   OwnerResolver
	OwnerCache *core.SingleFlightCache[string, string]
	Runner     host.CmdRunner
	Now        func() time.Time
}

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

// CollectCodexSnapshot mirrors the TS read-only collector. Source failures are
// represented in the returned snapshot, never as an error.
func CollectCodexSnapshot(ctx context.Context, opts CodexSnapshotOptions) (*core.CodexSnapshot, error) {
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	ts := core.FormatTS(now())
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = CodexTimeout
	}
	socketPath := opts.SocketPath
	if socketPath == "" {
		socketPath = DefaultCodexSocketPath(opts.CodexHome)
	}
	connect := opts.Connect
	if connect == nil {
		connect = DialCodexRPC
	}
	ownerFor := opts.OwnerFor
	if ownerFor == nil {
		runner := opts.Runner
		if runner == nil {
			runner = host.ExecRunner{}
		}
		ownerFor = defaultOwnerResolver(runner)
	}

	workCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	fail := func() (*core.CodexSnapshot, error) {
		return &core.CodexSnapshot{Ok: false, Ts: ts, Error: "codex runtime unavailable"}, nil
	}
	rpc, err := connect(workCtx, socketPath)
	if err != nil {
		return fail()
	}
	defer func() { _ = rpc.Close() }()

	if _, err := rpc.Call(workCtx, "initialize", map[string]any{
		"clientInfo":   map[string]any{"name": "jax-os", "version": "1"},
		"capabilities": map[string]any{"experimentalApi": true},
	}); err != nil {
		return fail()
	}
	if err := rpc.Notify("initialized", map[string]any{}); err != nil {
		return fail()
	}

	ids := make([]string, 0)
	proofComplete := atomic.Bool{}
	proofComplete.Store(true)
	truncated := atomic.Bool{}
	var cursor any
	for page := 0; page < 16; page++ {
		params := map[string]any{"limit": CodexLoadedLimit, "cursor": cursor}
		raw, err := rpc.Call(workCtx, "thread/loaded/list", params)
		if err != nil {
			return fail()
		}
		var parsed struct {
			Data       []any           `json:"data"`
			NextCursor json.RawMessage `json:"nextCursor"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil || parsed.Data == nil {
			return fail()
		}
		for _, item := range parsed.Data {
			s, ok := item.(string)
			if !ok {
				proofComplete.Store(false)
				continue
			}
			if !core.UUIDRe.MatchString(s) {
				proofComplete.Store(false)
			}
			ids = append(ids, s)
		}
		if len(ids) >= CodexLoadedLimit {
			truncated.Store(true)
			break
		}
		var next string
		if len(parsed.NextCursor) > 0 && string(parsed.NextCursor) != "null" {
			_ = json.Unmarshal(parsed.NextCursor, &next)
		}
		if next == "" {
			break
		}
		if page == 15 {
			truncated.Store(true)
			break
		}
		cursor = next
	}
	unique := dedupeStrings(ids)
	if len(unique) > CodexLoadedLimit {
		unique = unique[:CodexLoadedLimit]
	}

	threads := make([]core.CodexThread, 0, len(unique))
	var threadsMu sync.Mutex
	setTruncated := func() { truncated.Store(true) }
	queue := make(chan string)
	var wg sync.WaitGroup
	workers := CodexReadConcurrency
	if len(unique) < workers {
		workers = len(unique)
	}
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for threadID := range queue {
				raw, err := rpc.Call(workCtx, "thread/read", map[string]any{"threadId": threadID, "includeTurns": false})
				if err != nil {
					setTruncated()
					continue
				}
				threadRaw := raw
				var wrapped struct {
					Thread json.RawMessage `json:"thread"`
				}
				if err := json.Unmarshal(raw, &wrapped); err == nil && len(wrapped.Thread) > 0 {
					threadRaw = wrapped.Thread
				}
				var fields map[string]any
				_ = json.Unmarshal(threadRaw, &fields)
				returnedID, _ := fields["id"].(string)
				if !core.UUIDRe.MatchString(returnedID) || returnedID != threadID {
					proofComplete.Store(false)
				}
				thread := codexThreadFromRaw(fields)
				if thread != nil {
					threadsMu.Lock()
					threads = append(threads, *thread)
					threadsMu.Unlock()
				}
			}
		}()
	}
	for _, id := range unique {
		queue <- id
	}
	close(queue)
	wg.Wait()
	resolveThreadOwners(workCtx, threads, ownerFor, opts.OwnerCache)

	snapshot := &core.CodexSnapshot{Ok: true, Ts: ts, Threads: threads, Truncated: truncated.Load()}
	if proofComplete.Load() && !truncated.Load() {
		snapshot.LoadedThreadIDs = unique
	}
	return snapshot, nil
}

func codexThreadFromRaw(fields map[string]any) *core.CodexThread {
	if fields == nil {
		return nil
	}
	threadID, _ := fields["id"].(string)
	if !core.UUIDRe.MatchString(threadID) {
		return nil
	}
	source := parseCodexSource(fields["source"])
	switch source {
	case "cli", "vscode", "appServer":
	default:
		return nil
	}
	status, flags := parseCodexStatus(fields["status"])
	cwd, _ := fields["cwd"].(string)
	return &core.CodexThread{
		ThreadID:             threadID,
		Cwd:                  cwd,
		Source:               source,
		Status:               status,
		ActiveFlags:          flags,
		CanAcceptDirectInput: fields["canAcceptDirectInput"] == true,
	}
}

func parseCodexSource(raw any) string {
	if s, ok := raw.(string); ok {
		return s
	}
	if obj, ok := raw.(map[string]any); ok {
		if _, ok := obj["subAgent"]; ok {
			return "subAgent"
		}
		if _, ok := obj["custom"]; ok {
			return "custom"
		}
	}
	return "unknown"
}

func parseCodexStatus(raw any) (string, []string) {
	obj, ok := raw.(map[string]any)
	if !ok {
		return "unknown", []string{}
	}
	status, _ := obj["type"].(string)
	switch status {
	case "active":
		flags := []string{}
		if list, ok := obj["activeFlags"].([]any); ok {
			for _, f := range list {
				if s, ok := f.(string); ok {
					flags = append(flags, s)
				}
			}
		}
		return "active", flags
	case "idle", "notLoaded", "systemError":
		return status, []string{}
	}
	return "unknown", []string{}
}

func dedupeStrings(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	out := make([]string, 0, len(values))
	for _, v := range values {
		if _, ok := seen[v]; ok {
			continue
		}
		seen[v] = struct{}{}
		out = append(out, v)
	}
	return out
}

func resolveThreadOwners(ctx context.Context, threads []core.CodexThread, ownerFor OwnerResolver, cache *core.SingleFlightCache[string, string]) {
	cwds := make([]string, 0)
	seen := make(map[string]struct{})
	for _, t := range threads {
		if t.Cwd == "" {
			continue
		}
		if _, ok := seen[t.Cwd]; ok {
			continue
		}
		seen[t.Cwd] = struct{}{}
		cwds = append(cwds, t.Cwd)
	}
	owners := make(map[string]string, len(cwds))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, cwd := range cwds {
		wg.Add(1)
		go func(cwd string) {
			defer wg.Done()
			var value string
			if cache != nil {
				v, err := cache.GetOrCompute(ctx, cwd, func(ctx context.Context) (string, error) {
					owner, _ := ownerFor(ctx, cwd)
					return owner, nil
				})
				if err != nil {
					return
				}
				value = v
			} else {
				owner, _ := ownerFor(ctx, cwd)
				value = owner
			}
			if value == "" {
				return
			}
			mu.Lock()
			owners[cwd] = value
			mu.Unlock()
		}(cwd)
	}
	wg.Wait()
	for i := range threads {
		if owner, ok := owners[threads[i].Cwd]; ok {
			value := owner
			threads[i].Owner = &value
		}
	}
}

func defaultOwnerResolver(runner host.CmdRunner) OwnerResolver {
	return func(ctx context.Context, cwd string) (string, bool) {
		probe := func(args ...string) (string, bool) {
			result, err := runner.Run(ctx, host.Command{
				Name: "git", Args: args, Dir: cwd, Timeout: CodexTimeout, MaxBytes: 1 << 20,
			})
			if err != nil {
				return "", false
			}
			return result.Stdout, true
		}
		raw, ok := probe("rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir")
		if !ok {
			return "", false
		}
		lines := splitNonEmptyLines(raw)
		if len(lines) < 2 {
			return "", false
		}
		gitDir := resolveAgainst(cwd, lines[0])
		commonDir := resolveAgainst(cwd, lines[1])
		if gitDir == commonDir {
			top, ok := probe("rev-parse", "--show-toplevel")
			if !ok || strings.TrimSpace(top) == "" {
				return "", false
			}
			return filepath.Base(resolveAgainst(cwd, strings.TrimSpace(top))), true
		}
		listed, ok := probe("worktree", "list", "--porcelain")
		if !ok {
			return "", false
		}
		for _, line := range splitNonEmptyLines(listed) {
			if strings.HasPrefix(line, "worktree ") {
				p := strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
				if p == "" {
					return "", false
				}
				return filepath.Base(resolveAgainst(cwd, p)), true
			}
		}
		return "", false
	}
}

func resolveAgainst(cwd, path string) string {
	if filepath.IsAbs(path) {
		return filepath.Clean(path)
	}
	return filepath.Join(cwd, path)
}

func splitNonEmptyLines(raw string) []string {
	out := make([]string, 0)
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			out = append(out, line)
		}
	}
	return out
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
	return fmt.Errorf("codex queue failed")
}
