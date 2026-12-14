package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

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
	if socketPath == "" {
		return fail()
	}
	rpc, err := connect(workCtx, socketPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ECONNREFUSED) {
			return &core.CodexSnapshot{
				Ok:              true,
				Ts:              ts,
				Threads:         []core.CodexThread{},
				LoadedThreadIDs: []string{},
			}, nil
		}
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
