package workflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	AgyEndpointMaxEntries  = 64
	AgyDeliveredMaxEntries = 256
	AgyDeliveredBatchMax   = 16
	AgyEndpointMaxTokenLen = 512
	AgyCallbackMaxLineLen  = 4096
	AgyDeliverTimeout      = 8 * time.Second
)

type agyReasonError struct {
	code string
}

func (e agyReasonError) Error() string { return e.code }

// AgyEndpoint holds one live Antigravity language-server credential in RAM only.
type AgyEndpoint struct {
	Binding      AgyLSBinding
	Token        string
	Generation   uint64
	RegisteredAt time.Time
}

type inFlightDelivery struct {
	done   chan struct{}
	reason string
	err    error
}

// AgyEndpointRegistryOptions configures an AgyEndpointRegistry.
type AgyEndpointRegistryOptions struct {
	Runner          host.CmdRunner
	BindingResolver LSBindingResolver
	ResolveAgy      func() string
	UserHome        string
	PathEnv         string
	DeliverTimeout  time.Duration
	Now             func() time.Time
	Logger          *slog.Logger
}

// AgyEndpointRegistry keeps live Antigravity LS tokens strictly in memory and
// delivers completion callbacks via `agy agentapi send-message`.
type AgyEndpointRegistry struct {
	mu              sync.RWMutex
	entries         map[string]AgyEndpoint
	pendingRegs     map[string]int
	maxCommittedGen map[string]uint64
	nextGen         uint64
	delivered       map[string]time.Time
	inFlight        map[string]*inFlightDelivery
	closing         bool
	wg              sync.WaitGroup
	runner          host.CmdRunner
	bindingResolver LSBindingResolver
	resolveAgy      func() string
	userHome        string
	pathEnv         string
	deliverTimeout  time.Duration
	now             func() time.Time
	logger          *slog.Logger
}

// NewAgyEndpointRegistry builds a registry with production defaults for nil seams.
func NewAgyEndpointRegistry(opts AgyEndpointRegistryOptions) *AgyEndpointRegistry {
	runner := opts.Runner
	if runner == nil {
		runner = host.ExecRunner{}
	}
	resolver := opts.BindingResolver
	if resolver == nil {
		resolver = NewProcLSBindingResolver()
	}
	deliverTimeout := opts.DeliverTimeout
	if deliverTimeout <= 0 {
		deliverTimeout = AgyDeliverTimeout
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	return &AgyEndpointRegistry{
		entries:         make(map[string]AgyEndpoint),
		pendingRegs:     make(map[string]int),
		maxCommittedGen: make(map[string]uint64),
		delivered:       make(map[string]time.Time),
		inFlight:        make(map[string]*inFlightDelivery),
		runner:          runner,
		bindingResolver: resolver,
		resolveAgy:      opts.ResolveAgy,
		userHome:        opts.UserHome,
		pathEnv:         opts.PathEnv,
		deliverTimeout:  deliverTimeout,
		now:             now,
		logger:          logger,
	}
}

func validAgyToken(token string) bool {
	if len(token) == 0 || len(token) > AgyEndpointMaxTokenLen {
		return false
	}
	for i := 0; i < len(token); i++ {
		if token[i] < 0x21 || token[i] > 0x7e {
			return false
		}
	}
	return true
}

func validAgyLine(line string) bool {
	if len(line) == 0 || len(line) > AgyCallbackMaxLineLen {
		return false
	}
	return !strings.ContainsAny(line, "\x00\r\n")
}

// Register validates all fields, assigns a pre-resolution monotonic generation,
// verifies the Linux /proc LS socket binding outside the mutex, and records the
// endpoint unless a newer registration has already committed.
func (r *AgyEndpointRegistry) Register(conversationID, address, token string) error {
	if !core.UUIDRe.MatchString(conversationID) {
		return agyReasonError{"invalid-conversation-id"}
	}
	if _, _, _, _, err := parseLoopbackAddress(address, true); err != nil {
		return agyReasonError{"invalid-address"}
	}
	if !validAgyToken(token) {
		return agyReasonError{"invalid-token"}
	}

	r.mu.Lock()
	r.nextGen++
	gen := r.nextGen
	r.pendingRegs[conversationID]++
	r.mu.Unlock()
	defer func() {
		r.mu.Lock()
		if r.pendingRegs[conversationID] <= 1 {
			delete(r.pendingRegs, conversationID)
			if _, exists := r.entries[conversationID]; !exists {
				delete(r.maxCommittedGen, conversationID)
			}
		} else {
			r.pendingRegs[conversationID]--
		}
		r.mu.Unlock()
	}()

	binding, err := r.bindingResolver.Resolve(address)
	if err != nil {
		return agyReasonError{"invalid-address"}
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.maxCommittedGen[conversationID] > gen {
		return nil
	}
	if cur, exists := r.entries[conversationID]; exists && cur.Generation > gen {
		return nil
	}
	if _, exists := r.entries[conversationID]; !exists && len(r.entries) >= AgyEndpointMaxEntries {
		r.evictOldestEndpointLocked()
	}
	r.entries[conversationID] = AgyEndpoint{
		Binding:      binding,
		Token:        token,
		Generation:   gen,
		RegisteredAt: r.now(),
	}
	r.maxCommittedGen[conversationID] = gen
	return nil
}

// DeliveryStatus reports which of the requested runIDs for conversationID have
// already been delivered or are currently in flight.
func (r *AgyEndpointRegistry) DeliveryStatus(conversationID string, runIDs []string) ([]string, []string, error) {
	if !core.UUIDRe.MatchString(conversationID) {
		return nil, nil, agyReasonError{"invalid-conversation-id"}
	}
	if len(runIDs) == 0 || len(runIDs) > AgyDeliveredBatchMax {
		return nil, nil, agyReasonError{"invalid-payload"}
	}
	seen := make(map[string]struct{}, len(runIDs))
	unique := make([]string, 0, len(runIDs))
	for _, id := range runIDs {
		if !core.RunIDRe.MatchString(id) {
			return nil, nil, agyReasonError{"invalid-run-id"}
		}
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		unique = append(unique, id)
	}

	delivered := make([]string, 0)
	inFlight := make([]string, 0)
	r.mu.RLock()
	for _, id := range unique {
		key := conversationID + ":" + id
		if _, ok := r.delivered[key]; ok {
			delivered = append(delivered, id)
		}
		if _, ok := r.inFlight[key]; ok {
			inFlight = append(inFlight, id)
		}
	}
	r.mu.RUnlock()
	return delivered, inFlight, nil
}

// Shutdown rejects all new Deliver calls with "shutting-down" and waits for
// active detached deliveries to complete within ctx.
func (r *AgyEndpointRegistry) Shutdown(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	r.mu.Lock()
	r.closing = true
	r.mu.Unlock()

	done := make(chan struct{})
	go func() {
		r.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Deliver sends one completion line directly to conversationID's verified LS
// with singleflight deduplication and strict sendMessage receipt validation.
func (r *AgyEndpointRegistry) Deliver(ctx context.Context, conversationID, runID, line string) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if !core.UUIDRe.MatchString(conversationID) {
		return "invalid-conversation-id", agyReasonError{"invalid-conversation-id"}
	}
	if !core.RunIDRe.MatchString(runID) {
		return "invalid-run-id", agyReasonError{"invalid-run-id"}
	}
	if !validAgyLine(line) {
		return "invalid-line", agyReasonError{"invalid-line"}
	}

	key := conversationID + ":" + runID
	var flight *inFlightDelivery

	r.mu.Lock()
	if r.closing {
		r.mu.Unlock()
		return "shutting-down", agyReasonError{"shutting-down"}
	}
	if _, ok := r.delivered[key]; ok {
		r.mu.Unlock()
		return "", nil
	}
	if existing, ok := r.inFlight[key]; ok {
		flight = existing
		r.mu.Unlock()
	} else {
		if err := ctx.Err(); err != nil {
			r.mu.Unlock()
			return classifyContextErr(err), err
		}
		ep, ok := r.entries[conversationID]
		if !ok {
			r.mu.Unlock()
			return "no-endpoint", agyReasonError{"no-endpoint"}
		}
		flight = &inFlightDelivery{done: make(chan struct{})}
		r.inFlight[key] = flight
		r.wg.Add(1)
		r.mu.Unlock()
		go r.runDelivery(ctx, conversationID, runID, key, line, ep, flight)
	}

	select {
	case <-flight.done:
		return flight.reason, flight.err
	case <-ctx.Done():
		return classifyContextErr(ctx.Err()), ctx.Err()
	}
}

func classifyContextErr(err error) string {
	if errors.Is(err, context.DeadlineExceeded) {
		return "send-timeout"
	}
	return "send-failed"
}

func (r *AgyEndpointRegistry) runDelivery(parentCtx context.Context, conversationID, runID, key, line string, ep AgyEndpoint, flight *inFlightDelivery) {
	defer r.wg.Done()
	finished := false
	finish := func(reason string, err error) {
		if finished {
			return
		}
		finished = true
		r.mu.Lock()
		if err == nil {
			r.recordDeliveredLocked(key)
		}
		flight.reason = reason
		flight.err = err
		delete(r.inFlight, key)
		close(flight.done)
		r.mu.Unlock()
	}
	defer func() {
		if rec := recover(); rec != nil {
			r.evictIfMatching(conversationID, ep.Generation)
			finish("send-failed", agyReasonError{"send-failed"})
		}
	}()

	deliverCtx, cancel := context.WithTimeout(context.WithoutCancel(parentCtx), r.deliverTimeout)
	defer cancel()

	// Mandatory pre-credential LS binding verification before spawning agy.
	if err := r.bindingResolver.Verify(ep.Binding); err != nil {
		r.evictIfMatching(conversationID, ep.Generation)
		finish("ls-binding-lost", agyReasonError{"ls-binding-lost"})
		return
	}

	agyExe := ""
	if r.resolveAgy != nil {
		agyExe = r.resolveAgy()
	}
	if agyExe == "" || !filepath.IsAbs(agyExe) || filepath.Base(agyExe) != "agy" {
		finish("agy-not-found", agyReasonError{"agy-not-found"})
		return
	}

	res, err := r.runner.Run(deliverCtx, host.Command{
		Name:       agyExe,
		Args:       []string{"agentapi", "send-message", "--title=Jaxflow callback", conversationID, line},
		Timeout:    r.deliverTimeout,
		MaxBytes:   1 << 20,
		ReplaceEnv: true,
		Env: []string{
			"HOME=" + r.userHome,
			"PATH=" + r.pathEnv,
			"ANTIGRAVITY_LS_ADDRESS=" + ep.Binding.Address,
			"ANTIGRAVITY_CSRF_TOKEN=" + ep.Token,
		},
	})

	switch {
	case errors.Is(err, host.ErrTimeout) || errors.Is(deliverCtx.Err(), context.DeadlineExceeded):
		r.evictIfMatching(conversationID, ep.Generation)
		finish("send-timeout", agyReasonError{"send-timeout"})
		return
	case errors.Is(err, host.ErrOutputCapExceeded):
		r.evictIfMatching(conversationID, ep.Generation)
		finish("send-failed", agyReasonError{"send-failed"})
		return
	case err != nil || res.ExitCode != 0:
		r.evictIfMatching(conversationID, ep.Generation)
		if hasNonEmptyJSONErrorString(res.Stdout) {
			finish("send-rpc-error", agyReasonError{"send-rpc-error"})
			return
		}
		finish("send-failed", agyReasonError{"send-failed"})
		return
	}

	if reason := validateSendMessageReceipt(res.Stdout, conversationID); reason != "" {
		r.evictIfMatching(conversationID, ep.Generation)
		finish(reason, agyReasonError{reason})
		return
	}

	finish("", nil)
	r.logger.Info("agy callback delivered", "conversation_id", conversationID, "run_id", runID)
}

const maxStrictJSONDepth = 32

// decodeStrictJSONObjectNoDup decodes a single top-level JSON object up to
// maxBytes, preserving exact case-sensitive keys and rejecting duplicate keys
// at any object depth as well as trailing tokens.
func decodeStrictJSONObjectNoDup(r io.Reader, maxBytes int64) (map[string]any, error) {
	raw, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > maxBytes {
		return nil, errors.New("payload exceeds size limit")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, errors.New("expected JSON object")
	}
	obj, err := parseJSONObjectNoDup(dec, 0)
	if err != nil {
		return nil, err
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("trailing data")
	}
	return obj, nil
}

func parseJSONObjectNoDup(dec *json.Decoder, depth int) (map[string]any, error) {
	if depth > maxStrictJSONDepth {
		return nil, errors.New("json nesting too deep")
	}
	out := map[string]any{}
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := keyTok.(string)
		if !ok {
			return nil, errors.New("expected string key")
		}
		if _, dup := out[key]; dup {
			return nil, fmt.Errorf("duplicate key %q", key)
		}
		val, err := parseJSONValueNoDup(dec, depth+1)
		if err != nil {
			return nil, err
		}
		out[key] = val
	}
	endTok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if delim, ok := endTok.(json.Delim); !ok || delim != '}' {
		return nil, errors.New("expected closing brace")
	}
	return out, nil
}

func parseJSONValueNoDup(dec *json.Decoder, depth int) (any, error) {
	if depth > maxStrictJSONDepth {
		return nil, errors.New("json nesting too deep")
	}
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	delim, ok := tok.(json.Delim)
	if !ok {
		return tok, nil
	}
	switch delim {
	case '{':
		return parseJSONObjectNoDup(dec, depth)
	case '[':
		arr := []any{}
		for dec.More() {
			elem, err := parseJSONValueNoDup(dec, depth+1)
			if err != nil {
				return nil, err
			}
			arr = append(arr, elem)
		}
		endTok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		if endDelim, ok := endTok.(json.Delim); !ok || endDelim != ']' {
			return nil, errors.New("expected closing bracket")
		}
		return arr, nil
	default:
		return nil, errors.New("unexpected delimiter")
	}
}

func hasNonEmptyJSONErrorString(stdout string) bool {
	parsed, err := decodeStrictJSONObjectNoDup(strings.NewReader(stdout), 1<<20)
	if err != nil {
		return false
	}
	errStr, ok := parsed["error"].(string)
	return ok && strings.TrimSpace(errStr) != ""
}

func validateSendMessageReceipt(stdout, conversationID string) string {
	parsed, err := decodeStrictJSONObjectNoDup(strings.NewReader(stdout), 1<<20)
	if err != nil {
		return "send-invalid-response"
	}
	if errVal, hasErr := parsed["error"]; hasErr {
		if errStr, ok := errVal.(string); ok && strings.TrimSpace(errStr) != "" {
			return "send-rpc-error"
		}
		return "send-invalid-response"
	}
	respObj, ok := parsed["response"].(map[string]any)
	if !ok || respObj == nil {
		return "send-invalid-response"
	}
	sendMsg, ok := respObj["sendMessage"].(map[string]any)
	if !ok || sendMsg == nil {
		return "send-invalid-response"
	}
	recipient, ok := sendMsg["recipientId"].(string)
	if !ok || recipient != conversationID {
		return "send-invalid-response"
	}
	return ""
}

func (r *AgyEndpointRegistry) evictIfMatching(conversationID string, expectedGen uint64) {
	r.mu.Lock()
	if cur, ok := r.entries[conversationID]; ok && cur.Generation == expectedGen {
		delete(r.entries, conversationID)
		if r.pendingRegs[conversationID] == 0 {
			delete(r.maxCommittedGen, conversationID)
		}
	}
	r.mu.Unlock()
}

func (r *AgyEndpointRegistry) evictOldestEndpointLocked() {
	var oldestKey string
	var oldestTime time.Time
	first := true
	for k, v := range r.entries {
		if first || v.RegisteredAt.Before(oldestTime) || (v.RegisteredAt.Equal(oldestTime) && k < oldestKey) {
			oldestKey = k
			oldestTime = v.RegisteredAt
			first = false
		}
	}
	if !first {
		delete(r.entries, oldestKey)
		if r.pendingRegs[oldestKey] == 0 {
			delete(r.maxCommittedGen, oldestKey)
		}
	}
}

func (r *AgyEndpointRegistry) recordDeliveredLocked(key string) {
	if _, exists := r.delivered[key]; !exists && len(r.delivered) >= AgyDeliveredMaxEntries {
		var oldestKey string
		var oldestTime time.Time
		first := true
		for k, ts := range r.delivered {
			if first || ts.Before(oldestTime) || (ts.Equal(oldestTime) && k < oldestKey) {
				oldestKey = k
				oldestTime = ts
				first = false
			}
		}
		if !first {
			delete(r.delivered, oldestKey)
		}
	}
	r.delivered[key] = r.now()
}
