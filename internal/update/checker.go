package update

import (
	"context"
	"encoding/json"
	"net/http"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// UpdateStatus is the read-only status enum exposed by the HTTP API.
type UpdateStatus string

const (
	StatusUpToDate        UpdateStatus = "up_to_date"
	StatusUpdateAvailable UpdateStatus = "update_available"
	StatusLocalOnly       UpdateStatus = "local_only"
	StatusDev             UpdateStatus = "dev"
	StatusNotInstalled    UpdateStatus = "not_installed"
	StatusUnavailable     UpdateStatus = "unavailable"
)

// UpdateItem is one monitored CLI (jaxos or an enabled agent).
type UpdateItem struct {
	ID             string       `json:"id"`
	Label          string       `json:"label"`
	CurrentVersion *string      `json:"currentVersion"`
	LatestVersion  *string      `json:"latestVersion"`
	Status         UpdateStatus `json:"status"`
	MajorUpdate    bool         `json:"majorUpdate"`
	UpdateCommand  string       `json:"updateCommand"`
	ReleaseURL     *string      `json:"releaseUrl"`
	Error          *string      `json:"error"`
}

// UpdateSnapshot is one cached check result.
type UpdateSnapshot struct {
	CheckedAt        string       `json:"checkedAt"`
	Throttled        bool         `json:"throttled"`
	UpdatesAvailable int          `json:"updatesAvailable"`
	Jaxos            UpdateItem   `json:"jaxos"`
	Agents           []UpdateItem `json:"agents"`
}

// CheckerOptions injects every dependency so the checker is network/OS free in
// tests.
type CheckerOptions struct {
	JaxosVersion       string
	ReadSettings       func() (core.GeneralSettings, error)
	ResolveTool        func(string) string
	EvalSymlinks       func(string) (string, error)
	RunVersion         func(ctx context.Context, path string) (string, error)
	GitHubClient       *http.Client
	NPMClient          *http.Client
	JaxosReleaseURL    string
	OpencodeReleaseURL string
	ClaudeNPMURL       string
	CodexNPMURL        string
	Now                func() time.Time
	CacheTTL           time.Duration
	Cooldown           time.Duration
	ProbeTimeout       time.Duration
	FlightTimeout      time.Duration
}

type cacheEntry struct {
	snapshot      UpdateSnapshot
	checkedAt     time.Time
	cooldownAt    time.Time
	cooldownEpoch uint64
}

type flight struct {
	done     chan struct{}
	snapshot *UpdateSnapshot
	epoch    uint64
}

// Checker keeps a per-enabled-agent-mask snapshot cache with in-flight join
// and a forced-refresh cooldown.
type Checker struct {
	opts CheckerOptions

	mu            sync.Mutex
	cache         map[uint8]*cacheEntry
	inflight      map[uint8]*flight
	activeMask    uint8
	hasActiveMask bool
	maskEpoch     uint64
}

// NewChecker applies production defaults for nil dependencies.
func NewChecker(opts CheckerOptions) *Checker {
	if opts.ReadSettings == nil {
		opts.ReadSettings = func() (core.GeneralSettings, error) { return core.DefaultSettings(""), nil }
	}
	if opts.ResolveTool == nil {
		opts.ResolveTool = func(string) string { return "" }
	}
	if opts.EvalSymlinks == nil {
		opts.EvalSymlinks = filepath.EvalSymlinks
	}
	if opts.RunVersion == nil {
		opts.RunVersion = func(ctx context.Context, path string) (string, error) {
			cmd := exec.CommandContext(ctx, path, "--version")
			cmd.WaitDelay = 500 * time.Millisecond
			out, err := cmd.CombinedOutput()
			return string(out), err
		}
	}
	if opts.GitHubClient == nil {
		opts.GitHubClient = NewSafeHTTPClient(4*time.Second, Policy(true, GitHubMetaHosts), nil)
	}
	if opts.NPMClient == nil {
		opts.NPMClient = NewSafeHTTPClient(4*time.Second, Policy(true, NPMHosts), nil)
	}
	if opts.JaxosReleaseURL == "" {
		opts.JaxosReleaseURL = "https://api.github.com/repos/rafachavantes/jax-os/releases/latest"
	}
	if opts.OpencodeReleaseURL == "" {
		opts.OpencodeReleaseURL = "https://api.github.com/repos/anomalyco/opencode/releases/latest"
	}
	if opts.ClaudeNPMURL == "" {
		opts.ClaudeNPMURL = "https://registry.npmjs.org/@anthropic-ai/claude-code/latest"
	}
	if opts.CodexNPMURL == "" {
		opts.CodexNPMURL = "https://registry.npmjs.org/@openai/codex/latest"
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	if opts.CacheTTL == 0 {
		opts.CacheTTL = 6 * time.Hour
	}
	if opts.Cooldown == 0 {
		opts.Cooldown = 30 * time.Second
	}
	if opts.ProbeTimeout == 0 {
		opts.ProbeTimeout = 4 * time.Second
	}
	if opts.FlightTimeout == 0 {
		opts.FlightTimeout = 6 * time.Second
	}
	return &Checker{
		opts:     opts,
		cache:    make(map[uint8]*cacheEntry),
		inflight: make(map[uint8]*flight),
	}
}

func agentMask(agents core.AgentIntegrations) uint8 {
	var mask uint8
	if agents.Claude {
		mask |= 1
	}
	if agents.Codex {
		mask |= 2
	}
	if agents.Opencode {
		mask |= 4
	}
	if agents.Agy {
		mask |= 8
	}
	return mask
}

// observeMaskLocked tracks enabled-agent transitions and bumps the epoch on
// every change, so stale flights and cooldowns never leak across masks.
func (c *Checker) observeMaskLocked(mask uint8) {
	if !c.hasActiveMask {
		c.hasActiveMask = true
		c.activeMask = mask
		c.maskEpoch = 1
		return
	}
	if c.activeMask != mask {
		c.maskEpoch++
		c.activeMask = mask
	}
}

func (c *Checker) freshLocked(mask uint8, now time.Time) *UpdateSnapshot {
	entry := c.cache[mask]
	if entry == nil {
		return nil
	}
	if now.Sub(entry.checkedAt) > c.opts.CacheTTL {
		return nil
	}
	copied := entry.snapshot
	copied.Throttled = false
	return &copied
}

func (c *Checker) enabledMask() (uint8, error) {
	settings, err := c.opts.ReadSettings()
	if err != nil {
		return 0, err
	}
	return agentMask(settings.Integrations.Agents), nil
}

// Get returns a fresh cached snapshot or one deduplicated refresh.
func (c *Checker) Get(ctx context.Context) (*UpdateSnapshot, error) {
	mask, err := c.enabledMask()
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	c.observeMaskLocked(mask)
	if snap := c.freshLocked(mask, c.opts.Now()); snap != nil {
		c.mu.Unlock()
		return snap, nil
	}
	f := c.inflight[mask]
	if f == nil || f.epoch != c.maskEpoch {
		f = c.startFlightLocked(mask)
	}
	c.mu.Unlock()
	select {
	case <-f.done:
		return f.snapshot, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// GetCached is the cache-only read used by `?cached=1` and `jaxflow doctor`:
// it never starts probes or flights, even across a mask transition.
func (c *Checker) GetCached(_ context.Context) (*UpdateSnapshot, error) {
	mask, err := c.enabledMask()
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	c.observeMaskLocked(mask)
	snap := c.freshLocked(mask, c.opts.Now())
	c.mu.Unlock()
	return snap, nil
}

// ForceCheck refreshes the snapshot unless a matching flight is in flight or a
// current-epoch cooldown still applies (throttled shallow copy).
func (c *Checker) ForceCheck(ctx context.Context) (*UpdateSnapshot, error) {
	mask, err := c.enabledMask()
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	c.observeMaskLocked(mask)
	if f := c.inflight[mask]; f != nil && f.epoch == c.maskEpoch {
		c.mu.Unlock()
		return c.wait(ctx, f)
	}
	now := c.opts.Now()
	if entry := c.cache[mask]; entry != nil && entry.cooldownEpoch == c.maskEpoch &&
		!entry.cooldownAt.IsZero() && now.Sub(entry.cooldownAt) < c.opts.Cooldown {
		copied := entry.snapshot
		copied.Throttled = true
		c.mu.Unlock()
		return &copied, nil
	}
	f := c.startFlightLocked(mask)
	c.mu.Unlock()
	return c.wait(ctx, f)
}

func (c *Checker) wait(ctx context.Context, f *flight) (*UpdateSnapshot, error) {
	select {
	case <-f.done:
		return f.snapshot, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// startFlightLocked launches a detached refresh; callers hold c.mu.
func (c *Checker) startFlightLocked(mask uint8) *flight {
	f := &flight{done: make(chan struct{}), epoch: c.maskEpoch}
	c.inflight[mask] = f
	go c.runFlight(mask, f)
	return f
}

func (c *Checker) runFlight(mask uint8, f *flight) {
	ctx, cancel := context.WithTimeout(context.Background(), c.opts.FlightTimeout)
	defer cancel()
	snapshot := c.probe(ctx, mask)
	c.mu.Lock()
	if c.inflight[mask] == f {
		delete(c.inflight, mask)
	}
	if f.epoch == c.maskEpoch {
		now := c.opts.Now()
		c.cache[mask] = &cacheEntry{
			snapshot:      *snapshot,
			checkedAt:     now,
			cooldownAt:    now,
			cooldownEpoch: f.epoch,
		}
	}
	f.snapshot = snapshot
	c.mu.Unlock()
	close(f.done)
}

type agentSpec struct {
	id     string
	label  string
	binary string
	field  string
	github bool
	bit    uint8
}

var agentSpecs = []agentSpec{
	{id: "claude", label: "Claude Code", binary: "claude", field: "version", bit: 1},
	{id: "codex", label: "Codex", binary: "codex", field: "version", bit: 2},
	{id: "opencode", label: "OpenCode", binary: "opencode", field: "tag_name", github: true, bit: 4},
	{id: "agy", label: "Antigravity", binary: "agy", bit: 8},
}

func npmPkg(id string) string {
	switch id {
	case "claude":
		return "@anthropic-ai/claude-code"
	case "codex":
		return "@openai/codex"
	case "opencode":
		return "opencode-ai"
	default:
		return ""
	}
}

func containsAnyPath(a, b string, needles ...string) bool {
	for _, needle := range needles {
		if strings.Contains(a, needle) || strings.Contains(b, needle) {
			return true
		}
	}
	return false
}

func detectUpdateCommand(id, toolPath string, evalSymlinks func(string) (string, error)) string {
	switch id {
	case "jaxos":
		return "jaxos update"
	case "agy":
		return "agy update"
	}
	pkg := npmPkg(id)
	if pkg == "" {
		return ""
	}
	real := toolPath
	if toolPath != "" && evalSymlinks != nil {
		if resolved, err := evalSymlinks(toolPath); err == nil && resolved != "" {
			real = resolved
		}
	}
	realSlash := filepath.ToSlash(real)
	origSlash := filepath.ToSlash(toolPath)
	switch {
	case containsAnyPath(realSlash, origSlash, "/Cellar/", "/homebrew/", "/linuxbrew/", "/.linuxbrew/"):
		switch id {
		case "claude":
			if containsAnyPath(realSlash, origSlash, "/Cellar/") {
				return "brew upgrade claude-code"
			}
			return "brew upgrade --cask claude-code"
		case "codex":
			return "brew upgrade codex"
		case "opencode":
			return "brew upgrade opencode"
		}
	case containsAnyPath(realSlash, origSlash, "/.pnpm", "/pnpm/"):
		return "pnpm add -g " + pkg
	case containsAnyPath(realSlash, origSlash, "/.bun/"):
		return "bun add -g " + pkg
	case containsAnyPath(realSlash, origSlash, "/node_modules/", "/.nvm/", "/.volta/", "/volta/"):
		return "npm i -g " + pkg
	}
	switch id {
	case "claude":
		return "claude update"
	case "codex":
		return "codex update"
	case "opencode":
		return "opencode upgrade"
	}
	return ""
}

func ptrString(value string) *string { return &value }

func (c *Checker) probe(parent context.Context, mask uint8) *UpdateSnapshot {
	checkedAt := c.opts.Now().UTC().Format(time.RFC3339)
	enabled := make([]agentSpec, 0, len(agentSpecs))
	for _, spec := range agentSpecs {
		if mask&spec.bit != 0 {
			enabled = append(enabled, spec)
		}
	}
	agents := make([]UpdateItem, len(enabled))
	var wg sync.WaitGroup
	var jaxos UpdateItem
	wg.Add(1)
	go func() {
		defer wg.Done()
		jaxos = c.probeJaxos(parent)
	}()
	for i, spec := range enabled {
		wg.Add(1)
		go func(i int, spec agentSpec) {
			defer wg.Done()
			agents[i] = c.probeAgent(parent, spec)
		}(i, spec)
	}
	wg.Wait()
	available := 0
	if jaxos.Status == StatusUpdateAvailable && !jaxos.MajorUpdate {
		available++
	}
	for _, item := range agents {
		if item.Status == StatusUpdateAvailable && !item.MajorUpdate {
			available++
		}
	}
	return &UpdateSnapshot{
		CheckedAt:        checkedAt,
		Throttled:        false,
		UpdatesAvailable: available,
		Jaxos:            jaxos,
		Agents:           agents,
	}
}

func (c *Checker) probeJaxos(parent context.Context) UpdateItem {
	item := UpdateItem{ID: "jaxos", Label: "Jax OS", UpdateCommand: detectUpdateCommand("jaxos", "", c.opts.EvalSymlinks)}
	current, parsed := ParseSemVer(c.opts.JaxosVersion)
	dev := !parsed || c.opts.JaxosVersion == "dev"
	if dev {
		item.CurrentVersion = ptrString("dev")
	} else {
		item.CurrentVersion = ptrString(current.Normalized())
	}

	ctx, cancel := context.WithTimeout(parent, c.opts.ProbeTimeout)
	defer cancel()
	meta, serr := c.fetchJSON(ctx, c.opts.GitHubClient, c.opts.JaxosReleaseURL, "application/vnd.github+json")
	if serr != nil {
		return jaxosFailure(item, dev, serr)
	}
	tag, _ := meta["tag_name"].(string)
	latest, ok := ParseSemVer(tag)
	if !ok || !IsValidReleaseTag(tag) {
		return jaxosFailure(item, dev, &SafeError{Code: "invalid-response"})
	}
	latestVersion := latest.Normalized()
	item.LatestVersion = &latestVersion
	releaseURL := "https://github.com/rafachavantes/jax-os/releases/tag/" + tag
	item.ReleaseURL = &releaseURL
	if dev {
		item.Status = StatusDev
		return item
	}
	if CompareSemVer(current, latest) >= 0 {
		item.Status = StatusUpToDate
	} else {
		item.Status = StatusUpdateAvailable
		item.MajorUpdate = compareNumeric(latest.Major, current.Major) > 0
	}
	return item
}

func jaxosFailure(item UpdateItem, dev bool, serr *SafeError) UpdateItem {
	if dev {
		item.Status = StatusDev
	} else {
		item.Status = StatusUnavailable
	}
	item.Error = ptrString(serr.Diagnostic())
	return item
}

func (c *Checker) probeAgent(parent context.Context, spec agentSpec) UpdateItem {
	path := c.opts.ResolveTool(spec.binary)
	item := UpdateItem{
		ID:            spec.id,
		Label:         spec.label,
		UpdateCommand: detectUpdateCommand(spec.id, path, c.opts.EvalSymlinks),
	}
	if path == "" {
		item.Status = StatusNotInstalled
		return item
	}
	ctx, cancel := context.WithTimeout(parent, c.opts.ProbeTimeout)
	defer cancel()
	output, err := c.opts.RunVersion(ctx, path)
	if err != nil {
		item.Status = StatusUnavailable
		item.Error = ptrString("version-probe-failed")
		return item
	}
	installed, ok := ExtractCLIVersion(output)
	if !ok {
		item.Status = StatusUnavailable
		item.Error = ptrString("version-probe-failed")
		return item
	}
	currentVersion := installed.Normalized()
	item.CurrentVersion = &currentVersion
	if spec.id == "agy" {
		item.Status = StatusLocalOnly
		return item
	}
	latest, serr := c.fetchAgentLatest(ctx, spec)
	if serr != nil {
		item.Status = StatusUnavailable
		item.Error = ptrString(serr.Diagnostic())
		return item
	}
	latestVersion := latest.Normalized()
	item.LatestVersion = &latestVersion
	if CompareSemVer(installed, latest) >= 0 {
		item.Status = StatusUpToDate
	} else {
		item.Status = StatusUpdateAvailable
		item.MajorUpdate = compareNumeric(latest.Major, installed.Major) > 0
	}
	return item
}

func (c *Checker) fetchAgentLatest(ctx context.Context, spec agentSpec) (SemVer, *SafeError) {
	var (
		client *http.Client
		rawURL string
		accept string
	)
	switch spec.id {
	case "claude":
		client, rawURL = c.opts.NPMClient, c.opts.ClaudeNPMURL
	case "codex":
		client, rawURL = c.opts.NPMClient, c.opts.CodexNPMURL
	case "opencode":
		client, rawURL = c.opts.GitHubClient, c.opts.OpencodeReleaseURL
		accept = "application/vnd.github+json"
	default:
		return SemVer{}, &SafeError{Code: "invalid-response"}
	}
	meta, serr := c.fetchJSON(ctx, client, rawURL, accept)
	if serr != nil {
		return SemVer{}, serr
	}
	raw, _ := meta[spec.field].(string)
	latest, ok := ParseSemVer(raw)
	if !ok {
		return SemVer{}, &SafeError{Code: "invalid-response"}
	}
	return latest, nil
}

func (c *Checker) fetchJSON(ctx context.Context, client *http.Client, rawURL, accept string) (map[string]any, *SafeError) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, &SafeError{Code: "request-failed"}
	}
	req.Header.Set("User-Agent", "jaxos/"+c.opts.JaxosVersion)
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	body, status, serr := DoSafe(client, req, 1<<20)
	if serr != nil {
		return nil, serr
	}
	if status < 200 || status > 299 {
		return nil, &SafeError{Code: "http-status", HTTPStatus: status}
	}
	var decoded map[string]any
	if err := json.Unmarshal(body, &decoded); err != nil {
		return nil, &SafeError{Code: "invalid-response"}
	}
	return decoded, nil
}
