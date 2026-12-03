package host

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/url"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// ComponentID is the fixed component order identifier.
type ComponentID string

const (
	ComponentDatabase   ComponentID = "database"
	ComponentProjects   ComponentID = "projects"
	ComponentTmux       ComponentID = "tmux"
	ComponentTtyd       ComponentID = "ttyd"
	ComponentGithub     ComponentID = "github"
	ComponentLinear     ComponentID = "linear"
	ComponentClaude     ComponentID = "claude"
	ComponentCodex      ComponentID = "codex"
	ComponentOpencode   ComponentID = "opencode"
	ComponentAgy        ComponentID = "agy"
	ComponentMetrics    ComponentID = "metrics"
	ComponentHostProbes ComponentID = "host-probes"
	ComponentEnvFile    ComponentID = "env-file"
)

// ComponentState is the diagnostics state.
type ComponentState string

const (
	StateHealthy            ComponentState = "healthy"
	StateNeedsConfiguration ComponentState = "needs-configuration"
	StateFailed             ComponentState = "failed"
	StateDisabledDefault    ComponentState = "disabled-default"
	StateDisabledExplicit   ComponentState = "disabled-explicit"
	StateUnavailable        ComponentState = "unavailable"
	StateUnknown            ComponentState = "unknown"
	StateNotApplicable      ComponentState = "not-applicable"
)

// ComponentResult is one diagnostics row; Detail and LastGoodAt serialize as
// null when absent.
type ComponentResult struct {
	ID         ComponentID    `json:"id"`
	State      ComponentState `json:"state"`
	Detail     *string        `json:"detail"`
	ObservedAt string         `json:"observedAt"`
	LastGoodAt *string        `json:"lastGoodAt"`
}

// ComponentsSection is the /api/environment?section=components payload.
type ComponentsSection struct {
	ObservedAt string            `json:"observedAt"`
	Components []ComponentResult `json:"components"`
}

// KeyPresence records explicit settings.json keys for disabled-default vs
// disabled-explicit.
type KeyPresence struct {
	Linear     bool
	Ttyd       bool
	Webhook    bool
	Classifier bool
	Github     bool
	Vault      bool
	Agents     struct {
		Claude   bool
		Codex    bool
		Opencode bool
		Agy      bool
	}
}

// SettingsPresence derives explicit key presence from raw settings bytes.
func SettingsPresence(raw []byte) KeyPresence {
	out := KeyPresence{}
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return out
	}
	integrations, _ := root["integrations"].(map[string]any)
	if integrations == nil {
		return out
	}
	if _, ok := integrations["linear"]; ok {
		out.Linear = true
	}
	if _, ok := integrations["ttyd"]; ok {
		out.Ttyd = true
	}
	if _, ok := integrations["webhook"]; ok {
		out.Webhook = true
	}
	if _, ok := integrations["classifier"]; ok {
		out.Classifier = true
	}
	if _, ok := integrations["github"]; ok {
		out.Github = true
	}
	if _, ok := integrations["vault"]; ok {
		out.Vault = true
	}
	if agents, ok := integrations["agents"].(map[string]any); ok {
		_, out.Agents.Claude = agents["claude"]
		_, out.Agents.Codex = agents["codex"]
		_, out.Agents.Opencode = agents["opencode"]
		_, out.Agents.Agy = agents["agy"]
	} else if subscriptions, ok := integrations["subscriptions"].(map[string]any); ok {
		_, out.Agents.Claude = subscriptions["claude"]
		_, out.Agents.Codex = subscriptions["codex"]
		_, out.Agents.Opencode = subscriptions["opencodeGo"]
	}
	return out
}

// ReadPresence reads settings.json for key presence; absent/unreadable files
// yield no explicit keys.
func ReadPresence(path string) KeyPresence {
	raw, err := os.ReadFile(path)
	if err != nil {
		return KeyPresence{}
	}
	return SettingsPresence(raw)
}

// MountInfo is one /proc/self/mountinfo row.
type MountInfo struct {
	MountID    string
	ParentID   string
	MajorMinor string
	Root       string
	MountPoint string
	FSType     string
}

var octalEscapeRe = regexp.MustCompile(`\\([0-7]{3})`)

// DecodeMountField decodes the documented octal escapes.
func DecodeMountField(value string) string {
	return octalEscapeRe.ReplaceAllStringFunc(value, func(match string) string {
		octal, err := parseOctal(match[1:])
		if err != nil {
			return match
		}
		return string(rune(octal))
	})
}

func parseOctal(value string) (int, error) {
	result := 0
	for _, r := range value {
		if r < '0' || r > '7' {
			return 0, errors.New("invalid octal")
		}
		result = result*8 + int(r-'0')
	}
	return result, nil
}

// ParseMountInfo parses mountinfo text.
func ParseMountInfo(text string) []MountInfo {
	out := make([]MountInfo, 0)
	for _, line := range splitAdjustedLines(text) {
		if strings.TrimSpace(line) == "" {
			continue
		}
		split := strings.Index(line, " - ")
		if split < 0 {
			continue
		}
		left := strings.Fields(line[:split])
		right := strings.Fields(line[split+3:])
		if len(left) < 6 || len(right) < 1 {
			continue
		}
		out = append(out, MountInfo{
			MountID: left[0], ParentID: left[1], MajorMinor: left[2],
			Root: DecodeMountField(left[3]), MountPoint: DecodeMountField(left[4]), FSType: right[0],
		})
	}
	return out
}

func normalizedMountPoint(mountPoint string) string {
	if mountPoint == "/" {
		return "/"
	}
	return strings.TrimRight(mountPoint, "/")
}

// SelectMount picks the longest matching prefix; later rows win ties.
func SelectMount(mounts []MountInfo, path string) *MountInfo {
	var best *MountInfo
	bestLen := -1
	for i := range mounts {
		mount := mounts[i]
		mp := normalizedMountPoint(mount.MountPoint)
		matches := path == mp || strings.HasPrefix(path, mp+"/") || (mp == "/" && strings.HasPrefix(path, "/"))
		if !matches {
			continue
		}
		if len(mp) >= bestLen {
			best = &mount
			bestLen = len(mp)
		}
	}
	return best
}

// StatfsFacts is the injected statfs projection.
type StatfsFacts struct {
	Bsize  int64
	Blocks int64
	Bfree  int64
	Bavail int64
}

// TmpCapacity is the resources section /tmp record.
type TmpCapacity struct {
	Path        string  `json:"path"`
	MountPath   string  `json:"mountPath"`
	FSType      string  `json:"fsType"`
	Tmpfs       bool    `json:"tmpfs"`
	SharedRoot  bool    `json:"sharedRoot"`
	UsedGB      float64 `json:"usedGb"`
	TotalGB     float64 `json:"totalGb"`
	AvailableGB float64 `json:"availableGb"`
}

// CapacityFromStatfs applies the same consistency checks as
// src/server/collectors/environment.ts:120-137.
func CapacityFromStatfs(facts StatfsFacts) (used, total, available float64, ok bool) {
	if facts.Bsize <= 0 || facts.Blocks <= 0 {
		return 0, 0, 0, false
	}
	if facts.Bavail < 0 || facts.Bfree < 0 || facts.Bavail > facts.Bfree || facts.Bfree > facts.Blocks {
		return 0, 0, 0, false
	}
	totalBytes := float64(facts.Blocks) * float64(facts.Bsize)
	usedBytes := float64(facts.Blocks-facts.Bfree) * float64(facts.Bsize)
	availableBytes := float64(facts.Bavail) * float64(facts.Bsize)
	if !isFinite(totalBytes) || !isFinite(usedBytes) || !isFinite(availableBytes) || totalBytes <= 0 {
		return 0, 0, 0, false
	}
	return usedBytes / 1e9, totalBytes / 1e9, availableBytes / 1e9, true
}

func isFinite(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }

// ResourcesSection is the /api/environment?section=resources payload.
type ResourcesSection struct {
	ObservedAt string       `json:"observedAt"`
	LastGoodAt *string      `json:"lastGoodAt"`
	State      string       `json:"state"`
	Stale      bool         `json:"stale"`
	Tmp        *TmpCapacity `json:"tmp"`
	Warning    *string      `json:"warning"`
}

// OwnDBSnapshot is the injected own-DB fact set.
type OwnDBSnapshot struct {
	SchemaVersion  int
	LatestMetricTS *string
}

// LastKnownPaneContext is the injected pane context projection.
type LastKnownPaneContext struct {
	Project    *string
	Session    *string
	ObservedAt string
}

// EnvironmentDeps injects every external fact the runtime observes.
type EnvironmentDeps struct {
	Now              func() time.Time
	Monotonic        func() time.Duration
	Settings         func() (core.GeneralSettings, error)
	Presence         func() KeyPresence
	OwnDB            func(ctx context.Context) (OwnDBSnapshot, error)
	PaneContextDB    func(ctx context.Context, paneKey string) (*LastKnownPaneContext, error)
	CheckProjects    func(ctx context.Context, root string) error
	ListPanes        func(ctx context.Context) ([]LivePane, error)
	TtydTransport    func() (ro, rw string)
	HTTPOK           func(ctx context.Context, url string) bool
	CLI              func(name string) ComponentState
	LinearCredential func() bool
	EnvFile          func() core.EnvFileState
	ReadMountInfo    func() (string, error)
	Statfs           func(path string) (StatfsFacts, error)
	Realpath         func(path string) (string, error)
	PS               func(ctx context.Context) (string, error)
	ReadProc         func(pid int) (string, error)
}

type observedValue[T any] struct {
	OK         bool
	Value      T
	ObservedAt time.Time
	Cause      string
	LastGoodAt *time.Time
}

type goodValue[T any] struct {
	value     T
	at        time.Time
	expiresAt time.Duration
}

type pendingOp[T any] struct {
	done      chan struct{}
	startedAt time.Time
	deadline  time.Duration
	value     T
	err       error
}

type sourceState[T any] struct {
	lastGood *goodValue[T]
	pending  *pendingOp[T]
}

type sourceObserver[T any] struct {
	mu        sync.Mutex
	states    map[string]*sourceState[T]
	now       func() time.Time
	monotonic func() time.Duration
}

func newSourceObserver[T any](now func() time.Time, monotonic func() time.Duration) *sourceObserver[T] {
	return &sourceObserver[T]{states: make(map[string]*sourceState[T]), now: now, monotonic: monotonic}
}

func (o *sourceObserver[T]) lastGoodAtLocked(state *sourceState[T]) *time.Time {
	if state.lastGood == nil {
		return nil
	}
	value := state.lastGood.at
	return &value
}

func (o *sourceObserver[T]) unavailableLocked(state *sourceState[T], at time.Time, cause string) observedValue[T] {
	return observedValue[T]{ObservedAt: at, Cause: cause, LastGoodAt: o.lastGoodAtLocked(state)}
}

func (o *sourceObserver[T]) Observe(ctx context.Context, key string, ttl, budget time.Duration, load func(context.Context) (T, error)) observedValue[T] {
	o.mu.Lock()
	state := o.states[key]
	if state == nil {
		state = &sourceState[T]{}
		o.states[key] = state
	}
	startedAt := o.now()
	monoAt := o.monotonic()
	if pending := state.pending; pending != nil {
		remaining := pending.deadline - o.monotonic()
		o.mu.Unlock()
		if remaining <= 0 {
			return o.unavailableFor(key, startedAt, "deadline")
		}
		timer := time.NewTimer(remaining)
		defer timer.Stop()
		select {
		case <-pending.done:
			return o.settlePending(key, pending, startedAt)
		case <-timer.C:
			return o.unavailableFor(key, o.now(), "deadline")
		}
	}
	if state.lastGood != nil && o.monotonic() < state.lastGood.expiresAt {
		value := state.lastGood.value
		at := state.lastGood.at
		o.mu.Unlock()
		return observedValue[T]{OK: true, Value: value, ObservedAt: at}
	}
	op := &pendingOp[T]{done: make(chan struct{}), startedAt: startedAt, deadline: monoAt + budget}
	state.pending = op
	o.mu.Unlock()

	go func() {
		value, err := load(context.Background())
		o.mu.Lock()
		op.value = value
		op.err = err
		if err == nil {
			state.lastGood = &goodValue[T]{value: value, at: startedAt, expiresAt: monoAt + ttl}
		}
		if state.pending == op {
			state.pending = nil
		}
		o.mu.Unlock()
		close(op.done)
	}()

	remaining := op.deadline - o.monotonic()
	if remaining > 0 {
		timer := time.NewTimer(remaining)
		defer timer.Stop()
		select {
		case <-op.done:
			return o.settlePending(key, op, startedAt)
		case <-timer.C:
		}
	}
	return o.unavailableFor(key, o.now(), "deadline")
}

func (o *sourceObserver[T]) settlePending(key string, op *pendingOp[T], startedAt time.Time) observedValue[T] {
	o.mu.Lock()
	defer o.mu.Unlock()
	state := o.states[key]
	if op.err == nil && o.monotonic() < op.deadline {
		return observedValue[T]{OK: true, Value: op.value, ObservedAt: op.startedAt}
	}
	cause := "deadline"
	if op.err != nil && o.monotonic() < op.deadline {
		cause = "rejected"
	}
	return o.unavailableLocked(state, startedAt, cause)
}

func (o *sourceObserver[T]) unavailableFor(key string, at time.Time, cause string) observedValue[T] {
	o.mu.Lock()
	defer o.mu.Unlock()
	state := o.states[key]
	if state == nil {
		state = &sourceState[T]{}
		o.states[key] = state
	}
	return o.unavailableLocked(state, at, cause)
}

type probeFacts struct {
	resources *bool
	workloads *bool
	packages  *bool
}

// EnvironmentRuntime is the process-wide diagnostics runtime.
type EnvironmentRuntime struct {
	deps     EnvironmentDeps
	packages *PackageObserver

	panes    *sourceObserver[[]LivePane]
	db       *sourceObserver[OwnDBSnapshot]
	metric   *sourceObserver[OwnDBSnapshot]
	cli      *sourceObserver[ComponentState]
	ttyd     *sourceObserver[bool]
	projects *sourceObserver[bool]
	mount    *sourceObserver[string]
	statfs   *sourceObserver[StatfsFacts]
	ps       *sourceObserver[string]
	paneCtx  *sourceObserver[*LastKnownPaneContext]
	identity *IdentityReader
	started  time.Time

	obsMu            sync.Mutex
	lastTmp          *TmpCapacity
	lastTmpAt        *time.Time
	observedSections probeFacts
}

// NewEnvironmentRuntime wires the runtime; nil clock fields default to the
// system clock.
func NewEnvironmentRuntime(deps EnvironmentDeps, packages *PackageObserver) *EnvironmentRuntime {
	if deps.Now == nil {
		deps.Now = time.Now
	}
	start := time.Now()
	if deps.Monotonic == nil {
		deps.Monotonic = func() time.Duration { return time.Since(start) }
	}
	runtime := &EnvironmentRuntime{deps: deps, packages: packages}
	runtime.panes = newSourceObserver[[]LivePane](deps.Now, deps.Monotonic)
	runtime.db = newSourceObserver[OwnDBSnapshot](deps.Now, deps.Monotonic)
	runtime.metric = newSourceObserver[OwnDBSnapshot](deps.Now, deps.Monotonic)
	runtime.cli = newSourceObserver[ComponentState](deps.Now, deps.Monotonic)
	runtime.ttyd = newSourceObserver[bool](deps.Now, deps.Monotonic)
	runtime.projects = newSourceObserver[bool](deps.Now, deps.Monotonic)
	runtime.mount = newSourceObserver[string](deps.Now, deps.Monotonic)
	runtime.statfs = newSourceObserver[StatfsFacts](deps.Now, deps.Monotonic)
	runtime.ps = newSourceObserver[string](deps.Now, deps.Monotonic)
	runtime.paneCtx = newSourceObserver[*LastKnownPaneContext](deps.Now, deps.Monotonic)
	runtime.identity = NewIdentityReader(deps.ReadProc, deps.Monotonic, 2)
	return runtime
}

const (
	metricsStaleSeconds = 180
	cliCheckTimeout     = 200 * time.Millisecond
)

func detail(value string) *string { return &value }

func boolPtr(value bool) *bool { return &value }

func disabledState(enabled, explicit bool) ComponentState {
	if enabled {
		return StateHealthy
	}
	if explicit {
		return StateDisabledExplicit
	}
	return StateDisabledDefault
}

func component(id ComponentID, state ComponentState, detailValue *string, at time.Time, lastGoodAt *time.Time) ComponentResult {
	var formatted *string
	if lastGoodAt != nil {
		value := core.FormatTS(*lastGoodAt)
		formatted = &value
	}
	return ComponentResult{ID: id, State: state, Detail: detailValue, ObservedAt: core.FormatTS(at), LastGoodAt: formatted}
}

type ttydSide struct {
	base      string
	reachable *bool
}

type componentFacts struct {
	now              time.Time
	settings         core.GeneralSettings
	settingsOK       bool
	presence         KeyPresence
	db               string
	dbLastGoodAt     *time.Time
	projects         string
	tmux             string
	ttyd             ttydFacts
	clis             map[string]ComponentState
	githubCLI        ComponentState
	linearCredential bool
	metrics          string
	metricsLatest    *string
	metricsLastGood  *time.Time
	envFile          core.EnvFileState
	hostProbes       probeFacts
}

type ttydFacts struct {
	roConfigured bool
	rwConfigured bool
	ro           ttydSide
	rw           ttydSide
}

func integrationResult(id ComponentID, enabled bool, explicitKey bool, settingsOK bool, presenceKnown bool, at time.Time, whenEnabled func() ComponentResult) ComponentResult {
	if !settingsOK || !presenceKnown {
		return component(id, StateUnknown, detail("settings-unreadable"), at, nil)
	}
	if !enabled {
		return component(id, disabledState(enabled, explicitKey), nil, at, nil)
	}
	return whenEnabled()
}

func hostProbesResult(probes probeFacts, at time.Time) ComponentResult {
	values := make([]*bool, 0, 3)
	values = append(values, probes.resources, probes.workloads, probes.packages)
	observed := 0
	failed := false
	for _, value := range values {
		if value != nil {
			observed++
			if !*value {
				failed = true
			}
		}
	}
	switch {
	case observed == 0:
		return component(ComponentHostProbes, StateUnknown, detail("not-checked"), at, nil)
	case failed:
		return component(ComponentHostProbes, StateUnavailable, detail("sections-partial"), at, nil)
	case observed < len(values):
		return component(ComponentHostProbes, StateUnknown, detail("sections-partial"), at, nil)
	default:
		return component(ComponentHostProbes, StateHealthy, detail("sections-observed"), at, nil)
	}
}

func buildComponents(facts componentFacts) []ComponentResult {
	t := facts.now
	integrations := facts.settings.Integrations
	presence := facts.presence

	database := component(ComponentDatabase, StateUnknown, detail("database-unverified"), t, facts.dbLastGoodAt)
	switch facts.db {
	case "ok":
		database = component(ComponentDatabase, StateHealthy, detail("select-1"), t, nil)
	case "failed":
		database = component(ComponentDatabase, StateFailed, detail("database-unavailable"), t, facts.dbLastGoodAt)
	}

	projects := component(ComponentProjects, StateUnknown, detail("root-unverified"), t, nil)
	if facts.settingsOK {
		switch facts.projects {
		case "ok":
			projects = component(ComponentProjects, StateHealthy, detail("root-readable-unverified"), t, nil)
		case "failed":
			projects = component(ComponentProjects, StateFailed, detail("root-unreadable"), t, nil)
		}
	} else {
		projects = component(ComponentProjects, StateUnknown, detail("settings-unreadable"), t, nil)
	}

	tmux := component(ComponentTmux, StateUnknown, detail("tmux-unverified"), t, nil)
	switch facts.tmux {
	case "ok":
		tmux = component(ComponentTmux, StateHealthy, detail("snapshot"), t, nil)
	case "failed":
		tmux = component(ComponentTmux, StateUnavailable, detail("tmux-unavailable"), t, nil)
	}

	metrics := component(ComponentMetrics, StateUnknown, detail("database-unverified"), t, facts.metricsLastGood)
	switch facts.metrics {
	case "failed":
		metrics = component(ComponentMetrics, StateUnavailable, detail("database-unavailable"), t, facts.metricsLastGood)
	case "ok":
		if facts.metricsLatest == nil {
			metrics = component(ComponentMetrics, StateUnavailable, detail("no-sample"), t, nil)
		} else if parsed, err := time.Parse(time.RFC3339Nano, *facts.metricsLatest); err != nil {
			metrics = component(ComponentMetrics, StateUnavailable, detail("no-sample"), t, nil)
		} else {
			age := math.Max(0, math.Round(t.Sub(parsed).Seconds()))
			if age <= metricsStaleSeconds {
				metrics = component(ComponentMetrics, StateHealthy, detail("fresh"), t, nil)
			} else {
				metrics = component(ComponentMetrics, StateUnavailable, detail("stale"), t, nil)
			}
		}
	}

	envFile := component(ComponentEnvFile, StateNeedsConfiguration, detail(string(facts.envFile)), t, nil)
	switch facts.envFile {
	case core.EnvFileOK:
		envFile = component(ComponentEnvFile, StateHealthy, detail("secure"), t, nil)
	case core.EnvFileMissing:
		envFile = component(ComponentEnvFile, StateDisabledDefault, detail("missing"), t, nil)
	}

	agentCLI := func(id ComponentID, enabled bool, explicit bool, cli ComponentState) ComponentResult {
		return integrationResult(id, enabled, explicit, facts.settingsOK, facts.settingsOK, t, func() ComponentResult {
			return cliComponent(id, cli, "cli-present", t)
		})
	}

	ttydEnabled := facts.settingsOK && integrations.Ttyd
	ttydResult := integrationResult(ComponentTtyd, ttydEnabled, presence.Ttyd, facts.settingsOK, facts.settingsOK, t, func() ComponentResult {
		return buildTtydResult(facts.ttyd, t)
	})

	github := integrationResult(ComponentGithub, facts.settingsOK && integrations.Github, presence.Github, facts.settingsOK, facts.settingsOK, t, func() ComponentResult {
		if facts.githubCLI == StateHealthy {
			return component(ComponentGithub, StateUnknown, detail("configured-unverified"), t, nil)
		}
		return cliComponent(ComponentGithub, facts.githubCLI, "configured-unverified", t)
	})
	linear := integrationResult(ComponentLinear, facts.settingsOK && integrations.Linear, presence.Linear, facts.settingsOK, facts.settingsOK, t, func() ComponentResult {
		if facts.linearCredential {
			return component(ComponentLinear, StateUnknown, detail("credential-present"), t, nil)
		}
		return component(ComponentLinear, StateNeedsConfiguration, detail("credential-missing"), t, nil)
	})
	claude := agentCLI(ComponentClaude, integrations.Agents.Claude, presence.Agents.Claude, facts.clis["claude"])
	codex := agentCLI(ComponentCodex, integrations.Agents.Codex, presence.Agents.Codex, facts.clis["codex"])
	opencode := agentCLI(ComponentOpencode, integrations.Agents.Opencode, presence.Agents.Opencode, facts.clis["opencode"])
	agy := agentCLI(ComponentAgy, integrations.Agents.Agy, presence.Agents.Agy, facts.clis["agy"])
	probes := hostProbesResult(facts.hostProbes, t)

	return []ComponentResult{
		database, projects, tmux, ttydResult, github, linear, claude, codex, opencode, agy, metrics, probes, envFile,
	}
}

func cliComponent(id ComponentID, state ComponentState, presentDetail string, t time.Time) ComponentResult {
	switch state {
	case StateHealthy:
		return component(id, StateHealthy, detail(presentDetail), t, nil)
	case StateNeedsConfiguration:
		return component(id, StateNeedsConfiguration, detail("cli-missing"), t, nil)
	default:
		return component(id, StateUnknown, detail("cli-unverified"), t, nil)
	}
}

func buildTtydResult(facts ttydFacts, t time.Time) ComponentResult {
	if !facts.roConfigured || !facts.rwConfigured {
		return component(ComponentTtyd, StateNeedsConfiguration, detail("urls-missing"), t, nil)
	}
	if (facts.ro.reachable != nil && !*facts.ro.reachable) || (facts.rw.reachable != nil && !*facts.rw.reachable) {
		return component(ComponentTtyd, StateFailed, detail("http-unreachable"), t, nil)
	}
	unverified := make([]string, 0, 2)
	if facts.ro.base == "" {
		unverified = append(unverified, "ro")
	}
	if facts.rw.base == "" {
		unverified = append(unverified, "rw")
	}
	if len(unverified) > 0 {
		return component(ComponentTtyd, StateUnknown, detail("external-unverified-"+strings.Join(unverified, "-")), t, nil)
	}
	if facts.ro.reachable != nil && *facts.ro.reachable && facts.rw.reachable != nil && *facts.rw.reachable {
		return component(ComponentTtyd, StateHealthy, detail("http-ok-both"), t, nil)
	}
	return component(ComponentTtyd, StateUnknown, detail("http-unverified"), t, nil)
}

const loopbackProbeBudget = 2 * time.Second

func httpURLConfigured(value string) bool {
	if value == "" {
		return false
	}
	parsed, err := url.Parse(value)
	if err != nil {
		return false
	}
	return parsed.Scheme == "http" || parsed.Scheme == "https"
}

// LoopbackBase validates an http(s) URL with a loopback host and returns its
// origin.
func LoopbackBase(value string) (string, bool) {
	if value == "" {
		return "", false
	}
	parsed, err := url.Parse(value)
	if err != nil {
		return "", false
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return "", false
	}
	host := strings.ToLower(parsed.Hostname())
	switch host {
	case "127.0.0.1", "localhost", "::1":
		return parsed.Scheme + "://" + parsed.Host, true
	}
	return "", false
}

// GetComponents observes all 13 components.
func (r *EnvironmentRuntime) GetComponents(ctx context.Context) ComponentsSection {
	now := r.deps.Now()
	settings, err := r.deps.Settings()
	settingsOK := err == nil
	presence := KeyPresence{}
	if settingsOK && r.deps.Presence != nil {
		presence = r.deps.Presence()
	}

	panes := r.panes.Observe(ctx, "tmux", 5*time.Second, 5*time.Second, r.deps.ListPanes)
	dbObs := r.db.Observe(ctx, "own-db", 5*time.Minute, 200*time.Millisecond, r.deps.OwnDB)
	metricObs := r.metric.Observe(ctx, "own-db-metric", 5*time.Second, 200*time.Millisecond, r.deps.OwnDB)
	clis := make(map[string]ComponentState, 5)
	observedAt := make(map[ComponentID]time.Time)
	for _, name := range []string{"claude", "codex", "opencode", "agy", "gh"} {
		state := r.cli.Observe(ctx, "cli:"+name, 30*time.Second, cliCheckTimeout, func(ctx context.Context) (ComponentState, error) {
			if r.deps.CLI == nil {
				return StateUnknown, nil
			}
			return r.deps.CLI(name), nil
		})
		if state.OK {
			clis[name] = state.Value
		} else {
			clis[name] = StateUnknown
		}
		observedAt[ComponentID(name)] = state.ObservedAt
	}

	var ttydFactsValue ttydFacts
	if settingsOK && settings.Integrations.Ttyd && r.deps.TtydTransport != nil {
		ro, rw := r.deps.TtydTransport()
		ttydFactsValue.roConfigured = httpURLConfigured(ro)
		ttydFactsValue.rwConfigured = httpURLConfigured(rw)
		if ttydFactsValue.roConfigured && ttydFactsValue.rwConfigured {
			if base, ok := LoopbackBase(ro); ok {
				ttydFactsValue.ro.base = base
				observed := r.ttyd.Observe(ctx, "ttyd:ro:"+base, 30*time.Second, loopbackProbeBudget, func(ctx context.Context) (bool, error) {
					return r.probeHTTP(ctx, base), nil
				})
				if observed.OK {
					reachable := observed.Value
					ttydFactsValue.ro.reachable = &reachable
				}
				observedAt[ComponentTtyd] = observed.ObservedAt
			}
			if base, ok := LoopbackBase(rw); ok {
				ttydFactsValue.rw.base = base
				observed := r.ttyd.Observe(ctx, "ttyd:rw:"+base, 30*time.Second, loopbackProbeBudget, func(ctx context.Context) (bool, error) {
					return r.probeHTTP(ctx, base), nil
				})
				if observed.OK {
					reachable := observed.Value
					ttydFactsValue.rw.reachable = &reachable
				}
				if observed.ObservedAt.After(observedAt[ComponentTtyd]) {
					observedAt[ComponentTtyd] = observed.ObservedAt
				}
			}
		}
	}

	projectsState := "unknown"
	if settingsOK && r.deps.CheckProjects != nil {
		root := settings.ReposRoot
		observed := r.projects.Observe(ctx, "projects:"+root, 30*time.Second, time.Second, func(ctx context.Context) (bool, error) {
			if err := r.deps.CheckProjects(ctx, root); err != nil {
				return false, err
			}
			return true, nil
		})
		if observed.OK {
			if observed.Value {
				projectsState = "ok"
			} else {
				projectsState = "failed"
			}
		}
		observedAt[ComponentProjects] = observed.ObservedAt
	}

	dbState := "unknown"
	metricsState := "unknown"
	var dbLastGood, metricLastGood *time.Time
	if dbObs.OK {
		dbState = "ok"
	} else if dbObs.Cause == "rejected" {
		dbState = "failed"
	}
	dbLastGood = dbObs.LastGoodAt
	if metricObs.OK {
		metricsState = "ok"
	} else if metricObs.Cause == "rejected" {
		metricsState = "failed"
	}
	metricLastGood = metricObs.LastGoodAt
	var latestMetric *string
	if metricObs.OK {
		latestMetric = metricObs.Value.LatestMetricTS
	}
	tmuxState := "unknown"
	if panes.OK {
		tmuxState = "ok"
	} else if panes.Cause == "rejected" {
		tmuxState = "failed"
	}

	r.obsMu.Lock()
	probes := r.observedSections
	r.obsMu.Unlock()

	facts := componentFacts{
		now: now, settings: settings, settingsOK: settingsOK, presence: presence,
		db: dbState, dbLastGoodAt: dbLastGood, projects: projectsState, tmux: tmuxState,
		ttyd: ttydFactsValue, clis: clis, githubCLI: clis["gh"],
		linearCredential: r.deps.LinearCredential != nil && r.deps.LinearCredential(),
		metrics:          metricsState, metricsLatest: latestMetric, metricsLastGood: metricLastGood,
		envFile: core.EnvFileMissing, hostProbes: probes,
	}
	if r.deps.EnvFile != nil {
		facts.envFile = r.deps.EnvFile()
	}
	components := buildComponents(facts)
	baseObserved := map[ComponentID]time.Time{
		ComponentDatabase: dbObs.ObservedAt, ComponentMetrics: metricObs.ObservedAt,
		ComponentTmux: panes.ObservedAt,
	}
	observedAt[ComponentGithub] = observedAt["gh"]
	for index := range components {
		id := components[index].ID
		if at, ok := baseObserved[id]; ok {
			components[index].ObservedAt = core.FormatTS(at)
			continue
		}
		if at, ok := observedAt[id]; ok {
			components[index].ObservedAt = core.FormatTS(at)
		}
	}
	return ComponentsSection{ObservedAt: core.FormatTS(now), Components: components}
}

func (r *EnvironmentRuntime) probeHTTP(ctx context.Context, base string) bool {
	if r.deps.HTTPOK == nil {
		return false
	}
	return r.deps.HTTPOK(ctx, base)
}

// GetResources observes /tmp capacity with last-good retention.
func (r *EnvironmentRuntime) GetResources(ctx context.Context) ResourcesSection {
	now := r.deps.Now()
	stage := "mount-facts"
	fail := func() ResourcesSection {
		r.obsMu.Lock()
		r.observedSections.resources = boolPtr(false)
		lastTmp := r.lastTmp
		lastTmpAt := r.lastTmpAt
		r.obsMu.Unlock()
		return ResourcesSection{
			ObservedAt: core.FormatTS(now), LastGoodAt: formatTimePtr(lastTmpAt),
			State: "unavailable", Stale: lastTmp != nil, Tmp: lastTmp, Warning: detail(stage),
		}
	}
	if r.deps.Realpath == nil || r.deps.ReadMountInfo == nil || r.deps.Statfs == nil {
		return fail()
	}
	path, err := r.deps.Realpath("/tmp")
	if err != nil {
		return fail()
	}
	mountsObs := r.mount.Observe(ctx, "mountinfo", 5*time.Second, 2*time.Second, func(ctx context.Context) (string, error) {
		return r.deps.ReadMountInfo()
	})
	if !mountsObs.OK {
		return fail()
	}
	mounts := ParseMountInfo(mountsObs.Value)
	if len(mounts) == 0 {
		return fail()
	}
	mount := SelectMount(mounts, path)
	if mount == nil {
		return fail()
	}
	stage = "statfs-failed"
	statsObs := r.statfs.Observe(ctx, "statfs", 5*time.Second, time.Second, func(ctx context.Context) (StatfsFacts, error) {
		return r.deps.Statfs(path)
	})
	if !statsObs.OK {
		return fail()
	}
	used, total, available, ok := CapacityFromStatfs(statsObs.Value)
	if !ok {
		return fail()
	}
	root := SelectMount(mounts, "/")
	tmp := &TmpCapacity{
		Path: path, MountPath: mount.MountPoint, FSType: mount.FSType, Tmpfs: mount.FSType == "tmpfs",
		SharedRoot: root != nil && root.MajorMinor == mount.MajorMinor,
		UsedGB:     used, TotalGB: total, AvailableGB: available,
	}
	observedTime := mountsObs.ObservedAt
	if statsObs.ObservedAt.After(observedTime) {
		observedTime = statsObs.ObservedAt
	}
	r.obsMu.Lock()
	r.lastTmp = tmp
	r.lastTmpAt = &observedTime
	r.observedSections.resources = boolPtr(true)
	r.obsMu.Unlock()
	return ResourcesSection{
		ObservedAt: core.FormatTS(observedTime), LastGoodAt: formatTimePtr(&observedTime),
		State: "ok", Stale: false, Tmp: tmp, Warning: nil,
	}
}

// GetPackages returns the shared package section.
func (r *EnvironmentRuntime) GetPackages(ctx context.Context) PackagesSection {
	if r.packages == nil {
		return PackagesSection{
			ObservedAt: core.FormatTS(r.deps.Now()), State: "unavailable",
			Candidates: []NormalizedPackageCandidate{}, Warnings: []PackageWarning{WarningPackageQueryFailed},
		}
	}
	observation := r.packages.Read(ctx)
	var section PackagesSection
	if r.packages.DebianToolsMissing() {
		section = r.packages.ToPackagesSection(r.deps.Now())
	} else {
		section = BuildPackageSection(observation)
	}
	r.obsMu.Lock()
	r.observedSections.packages = boolPtr(section.State != "unavailable")
	r.obsMu.Unlock()
	return section
}

// GetWorkloads observes panes, ps and both identity passes.
func (r *EnvironmentRuntime) GetWorkloads(ctx context.Context) WorkloadsSection {
	now := r.deps.Now()
	unavailable := func() WorkloadsSection {
		return WorkloadsSection{
			ObservedAt: core.FormatTS(now), State: "unavailable", Groups: []WorkloadGroup{},
			TotalProcesses: 0, Truncated: false,
			Coverage: WorkloadCoverage{Reasons: map[string]int{}, Partial: true},
		}
	}
	if r.deps.PS == nil || r.deps.ReadProc == nil {
		return unavailable()
	}
	panes := r.panes.Observe(ctx, "tmux", 5*time.Second, 5*time.Second, r.deps.ListPanes)
	var warning *string
	if !panes.OK {
		if panes.Cause == "rejected" {
			warning = detail("tmux-unavailable")
		} else {
			warning = detail("tmux-unverified")
		}
	}
	psObs := r.ps.Observe(ctx, "ps", 5*time.Second, 5*time.Second, r.deps.PS)
	if !psObs.OK {
		r.obsMu.Lock()
		r.observedSections.workloads = boolPtr(false)
		r.obsMu.Unlock()
		return unavailable()
	}
	panePIDs := make(map[string]int64)
	paneDead := make(map[string]bool)
	incarnation := ""
	if panes.OK {
		for index, pane := range panes.Value {
			panePIDs[pane.Pane] = pane.PanePID
			paneDead[pane.Pane] = pane.PaneDead
			if index == 0 {
				incarnation = pane.Incarnation
			}
		}
	}
	section := CollectWorkloads(CollectWorkloadsInput{
		Now: now, PSOutput: psObs.Value, PanePIDs: panePIDs, PaneDead: paneDead,
		ReadProc: r.deps.ReadProc, PaneContext: r.paneContext, Incarnation: incarnation,
		TmuxWarning: warning,
		VerifyPanes: func() (LivePaneSnapshot, error) {
			if r.deps.ListPanes == nil {
				return LivePaneSnapshot{}, errors.New("tmux unavailable")
			}
			panes, err := r.deps.ListPanes(context.Background())
			if err != nil {
				return LivePaneSnapshot{}, err
			}
			return SnapshotFromLivePanes(panes), nil
		},
		Monotonic: r.deps.Monotonic, IdentityReader: r.identity,
	})
	r.obsMu.Lock()
	r.observedSections.workloads = boolPtr(section.State != "unavailable")
	r.obsMu.Unlock()
	return section
}

func (r *EnvironmentRuntime) paneContext(pane, incarnation string) *PaneContext {
	if r.deps.PaneContextDB == nil || incarnation == "" {
		return nil
	}
	key := pane + ":" + incarnation
	observed := r.paneCtx.Observe(context.Background(), "pane-context:"+key, 5*time.Second, 200*time.Millisecond,
		func(ctx context.Context) (*LastKnownPaneContext, error) {
			return r.deps.PaneContextDB(ctx, key)
		})
	if !observed.OK || observed.Value == nil {
		return nil
	}
	return &PaneContext{Project: observed.Value.Project, Session: observed.Value.Session, ObservedAt: observed.Value.ObservedAt}
}
