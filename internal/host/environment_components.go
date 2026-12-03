package host

import (
	"context"
	"math"
	"net/url"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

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
				return false, nil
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
