package host

import (
	"context"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type LookPathFunc func(string) (string, error)

type packageGood struct {
	candidates   []PackageRow
	candidatesAt *time.Time
	holds        []PackageNameArch
	holdsAt      *time.Time
	simulation   []PackageSimulationFact
	simulationAt *time.Time
	nativeArch   *string
	nativeArchAt *time.Time
}

// PackageObserver is the shared 5m single-flight observation used by alerts
// and Environment.
type PackageObserver struct {
	mu           sync.Mutex
	runner       CmdRunner
	lookPath     LookPathFunc
	now          func() time.Time
	ttl          time.Duration
	cached       *PackageObservation
	cachedAt     time.Time
	inflight     chan struct{}
	toolsKnown   bool
	toolsMissing bool
	good         packageGood
}

// NewPackageObserver builds an empty observer.
func NewPackageObserver(runner CmdRunner, lookPath LookPathFunc, now func() time.Time) *PackageObserver {
	return &PackageObserver{runner: runner, lookPath: lookPath, now: now, ttl: 5 * time.Minute}
}

// DebianToolsMissing reports whether apt/dpkg were absent on PATH.
func (o *PackageObserver) DebianToolsMissing() bool {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.toolsMissing
}

// Peek returns the last completed observation without starting a probe.
func (o *PackageObserver) Peek() *PackageObservation {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.cached
}

// Read joins or leads the single flight; a caller's cancellation never
// cancels the shared probe.
func (o *PackageObserver) Read(ctx context.Context) *PackageObservation {
	o.mu.Lock()
	if o.cached != nil && o.now().Sub(o.cachedAt) < o.ttl {
		obs := o.cached
		o.mu.Unlock()
		return obs
	}
	if o.inflight != nil {
		done := o.inflight
		o.mu.Unlock()
		select {
		case <-done:
			return o.Peek()
		case <-ctx.Done():
			return o.Peek()
		}
	}
	done := make(chan struct{})
	o.inflight = done
	o.mu.Unlock()

	obs := o.collect()
	o.mu.Lock()
	o.cached = obs
	o.cachedAt = o.now()
	o.inflight = nil
	o.mu.Unlock()
	close(done)
	return obs
}

// Await waits up to budget for the shared probe, returning the prior snapshot
// and true when the probe is still pending.
func (o *PackageObserver) Await(ctx context.Context, budget time.Duration) (*PackageObservation, bool) {
	done := make(chan *PackageObservation, 1)
	go func() { done <- o.Read(context.Background()) }()
	timer := time.NewTimer(budget)
	defer timer.Stop()
	select {
	case obs := <-done:
		return obs, false
	case <-timer.C:
		return o.Peek(), true
	case <-ctx.Done():
		return o.Peek(), true
	}
}

func (o *PackageObserver) detectTools() bool {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.toolsKnown {
		return o.toolsMissing
	}
	o.toolsKnown = true
	if _, err := o.lookPath("apt"); err != nil {
		o.toolsMissing = true
		return true
	}
	if _, err := o.lookPath("dpkg"); err != nil {
		o.toolsMissing = true
		return true
	}
	return false
}

func (o *PackageObserver) childFact(ok bool, at time.Time, lastGood *time.Time) PackageChildFacts {
	return PackageChildFacts{OK: ok, ObservedAt: at, LastGoodAt: lastGood}
}

func (o *PackageObserver) collect() *PackageObservation {
	now := o.now()
	if o.detectTools() {
		warnings := []PackageWarning{WarningPackageQueryFailed}
		fact := PackageChildFacts{ObservedAt: now}
		obs := &PackageObservation{
			Rows: []PackageRow{}, Holds: nil, Simulation: nil, NativeArch: nil, State: "failed",
			ObservedAt: now, LastGoodAt: nil, Stale: false, Error: "package-query-failed",
			Warnings:     warnings,
			Children:     PackageChildren{Candidates: fact, Holds: fact, Simulation: fact, Architecture: fact},
			ToolsMissing: true,
		}
		return obs
	}

	type probeResult struct {
		result CommandResult
		err    error
	}
	commands := []Command{
		{Name: "apt", Args: []string{"list", "--upgradable"}, Timeout: 5 * time.Second, MaxBytes: 1 << 20, LocaleC: true},
		{Name: "apt-mark", Args: []string{"showhold"}, Timeout: 5 * time.Second, MaxBytes: 1 << 20, LocaleC: true},
		{Name: "apt-get", Args: []string{"--simulate", "upgrade"}, Timeout: 10 * time.Second, MaxBytes: 2 << 20, LocaleC: true},
		{Name: "dpkg", Args: []string{"--print-architecture"}, Timeout: 2 * time.Second, MaxBytes: 4 << 10, LocaleC: true},
	}
	results := make([]probeResult, len(commands))
	var wg sync.WaitGroup
	for i := range commands {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i].result, results[i].err = o.runner.Run(context.Background(), commands[i])
		}(i)
	}
	wg.Wait()

	warnings := make([]PackageWarning, 0)
	children := PackageChildren{}
	rows := make([]PackageRow, 0)
	candidatesOK := false
	if results[0].err != nil {
		warnings = append(warnings, WarningPackageQueryFailed)
		if o.good.candidates != nil {
			rows = o.good.candidates
		}
	} else {
		parsed, recognized := ParsePackageListing(results[0].result.Stdout)
		if recognized {
			candidatesOK = true
			rows = parsed
			at := now
			o.good.candidates = parsed
			o.good.candidatesAt = &at
			children.Candidates = o.childFact(true, now, &at)
		} else {
			warnings = append(warnings, WarningCandidatesUnrecognized)
			if len(parsed) > 0 {
				rows = parsed
			} else if o.good.candidates != nil {
				rows = o.good.candidates
			}
		}
	}
	if !candidatesOK {
		children.Candidates = o.childFact(false, now, o.good.candidatesAt)
	}

	var holds []PackageNameArch
	if results[1].err == nil {
		parsed, recognized := ParseHoldListing(results[1].result.Stdout)
		if recognized {
			holds = parsed
			at := now
			o.good.holds = parsed
			o.good.holdsAt = &at
			children.Holds = o.childFact(true, now, &at)
		}
	}
	if holds == nil {
		warnings = append(warnings, WarningHoldUnavailable)
		holds = o.good.holds
		children.Holds = o.childFact(false, now, o.good.holdsAt)
	}

	var simulation []PackageSimulationFact
	if results[2].err == nil {
		parsed, recognized := ParseSimulationListing(results[2].result.Stdout)
		if recognized {
			simulation = parsed
			at := now
			o.good.simulation = parsed
			o.good.simulationAt = &at
			children.Simulation = o.childFact(true, now, &at)
		}
	}
	if simulation == nil {
		warnings = append(warnings, WarningSimulationUnavailable)
		simulation = o.good.simulation
		children.Simulation = o.childFact(false, now, o.good.simulationAt)
	}

	var nativeArch *string
	if results[3].err == nil {
		value := strings.TrimSpace(results[3].result.Stdout)
		if archRe.MatchString(value) {
			nativeArch = &value
			at := now
			o.good.nativeArch = &value
			o.good.nativeArchAt = &at
			children.Architecture = o.childFact(true, now, &at)
		}
	}
	if nativeArch == nil {
		warnings = append(warnings, WarningArchitectureUnavailable)
		nativeArch = o.good.nativeArch
		children.Architecture = o.childFact(false, now, o.good.nativeArchAt)
	}

	var lastGoodAt *time.Time
	if o.good.candidatesAt != nil {
		value := *o.good.candidatesAt
		lastGoodAt = &value
	}
	state := "failed"
	if candidatesOK {
		state = "ok"
		if len(warnings) > 0 {
			state = "partial"
		}
	}
	errorCode := ""
	if results[0].err != nil {
		errorCode = "package-query-failed"
	}
	return &PackageObservation{
		Rows: rows, Holds: holds, Simulation: simulation, NativeArch: nativeArch, State: state,
		ObservedAt: now, LastGoodAt: lastGoodAt, Stale: !candidatesOK && lastGoodAt != nil,
		Error: errorCode, Warnings: warnings, Children: children, ToolsMissing: false,
	}
}

// ToPackagesSection is the complete non-Debian wire object; nothing is
// spawned and the state is unavailable.
func (o *PackageObserver) ToPackagesSection(now time.Time) PackagesSection {
	return PackagesSection{
		ObservedAt: core.FormatTS(now), LastGoodAt: nil, State: "unavailable",
		Candidates: []NormalizedPackageCandidate{}, Counts: nil, Truncated: false,
		Warnings: []PackageWarning{WarningPackageQueryFailed},
	}
}
