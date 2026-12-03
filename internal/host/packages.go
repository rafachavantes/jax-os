package host

import (
	"context"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// PackageRow is one upgradable package from `apt list --upgradable`.
type PackageRow struct {
	Name        string `json:"name"`
	Arch        string `json:"arch"`
	Key         string `json:"key"`
	FromVersion string `json:"fromVersion"`
	ToVersion   string `json:"toVersion"`
	Security    bool   `json:"security"`
}

// PackageNameArch is a name/arch policy fact.
type PackageNameArch struct {
	Name string
	Arch *string
}

// PackageSimulationFact is one `apt-get --simulate upgrade` Inst fact.
type PackageSimulationFact struct {
	Name    string
	Arch    *string
	Version *string
}

type PackageWarning string

const (
	WarningPackageQueryFailed      PackageWarning = "package-query-failed"
	WarningCandidatesUnrecognized  PackageWarning = "candidates-unrecognized"
	WarningHoldUnavailable         PackageWarning = "hold-unavailable"
	WarningSimulationUnavailable   PackageWarning = "simulation-unavailable"
	WarningArchitectureUnavailable PackageWarning = "architecture-unavailable"
)

// PackageChildFacts records one probe's success and last-good observation.
type PackageChildFacts struct {
	OK         bool
	ObservedAt time.Time
	LastGoodAt *time.Time
}

// PackageChildren groups the four Debian probe facts.
type PackageChildren struct {
	Candidates   PackageChildFacts
	Holds        PackageChildFacts
	Simulation   PackageChildFacts
	Architecture PackageChildFacts
}

// PackageObservation is the shared observation behind alerts and the
// Environment packages section.
type PackageObservation struct {
	Rows         []PackageRow
	Holds        []PackageNameArch
	Simulation   []PackageSimulationFact
	NativeArch   *string
	State        string
	ObservedAt   time.Time
	LastGoodAt   *time.Time
	Stale        bool
	Error        string
	Warnings     []PackageWarning
	Children     PackageChildren
	ToolsMissing bool
}

const (
	debNamePattern = `^[a-z0-9][a-z0-9+.-]+$`
	debArchPattern = `^(all|[a-z0-9][a-z0-9-]*)$`
	archPattern    = `^[a-z0-9-]{1,32}$`
)

var (
	debNameRe       = regexp.MustCompile(debNamePattern)
	debArchRe       = regexp.MustCompile(debArchPattern)
	archRe          = regexp.MustCompile(archPattern)
	packageLineRe   = regexp.MustCompile(`^([^/\s]+)/(\S+)\s+(\S+)\s+(\S+)\s+\[upgradable from:\s*([^\]]+)\]`)
	nameArchTokenRe = regexp.MustCompile(`^[a-z0-9][a-z0-9+.-]*(?::[a-z0-9][a-z0-9-]*)?$`)
)

func validPackageName(name string) bool { return debNameRe.MatchString(name) }
func validPackageArch(arch string) bool { return debArchRe.MatchString(arch) }

func packageKey(name string, arch *string, nativeArch *string) string {
	resolved := "unknown"
	if arch != nil && *arch != "" {
		resolved = *arch
	} else if nativeArch != nil && *nativeArch != "" {
		resolved = *nativeArch
	}
	return name + ":" + resolved
}

func splitNameArch(token string) (string, *string, bool) {
	if !nameArchTokenRe.MatchString(token) {
		return "", nil, false
	}
	at := strings.LastIndex(token, ":")
	if at <= 0 {
		if !validPackageName(token) {
			return "", nil, false
		}
		return token, nil, true
	}
	name := token[:at]
	arch := token[at+1:]
	if !validPackageName(name) || !validPackageArch(arch) {
		return "", nil, false
	}
	return name, &arch, true
}

// ParsePackageListing parses `apt list --upgradable`; recognized is false for
// any unrecognized non-empty line, so partial output is never proof of zero.
func ParsePackageListing(aptOut string) ([]PackageRow, bool) {
	rows := make([]PackageRow, 0)
	recognized := true
	for _, line := range splitAdjustedLines(aptOut) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || trimmed == "Listing..." {
			continue
		}
		m := packageLineRe.FindStringSubmatch(line)
		if m == nil {
			recognized = false
			continue
		}
		name, suite, toVersion, arch := m[1], m[2], m[3], m[4]
		if !validPackageName(name) || !validPackageArch(arch) {
			recognized = false
			continue
		}
		archCopy := arch
		rows = append(rows, PackageRow{
			Name: name, Arch: arch, Key: packageKey(name, &archCopy, nil),
			FromVersion: strings.TrimSpace(m[5]), ToVersion: toVersion, Security: strings.Contains(suite, "-security"),
		})
	}
	return rows, recognized
}

// ParseHoldListing parses `apt-mark showhold`; empty output is a valid zero.
func ParseHoldListing(out string) ([]PackageNameArch, bool) {
	rows := make([]PackageNameArch, 0)
	recognized := true
	for _, line := range splitAdjustedLines(out) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		name, arch, ok := splitNameArch(trimmed)
		if !ok {
			recognized = false
			continue
		}
		rows = append(rows, PackageNameArch{Name: name, Arch: arch})
	}
	return rows, recognized
}

var (
	instRe         = regexp.MustCompile(`^Inst\s+(\S+)\s+\[([^\]]*)\]\s+\((.*)\)(?:\s+\[\])?\s*$`)
	simSummaryRe   = regexp.MustCompile(`^\d+ upgraded, \d+ newly installed, \d+ to remove and \d+ not upgraded\.$`)
	simPreambleRes = []*regexp.Regexp{
		regexp.MustCompile(`^NOTE: This is only a simulation!$`),
		regexp.MustCompile(`^\s+apt-get needs root privileges for real execution\.$`),
		regexp.MustCompile(`^\s+Keep also in mind that locking is deactivated,$`),
		regexp.MustCompile(`^\s+so don't depend on the relevance to the real current situation!$`),
		regexp.MustCompile(`^Reading package lists\.\.\.$`),
		regexp.MustCompile(`^Building dependency tree\.\.\.$`),
		regexp.MustCompile(`^Reading state information\.\.\.$`),
		regexp.MustCompile(`^Calculating upgrade\.\.\.$`),
		regexp.MustCompile(`^The following packages will be upgraded:$`),
		regexp.MustCompile(`^The following packages have been kept back:$`),
		regexp.MustCompile(`^The following upgrades have been deferred due to phasing:$`),
		regexp.MustCompile(`^(?:Need to get|After this operation|Fetched) `),
		regexp.MustCompile(`^\s{2,}[a-z0-9][a-z0-9+.:-]*(?:\s+[a-z0-9][a-z0-9+.:-]*)*$`),
	}
	bracketArchRe = regexp.MustCompile(`\[([^\]]+)\]\s*$`)
	versionStart  = regexp.MustCompile(`^[0-9]`)
)

// ParseSimulationListing parses `apt-get --simulate upgrade`; a recognized
// summary is valid proof of zero, arbitrary prose is not.
func ParseSimulationListing(out string) ([]PackageSimulationFact, bool) {
	rows := make([]PackageSimulationFact, 0)
	recognized := true
	sawProof := false
	for _, line := range splitAdjustedLines(out) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		if strings.HasPrefix(trimmed, "Conf ") {
			sawProof = true
			continue
		}
		if m := instRe.FindStringSubmatch(trimmed); m != nil {
			name, arch, ok := splitNameArch(m[1])
			if !ok {
				recognized = false
				continue
			}
			bracket := bracketArchRe.FindStringSubmatch(m[3])
			var bracketArch *string
			if bracket != nil && validPackageArch(bracket[1]) {
				value := bracket[1]
				bracketArch = &value
			}
			var version *string
			for _, token := range strings.Fields(strings.TrimSpace(m[3])) {
				if versionStart.MatchString(token) {
					value := token
					version = &value
					break
				}
			}
			if arch == nil {
				arch = bracketArch
			}
			rows = append(rows, PackageSimulationFact{Name: name, Arch: arch, Version: version})
			sawProof = true
			continue
		}
		if simSummaryRe.MatchString(trimmed) {
			sawProof = true
			continue
		}
		matched := false
		for _, re := range simPreambleRes {
			if re.MatchString(line) || re.MatchString(trimmed) {
				matched = true
				break
			}
		}
		if matched {
			continue
		}
		recognized = false
	}
	return rows, recognized && sawProof
}

// PackageCandidateReason explains why a candidate is or is not selected now.
type PackageCandidateReason string

const (
	ReasonHeld            PackageCandidateReason = "held"
	ReasonSelectedNow     PackageCandidateReason = "selected-now"
	ReasonDeferredUnknown PackageCandidateReason = "deferred-unknown"
	ReasonUnknown         PackageCandidateReason = "unknown"
)

// NormalizedPackageCandidate is the shared wire candidate.
type NormalizedPackageCandidate struct {
	Key         string                 `json:"key"`
	Name        string                 `json:"name"`
	Arch        string                 `json:"arch"`
	FromVersion string                 `json:"fromVersion"`
	ToVersion   string                 `json:"toVersion"`
	Security    bool                   `json:"security"`
	Held        bool                   `json:"held"`
	SelectedNow bool                   `json:"selectedNow"`
	Conflict    bool                   `json:"conflict"`
	Reason      PackageCandidateReason `json:"reason"`
}

// NormalizedPackageSet is the projection shared by alerts and Environment.
type NormalizedPackageSet struct {
	Candidates        []NormalizedPackageCandidate
	DuplicateConflict bool
	SelectionKnown    bool
}

type factMatch int

const (
	matchNo factMatch = iota
	matchYes
	matchAmbiguous
	matchUnresolved
)

func matchPolicyFact(fact PackageNameArch, name, arch string, nativeArch *string, arches map[string]bool) factMatch {
	if fact.Name != name {
		return matchNo
	}
	if fact.Arch != nil {
		if *fact.Arch == arch {
			return matchYes
		}
		return matchNo
	}
	if nativeArch == nil {
		all := 0
		for candidate := range arches {
			if candidate == "all" {
				all++
			}
		}
		if all == 1 {
			if arch == "all" {
				return matchYes
			}
			return matchNo
		}
		return matchUnresolved
	}
	eligible := make([]string, 0, 2)
	for candidate := range arches {
		if candidate == *nativeArch || candidate == "all" {
			eligible = append(eligible, candidate)
		}
	}
	if len(eligible) > 1 {
		return matchAmbiguous
	}
	if len(eligible) == 0 {
		return matchNo
	}
	if eligible[0] == arch {
		return matchYes
	}
	return matchNo
}

type candidateEntry struct {
	row         PackageRow
	conflicting bool
}

// NormalizePackageCandidates dedupes identical rows, keeps conflicting
// versions as one unknown candidate, and sorts by key bytewise.
func NormalizePackageCandidates(observation *PackageObservation) NormalizedPackageSet {
	nativeArch := observation.NativeArch
	byKey := make(map[string]*candidateEntry)
	duplicateConflict := false
	for _, row := range observation.Rows {
		if !validPackageName(row.Name) {
			continue
		}
		if row.Arch != "" && !validPackageArch(row.Arch) {
			continue
		}
		var arch *string
		if row.Arch != "" {
			value := row.Arch
			arch = &value
		}
		key := packageKey(row.Name, arch, nativeArch)
		existing := byKey[key]
		if existing == nil {
			byKey[key] = &candidateEntry{row: row}
			continue
		}
		if existing.row.FromVersion != row.FromVersion || existing.row.ToVersion != row.ToVersion {
			existing.conflicting = true
			duplicateConflict = true
		}
	}
	archesByName := make(map[string]map[string]bool)
	for _, entry := range byKey {
		arch := entry.row.Arch
		if arch == "" {
			if nativeArch != nil && *nativeArch != "" {
				arch = *nativeArch
			} else {
				arch = "unknown"
			}
		}
		if archesByName[entry.row.Name] == nil {
			archesByName[entry.row.Name] = make(map[string]bool)
		}
		archesByName[entry.row.Name][arch] = true
	}
	anyAmbiguous := false
	anyUnresolved := false
	candidates := make([]NormalizedPackageCandidate, 0, len(byKey))
	for _, entry := range byKey {
		row := entry.row
		arch := row.Arch
		if arch == "" {
			if nativeArch != nil && *nativeArch != "" {
				arch = *nativeArch
			} else {
				arch = "unknown"
			}
		}
		arches := archesByName[row.Name]
		held := false
		var simVersion *string
		simMatched := false
		ambiguous := false
		unresolved := false
		for _, fact := range observation.Holds {
			match := matchPolicyFact(fact, row.Name, arch, nativeArch, arches)
			if match == matchYes {
				held = true
			}
			if match == matchAmbiguous {
				ambiguous = true
			}
			if match == matchUnresolved {
				unresolved = true
			}
		}
		for _, fact := range observation.Simulation {
			match := matchPolicyFact(PackageNameArch{Name: fact.Name, Arch: fact.Arch}, row.Name, arch, nativeArch, arches)
			if match == matchYes {
				simMatched = true
				simVersion = fact.Version
			}
			if match == matchAmbiguous {
				ambiguous = true
			}
			if match == matchUnresolved {
				unresolved = true
			}
		}
		if ambiguous {
			anyAmbiguous = true
		}
		if unresolved {
			anyUnresolved = true
		}
		selected := simMatched && simVersion != nil && *simVersion == row.ToVersion
		heldSelected := held && selected
		unresolvedEvidence := observation.Holds == nil || observation.Simulation == nil || ambiguous || unresolved
		reason := ReasonDeferredUnknown
		if entry.conflicting || unresolvedEvidence || heldSelected {
			reason = ReasonUnknown
		} else if held {
			reason = ReasonHeld
		} else if selected {
			reason = ReasonSelectedNow
		}
		var archPtr *string
		if row.Arch != "" {
			value := row.Arch
			archPtr = &value
		}
		candidates = append(candidates, NormalizedPackageCandidate{
			Key: packageKey(row.Name, archPtr, nativeArch), Name: row.Name, Arch: arch,
			FromVersion: row.FromVersion, ToVersion: row.ToVersion, Security: row.Security,
			Held: held, SelectedNow: reason == ReasonSelectedNow, Conflict: entry.conflicting || heldSelected,
			Reason: reason,
		})
	}
	sort.SliceStable(candidates, func(i, j int) bool { return strings.Compare(candidates[i].Key, candidates[j].Key) < 0 })
	return NormalizedPackageSet{
		Candidates:        candidates,
		DuplicateConflict: duplicateConflict,
		SelectionKnown: observation.Children.Holds.OK && observation.Children.Simulation.OK &&
			observation.Holds != nil && observation.Simulation != nil && !anyAmbiguous && !anyUnresolved,
	}
}

// PackageCounts is the complete-count projection; selection counters are null
// when selection is unknown.
type PackageCounts struct {
	Total       int  `json:"total"`
	Shown       int  `json:"shown"`
	Remainder   int  `json:"remainder"`
	SelectedNow *int `json:"selectedNow"`
	Held        *int `json:"held"`
	Deferred    *int `json:"deferred"`
	Unknown     *int `json:"unknown"`
}

// PackagesSection is the /api/environment?section=packages payload.
type PackagesSection struct {
	ObservedAt string                       `json:"observedAt"`
	LastGoodAt *string                      `json:"lastGoodAt"`
	State      string                       `json:"state"`
	Candidates []NormalizedPackageCandidate `json:"candidates"`
	Counts     *PackageCounts               `json:"counts"`
	Truncated  bool                         `json:"truncated"`
	Warnings   []PackageWarning             `json:"warnings"`
}

const maxPackageRows = 500

func formatTimePtr(t *time.Time) *string {
	if t == nil {
		return nil
	}
	value := core.FormatTS(*t)
	return &value
}

// BuildPackageSection maps an observation onto the complete wire object.
func BuildPackageSection(observation *PackageObservation) PackagesSection {
	warnings := append([]PackageWarning{}, observation.Warnings...)
	if observation.State == "failed" && len(observation.Rows) == 0 {
		return PackagesSection{
			ObservedAt: core.FormatTS(observation.ObservedAt), LastGoodAt: formatTimePtr(observation.LastGoodAt),
			State: "unavailable", Candidates: []NormalizedPackageCandidate{}, Counts: nil, Truncated: false, Warnings: warnings,
		}
	}
	normalized := NormalizePackageCandidates(observation)
	truncated := len(normalized.Candidates) > maxPackageRows
	shown := normalized.Candidates
	if truncated {
		shown = shown[:maxPackageRows]
	}
	totalKnown := len(normalized.Candidates) > 0 || observation.Children.Candidates.OK ||
		observation.Children.Candidates.LastGoodAt != nil
	var counts *PackageCounts
	if totalKnown {
		selectedNow, held, deferred, unknown := 0, 0, 0, 0
		for _, candidate := range normalized.Candidates {
			switch candidate.Reason {
			case ReasonSelectedNow:
				selectedNow++
			case ReasonHeld:
				held++
			case ReasonDeferredUnknown:
				deferred++
			default:
				unknown++
			}
		}
		counts = &PackageCounts{
			Total: len(normalized.Candidates), Shown: len(shown), Remainder: len(normalized.Candidates) - len(shown),
			Unknown: &unknown,
		}
		if normalized.SelectionKnown {
			counts.SelectedNow = &selectedNow
			counts.Held = &held
			counts.Deferred = &deferred
		}
	}
	hasConflict := false
	for _, candidate := range normalized.Candidates {
		if candidate.Conflict {
			hasConflict = true
			break
		}
	}
	state := "partial"
	if observation.State == "ok" && len(warnings) == 0 && !hasConflict && !normalized.DuplicateConflict && !truncated {
		state = "ok"
	}
	return PackagesSection{
		ObservedAt: core.FormatTS(observation.ObservedAt), LastGoodAt: formatTimePtr(observation.LastGoodAt),
		State: state, Candidates: shown, Counts: counts, Truncated: truncated, Warnings: warnings,
	}
}

// LookPathFunc is the injectable PATH probe.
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
