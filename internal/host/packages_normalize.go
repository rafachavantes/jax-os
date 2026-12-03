package host

import (
	"sort"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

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
