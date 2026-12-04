package executions

import (
	"context"
	"net/url"
	"regexp"
	"strconv"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	MaxInspectionSelectors = 20
	MaxInspectionQuery     = 8 * 1024
)

type InspectionSelector struct {
	Destination  string
	RunID        string
	StartEventID *int64
}

var inspectionStartRe = regexp.MustCompile(`^[1-9][0-9]{0,15}$`)

// ParseInspectionSelectors validates the `r=<destination>|<runId>|<startEventId-or-empty>`
// grammar before any DB access.
func ParseInspectionSelectors(u *url.URL) ([]InspectionSelector, string) {
	if u == nil {
		return nil, "invalid selector"
	}
	if len(u.RawQuery)+1 > MaxInspectionQuery {
		return nil, "request too large"
	}
	values, err := url.ParseQuery(u.RawQuery)
	if err != nil {
		return nil, "invalid selector"
	}
	for key := range values {
		if key != "r" {
			return nil, "invalid selector"
		}
	}
	rawValues := values["r"]
	if len(rawValues) > MaxInspectionSelectors {
		return nil, "too many selectors"
	}
	selectors := make([]InspectionSelector, 0, len(rawValues))
	for _, value := range rawValues {
		parts := splitThree(value)
		if parts == nil {
			return nil, "invalid selector"
		}
		destination, runID, rawStart := parts[0], parts[1], parts[2]
		if !projectLabelRe.MatchString(destination) || !core.RunIDRe.MatchString(runID) {
			return nil, "invalid selector"
		}
		var startEventID *int64
		if rawStart != "" {
			if !inspectionStartRe.MatchString(rawStart) {
				return nil, "invalid selector"
			}
			value, err := strconv.ParseInt(rawStart, 10, 64)
			if err != nil || value > 9007199254740991 {
				return nil, "invalid selector"
			}
			startEventID = &value
		}
		selectors = append(selectors, InspectionSelector{Destination: destination, RunID: runID, StartEventID: startEventID})
	}
	return selectors, ""
}

func splitThree(value string) []string {
	first := -1
	second := -1
	for i := 0; i < len(value); i++ {
		if value[i] != '|' {
			continue
		}
		if first < 0 {
			first = i
		} else if second < 0 {
			second = i
		} else {
			return nil
		}
	}
	if first < 0 || second < 0 {
		return nil
	}
	return []string{value[:first], value[first+1 : second], value[second+1:]}
}

type CurrentRow struct {
	Outcome        string
	Terminal       bool
	FinishEventID  *int64
	FinishedAt     *string
	ContractStatus *string
	DurationMs     *int64
	Warnings       []string
}

type CurrentState struct {
	Destination      string
	RunID            string
	Row              *CurrentRow
	StartEventID     *int64
	FinishEventID    *int64
	AttemptStartedAt *string
	AttemptSession   *string
}

type CurrentLookup func(ctx context.Context, selectors []InspectionSelector) []CurrentState

type InspectionCurrent struct {
	Outcome        string   `json:"outcome"`
	Terminal       bool     `json:"terminal"`
	FinishEventID  *int64   `json:"finishEventId"`
	FinishedAt     *string  `json:"finishedAt"`
	ContractStatus *string  `json:"contractStatus"`
	DurationMs     *int64   `json:"durationMs"`
	Warnings       []string `json:"warnings"`
}

type InspectionRow struct {
	Destination      string             `json:"destination"`
	RunID            string             `json:"runId"`
	Branch           *string            `json:"branch"`
	BranchSource     *string            `json:"branchSource"`
	Report           *ArtifactLink      `json:"report"`
	Tests            *ArtifactLink      `json:"tests"`
	Observation      WorkerObservation  `json:"observation"`
	RefreshNeeded    bool               `json:"refreshNeeded"`
	Current          *InspectionCurrent `json:"current"`
	Warnings         []string           `json:"warnings"`
	ArtifactsChecked bool               `json:"artifactsChecked"`
}

type Deps struct {
	Now           func() time.Time
	Budget        *InspectionBudget
	ReposRoot     string
	GitProbe      GitProbe
	Tmux          func(context.Context) (string, error)
	Proc          ProcReader
	Realpath      func(string) (string, error)
	LauncherPath  string
	CurrentLookup CurrentLookup
}

func stateKey(destination, runID string) string { return destination + "/" + runID }

func currentOf(state *CurrentState) *InspectionCurrent {
	if state == nil || state.Row == nil {
		return nil
	}
	return &InspectionCurrent{
		Outcome: state.Row.Outcome, Terminal: state.Row.Terminal,
		FinishEventID: state.Row.FinishEventID, FinishedAt: state.Row.FinishedAt,
		ContractStatus: state.Row.ContractStatus, DurationMs: state.Row.DurationMs,
		Warnings: state.Row.Warnings,
	}
}

func refreshFor(selector InspectionSelector, state *CurrentState) bool {
	if state == nil || state.Row == nil {
		return false
	}
	liveStart := state.StartEventID
	if liveStart == nil && selector.StartEventID == nil {
		return false
	}
	if liveStart == nil || selector.StartEventID == nil {
		return true
	}
	return *liveStart != *selector.StartEventID
}

func lookupStates(ctx context.Context, deps Deps, selectors []InspectionSelector) []CurrentState {
	if deps.CurrentLookup == nil {
		return nil
	}
	return deps.CurrentLookup(ctx, selectors)
}

func databaseOnlyRows(ctx context.Context, selectors []InspectionSelector, deps Deps) []InspectionRow {
	states := lookupStates(ctx, deps, selectors)
	byRun := make(map[string]*CurrentState, len(states))
	for i := range states {
		byRun[stateKey(states[i].Destination, states[i].RunID)] = &states[i]
	}
	rows := make([]InspectionRow, 0, len(selectors))
	for _, selector := range selectors {
		state := byRun[stateKey(selector.Destination, selector.RunID)]
		rows = append(rows, InspectionRow{
			Destination: selector.Destination, RunID: selector.RunID,
			Observation:   WorkerObservation{Status: "not-checked"},
			RefreshNeeded: refreshFor(selector, state), Current: currentOf(state),
			Warnings: []string{},
		})
	}
	return rows
}

func artifactRows(ctx context.Context, selectors []InspectionSelector, states []CurrentState, childBudget *InspectionBudget, deps Deps) ([]struct{ Destination, RunID string }, []ExecutionArtifactFacts, map[string]ExecutionArtifactInternal) {
	resolved := make([]struct{ Destination, RunID string }, 0)
	for _, state := range states {
		if state.Row != nil {
			resolved = append(resolved, struct{ Destination, RunID string }{state.Destination, state.RunID})
		}
	}
	artifactDeps := ArtifactDeps{
		ReposRoot: deps.ReposRoot, Now: deps.Now, Budget: childBudget, GitProbe: deps.GitProbe,
		Realpath: deps.Realpath, Tmux: deps.Tmux, Proc: deps.Proc,
	}
	facts, internal := InspectArtifactsDetailed(ctx, resolved, artifactDeps)
	return resolved, facts, internal
}

func runPass(ctx context.Context, selectors []InspectionSelector, deps Deps, budget *InspectionBudget) ([]InspectionRow, error) {
	before := lookupStates(ctx, deps, selectors)
	_, facts, internal := artifactRows(ctx, selectors, before, budget, deps)
	factsByKey := make(map[string]ExecutionArtifactFacts, len(facts))
	for _, fact := range facts {
		factsByKey[ArtifactKey(fact.Destination, fact.RunID)] = fact
	}
	targets := make([]WorkerTarget, 0)
	for _, state := range before {
		if state.Row == nil || state.Row.Terminal {
			continue
		}
		internalFacts := internal[ArtifactKey(state.Destination, state.RunID)]
		target := WorkerTarget{
			Destination: state.Destination, RunID: state.RunID,
			StartEventID: state.StartEventID, StartTs: state.AttemptStartedAt,
			Session: state.AttemptSession, ManifestPath: internalFacts.ManifestPath, Repo: internalFacts.Repo,
		}
		targets = append(targets, target)
	}
	workerDeps := WorkerDeps{
		Tmux: deps.Tmux, Proc: deps.Proc, Realpath: deps.Realpath, Now: deps.Now,
		Budget: budget, LauncherPath: deps.LauncherPath,
	}
	observations := InspectWorkers(ctx, targets, workerDeps)
	after := lookupStates(ctx, deps, selectors)
	liveByRun := make(map[string]*CurrentState, len(after))
	for i := range after {
		liveByRun[stateKey(after[i].Destination, after[i].RunID)] = &after[i]
	}
	rows := make([]InspectionRow, 0, len(selectors))
	for _, selector := range selectors {
		state := liveByRun[stateKey(selector.Destination, selector.RunID)]
		refreshNeeded := refreshFor(selector, state)
		live := state != nil && state.Row != nil
		fact, hasFact := factsByKey[ArtifactKey(selector.Destination, selector.RunID)]
		if !hasFact {
			fact = emptyArtifactFacts(selector.Destination, selector.RunID, "root-unavailable")
		}
		observation := WorkerObservation{Status: "not-checked"}
		if live {
			if state.Row.Terminal || refreshNeeded {
				observation = WorkerObservation{Status: "not-checked"}
			} else {
				var target *WorkerTarget
				for i := range targets {
					if targets[i].Destination == selector.Destination && targets[i].RunID == selector.RunID {
						target = &targets[i]
						break
					}
				}
				if target != nil {
					if observed, ok := observations[WorkerKey(*target)]; ok {
						observation = observed
					} else {
						observation = WorkerObservation{Status: "unknown", Warning: "observation-timeout"}
					}
				}
			}
		}
		warnings := append([]string{}, fact.Warnings...)
		if observation.Warning != "" {
			warnings = append(warnings, observation.Warning)
		}
		rows = append(rows, InspectionRow{
			Destination: selector.Destination, RunID: selector.RunID,
			Branch: fact.Branch, BranchSource: fact.BranchSource, Report: fact.Report, Tests: fact.Tests,
			Observation: observation, RefreshNeeded: refreshNeeded, Current: currentOf(state),
			Warnings: warnings, ArtifactsChecked: true,
		})
	}
	return rows, nil
}
