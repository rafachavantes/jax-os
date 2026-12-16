package db

import (
	"sort"

	"github.com/rafachavantes/jax-os/internal/core"
)

type runRef struct {
	project string
	runID   string
}

func runBindingKey(project, runID string) string { return project + "\x00" + runID }

func seatCallers(seat HubSessionSeat, panes []HubPane) []string {
	if seat.SessionID == nil {
		return nil
	}
	if seat.Transport == "codex" {
		return []string{"codex"}
	}
	keys := make(map[string]struct{}, len(seat.Panes))
	for _, ref := range seat.Panes {
		keys[core.PaneKey(ref.Pane, ref.TmuxIncarnation)] = struct{}{}
	}
	runtimes := make(map[string]struct{})
	for _, pane := range panes {
		if _, ok := keys[core.PaneKey(pane.Pane, pane.TmuxIncarnation)]; !ok {
			continue
		}
		if pane.Runtime != "unknown" {
			runtimes[pane.Runtime] = struct{}{}
		}
	}
	if len(runtimes) != 1 {
		return nil
	}
	out := make([]string, 0, 1)
	for runtime := range runtimes {
		out = append(out, runtime)
	}
	return out
}

func callerEvidenceComplete(caller string, tmuxSourceOK bool, codexSource string) bool {
	if !tmuxSourceOK {
		return false
	}
	return caller == "claude" || (codexSource != "failed" && codexSource != "truncated")
}

func callerOfRow(row runRow) *string {
	if raw, ok := row.Payload["caller"].(string); ok && (raw == "claude" || raw == "codex") {
		return &raw
	}
	return nil
}

func containsCaller(callers []string, caller string) bool {
	for _, candidate := range callers {
		if candidate == caller {
			return true
		}
	}
	return false
}

type seatEntry struct {
	project string
	seat    HubSessionSeat
	callers []string
}

func collectSeatEntries(
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	panesByProject map[string][]HubPane,
) []seatEntry {
	seats := make([]seatEntry, 0)
	for _, project := range projects {
		for _, seat := range seatsByProject[project] {
			if seat.SessionID == nil {
				continue
			}
			seats = append(seats, seatEntry{project: project, seat: seat, callers: seatCallers(seat, panesByProject[project])})
		}
	}
	return seats
}

type runBindingIndex struct {
	byOwner              map[string][]runRef
	byDestination        map[string][]boundOwner
	unknownByDestination map[string]bool
	unknownRuns          map[string]struct{}
}

func newRunBindingIndex() *runBindingIndex {
	return &runBindingIndex{
		byOwner:              make(map[string][]runRef),
		byDestination:        make(map[string][]boundOwner),
		unknownByDestination: make(map[string]bool),
		unknownRuns:          make(map[string]struct{}),
	}
}

func (index *runBindingIndex) markUnknown(dest, runID string) {
	index.unknownByDestination[dest] = true
	if runID != "" {
		index.unknownRuns[runBindingKey(dest, runID)] = struct{}{}
	}
}

type bindCandidate struct {
	row     runRow
	runID   string
	session *string
	caller  *string
}

func buildBaseRunBindings(
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	panesByProject map[string][]HubPane,
	sel *hubRunSelection,
	tmuxSourceOK bool,
	codexSource string,
) *runBindingIndex {
	index := newRunBindingIndex()
	seats := collectSeatEntries(projects, seatsByProject, panesByProject)
	type seatCallerKey struct{ session, caller string }
	seatsBySessionCaller := make(map[seatCallerKey][]seatEntry)
	for _, seat := range seats {
		if seat.seat.SessionID == nil {
			continue
		}
		for _, caller := range seat.callers {
			key := seatCallerKey{session: *seat.seat.SessionID, caller: caller}
			seatsBySessionCaller[key] = append(seatsBySessionCaller[key], seat)
		}
	}
	completed := append([]hubBindingCandidate{}, sel.completedList...)
	sort.SliceStable(completed, func(i, j int) bool {
		if completed[i].Project != completed[j].Project {
			return completed[i].Project < completed[j].Project
		}
		if completed[i].Session != completed[j].Session {
			return completed[i].Session < completed[j].Session
		}
		return completed[i].Caller < completed[j].Caller
	})
	completedByProject := make(map[string][]hubBindingCandidate)
	for _, candidate := range completed {
		completedByProject[candidate.Project] = append(completedByProject[candidate.Project], candidate)
	}
	for _, dest := range projects {
		local := make(map[string]struct{})
		for _, seat := range seatsByProject[dest] {
			if seat.SessionID != nil {
				local[*seat.SessionID] = struct{}{}
			}
		}
		rows := make([]bindCandidate, 0)
		for _, row := range sel.activeByProject[dest] {
			runID := ""
			if row.RunID != nil {
				runID = *row.RunID
			}
			rows = append(rows, bindCandidate{
				row: row, runID: runID, session: row.HarnessSession, caller: callerOfRow(row),
			})
		}
		for _, candidate := range completedByProject[dest] {
			if candidate.StartRow == nil {
				continue
			}
			rows = append(rows, bindCandidate{
				row: *candidate.StartRow, runID: candidate.RunID,
				session: candidate.StartRow.HarnessSession, caller: callerOfRow(*candidate.StartRow),
			})
		}
		for _, entry := range rows {
			if entry.caller == nil || entry.session == nil {
				continue
			}
			if _, isLocal := local[*entry.session]; isLocal {
				continue
			}
			if !callerEvidenceComplete(*entry.caller, tmuxSourceOK, codexSource) {
				index.markUnknown(dest, entry.runID)
				continue
			}
			matches := make([]seatEntry, 0)
			for _, candidateSeat := range seatsBySessionCaller[seatCallerKey{session: *entry.session, caller: *entry.caller}] {
				if candidateSeat.project == dest {
					continue
				}
				matches = append(matches, candidateSeat)
			}
			if len(matches) == 0 {
				continue
			}
			if len(matches) > 1 {
				index.markUnknown(dest, entry.runID)
				continue
			}
			owner := matches[0]
			owners := index.byDestination[dest]
			found := false
			for i := range owners {
				if owners[i].session == *owner.seat.SessionID {
					for _, caller := range owner.callers {
						if !containsCaller(owners[i].callers, caller) {
							owners[i].callers = append(owners[i].callers, caller)
						}
					}
					found = true
					break
				}
			}
			if !found {
				owners = append(owners, boundOwner{session: *owner.seat.SessionID, callers: append([]string{}, owner.callers...)})
			}
			index.byDestination[dest] = owners
			if entry.runID != "" {
				index.byOwner[*owner.seat.SessionID] = append(index.byOwner[*owner.seat.SessionID], runRef{project: dest, runID: entry.runID})
			}
		}
	}
	return index
}

func resultOwnershipUnknown(
	candidate *hubLastRunCandidate,
	dest string,
	local map[string]struct{},
	owners []boundOwner,
	seats []seatEntry,
	tmuxSourceOK bool,
	codexSource string,
) bool {
	if candidate == nil || candidate.StartRow == nil {
		return false
	}
	start := candidate.StartRow
	caller := callerOfRow(*start)
	if caller == nil || start.HarnessSession == nil {
		return false
	}
	session := *start.HarnessSession
	if _, isLocal := local[session]; isLocal {
		return false
	}
	for _, owner := range owners {
		if owner.session == session && containsCaller(owner.callers, *caller) {
			return false
		}
	}
	if !callerEvidenceComplete(*caller, tmuxSourceOK, codexSource) {
		return true
	}
	count := 0
	for _, seat := range seats {
		if seat.project == dest || seat.seat.SessionID == nil || *seat.seat.SessionID != session {
			continue
		}
		if containsCaller(seat.callers, *caller) {
			count++
		}
	}
	return count > 1
}

func finalizeRunBindingUnknowns(
	index *runBindingIndex,
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	sel *hubRunSelection,
	panesByProject map[string][]HubPane,
	tmuxSourceOK bool,
	codexSource string,
) {
	if tmuxSourceOK && codexSource != "failed" && codexSource != "truncated" {
		return
	}
	seats := collectSeatEntries(projects, seatsByProject, panesByProject)
	for _, dest := range projects {
		owners := index.byDestination[dest]
		local := make(map[string]struct{})
		for _, seat := range seatsByProject[dest] {
			if seat.SessionID != nil {
				local[*seat.SessionID] = struct{}{}
			}
		}
		openSessions := localSessions(seatsByProject[dest])
		unowned := sel.unownedLastRunCandidate(dest, openSessions, owners)
		unlinked := sel.unlinkedLastRun[dest]
		for _, candidate := range []*hubLastRunCandidate{unowned, unlinked} {
			if candidate == nil {
				continue
			}
			if resultOwnershipUnknown(candidate, dest, local, owners, seats, tmuxSourceOK, codexSource) {
				index.markUnknown(dest, candidate.RunID)
			}
		}
	}
}
