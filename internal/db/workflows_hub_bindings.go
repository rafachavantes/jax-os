package db

import (
	"context"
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

func buildRunBindings(
	ctx context.Context,
	reader *DbReader,
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	panesByProject map[string][]HubPane,
	tmuxSourceOK bool,
	codexSource string,
) *runBindingIndex {
	index := &runBindingIndex{
		byOwner:              make(map[string][]runRef),
		byDestination:        make(map[string][]boundOwner),
		unknownByDestination: make(map[string]bool),
		unknownRuns:          make(map[string]struct{}),
	}
	seats := make([]seatEntry, 0)
	for _, project := range projects {
		for _, seat := range seatsByProject[project] {
			if seat.SessionID == nil {
				continue
			}
			seats = append(seats, seatEntry{project: project, seat: seat, callers: seatCallers(seat, panesByProject[project])})
		}
	}
	markUnknown := func(dest, runID string) {
		index.unknownByDestination[dest] = true
		if runID != "" {
			index.unknownRuns[runBindingKey(dest, runID)] = struct{}{}
		}
	}
	for _, dest := range projects {
		local := make(map[string]struct{})
		for _, seat := range seatsByProject[dest] {
			if seat.SessionID != nil {
				local[*seat.SessionID] = struct{}{}
			}
		}
		type candidate struct {
			row     runRow
			runID   string
			session *string
			caller  *string
		}
		rows := make([]candidate, 0)
		active, err := unfinishedRunStartedRows(ctx, reader, dest, nil)
		if err != nil {
			continue
		}
		for _, row := range active {
			runID := ""
			if row.RunID != nil {
				runID = *row.RunID
			}
			session := row.HarnessSession
			rows = append(rows, candidate{row: row, runID: runID, session: session, caller: callerOfRow(row)})
		}
		for _, owner := range seats {
			if owner.project == dest || owner.seat.SessionID == nil {
				continue
			}
			for _, caller := range owner.callers {
				result, err := sessionResultCandidate(ctx, reader, dest, *owner.seat.SessionID, []string{caller})
				if err != nil || result == nil || result.RunID == nil {
					continue
				}
				start, err := latestStartRowFor(ctx, reader, dest, *result.RunID)
				if err != nil || start == nil || start.HarnessSession == nil || *start.HarnessSession != *owner.seat.SessionID {
					continue
				}
				rows = append(rows, candidate{
					row: *start, runID: *result.RunID, session: start.HarnessSession, caller: callerOfRow(*start),
				})
			}
		}
		for _, entry := range rows {
			if entry.caller == nil || entry.session == nil {
				continue
			}
			if _, isLocal := local[*entry.session]; isLocal {
				continue
			}
			if !callerEvidenceComplete(*entry.caller, tmuxSourceOK, codexSource) {
				markUnknown(dest, entry.runID)
				continue
			}
			matches := make([]seatEntry, 0)
			for _, candidateSeat := range seats {
				if candidateSeat.project == dest {
					continue
				}
				if candidateSeat.seat.SessionID == nil || *candidateSeat.seat.SessionID != *entry.session {
					continue
				}
				if containsCaller(candidateSeat.callers, *entry.caller) {
					matches = append(matches, candidateSeat)
				}
			}
			if len(matches) == 0 {
				continue
			}
			if len(matches) > 1 {
				markUnknown(dest, entry.runID)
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
		if !tmuxSourceOK || codexSource == "failed" || codexSource == "truncated" {
			owners := index.byDestination[dest]
			openSessions := make([]string, 0, len(local))
			for session := range local {
				openSessions = append(openSessions, session)
			}
			sort.Strings(openSessions)
			unowned, err := unownedLastRunFor(ctx, reader, dest, nil, openSessions, owners)
			if err != nil {
				continue
			}
			unlinkedLast, err := lastRunFor(ctx, reader, dest, nil, &runScope{kind: "unlinked", openSessions: openSessions, boundOwners: owners})
			if err != nil {
				continue
			}
			for _, result := range []*HubLastRun{unowned, unlinkedLast} {
				if result == nil {
					continue
				}
				unknown, err := resultOwnershipUnknown(ctx, reader, dest, result.RunID, local, owners, seats, tmuxSourceOK, codexSource)
				if err == nil && unknown {
					markUnknown(dest, result.RunID)
				}
			}
		}
	}
	return index
}

func resultOwnershipUnknown(
	ctx context.Context,
	reader *DbReader,
	dest, runID string,
	local map[string]struct{},
	owners []boundOwner,
	seats []seatEntry,
	tmuxSourceOK bool,
	codexSource string,
) (bool, error) {
	start, err := latestStartRowFor(ctx, reader, dest, runID)
	if err != nil || start == nil {
		return false, err
	}
	caller := callerOfRow(*start)
	if caller == nil || start.HarnessSession == nil {
		return false, nil
	}
	session := *start.HarnessSession
	if _, isLocal := local[session]; isLocal {
		return false, nil
	}
	for _, owner := range owners {
		if owner.session == session && containsCaller(owner.callers, *caller) {
			return false, nil
		}
	}
	if !callerEvidenceComplete(*caller, tmuxSourceOK, codexSource) {
		return true, nil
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
	return count > 1, nil
}
