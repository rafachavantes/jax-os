package db

import (
	"sort"

	"github.com/rafachavantes/jax-os/internal/core"
)

// codexBindingGuard validates a verified terminal binding against a complete
// native Codex snapshot and its unique matching root thread.
type codexBindingGuard struct {
	complete bool
	codex    *core.CodexSnapshot
	loaded   map[string]struct{}
}

func newCodexBindingGuard(codex *core.CodexSnapshot, codexSource string, tmuxSourceOK bool) codexBindingGuard {
	if !tmuxSourceOK || codexSource != "ok" || codex == nil || !codex.Ok || codex.Truncated || codex.LoadedThreadIDs == nil {
		return codexBindingGuard{}
	}
	loaded := make(map[string]struct{}, len(codex.LoadedThreadIDs))
	for _, id := range codex.LoadedThreadIDs {
		if !core.UUIDRe.MatchString(id) {
			return codexBindingGuard{}
		}
		if _, duplicate := loaded[id]; duplicate {
			return codexBindingGuard{}
		}
		loaded[id] = struct{}{}
	}
	return codexBindingGuard{complete: true, codex: codex, loaded: loaded}
}

func (g codexBindingGuard) root(id string, binding core.CodexTerminalBinding) (core.CodexThread, bool) {
	if !g.complete || !core.UUIDRe.MatchString(id) || binding.Project == "" {
		return core.CodexThread{}, false
	}
	if !core.PaneRe.MatchString(binding.Terminal.Pane) || !core.IncarnationRe.MatchString(binding.Terminal.TmuxIncarnation) {
		return core.CodexThread{}, false
	}
	if _, loaded := g.loaded[id]; !loaded {
		return core.CodexThread{}, false
	}
	roots := make([]core.CodexThread, 0, 1)
	for _, thread := range g.codex.Threads {
		if thread.ThreadID == id {
			roots = append(roots, thread)
		}
	}
	if len(roots) != 1 {
		return core.CodexThread{}, false
	}
	root := roots[0]
	if root.Owner == nil || *root.Owner == "" || *root.Owner != binding.Project {
		return core.CodexThread{}, false
	}
	if !isCodexThreadSourceAccepted(root.Source) || !isCodexThreadStatusAccepted(root.Status) {
		return core.CodexThread{}, false
	}
	return root, true
}

func isCodexThreadSourceAccepted(source string) bool {
	return source == "cli" || source == "vscode" || source == "appServer"
}

func isCodexThreadStatusAccepted(status string) bool {
	return status == "active" || status == "idle"
}

func preEventCodexSessions(
	project string,
	statusMtimes map[string]string,
	guard codexBindingGuard,
	terminals map[string]core.CodexTerminalBinding,
	existingSessions []HubCodexSession,
	existingSeats []HubSessionSeat,
) []HubCodexSession {
	if _, scanned := statusMtimes[project]; !scanned || !guard.complete {
		return nil
	}
	existing := make(map[string]struct{}, len(existingSessions)+len(existingSeats))
	for _, session := range existingSessions {
		existing[session.ThreadID] = struct{}{}
	}
	for _, seat := range existingSeats {
		if seat.SessionID != nil {
			existing[*seat.SessionID] = struct{}{}
		}
	}
	ids := make([]string, 0, len(terminals))
	for id := range terminals {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	result := make([]HubCodexSession, 0)
	for _, id := range ids {
		binding := terminals[id]
		if binding.Project != project {
			continue
		}
		if _, exists := existing[id]; exists {
			continue
		}
		root, ok := guard.root(id, binding)
		if !ok {
			continue
		}
		activeFlags := make([]string, 0, len(root.ActiveFlags))
		activeFlags = append(activeFlags, root.ActiveFlags...)
		attention := false
		working := false
		if root.Status == "active" {
			for _, flag := range root.ActiveFlags {
				if flag == "waitingOnApproval" || flag == "waitingOnUserInput" {
					attention = true
					break
				}
			}
			working = !attention
		}
		terminal := binding.Terminal
		result = append(result, HubCodexSession{
			ThreadID: id, Status: root.Status, ActiveFlags: activeFlags, SourceOk: true,
			Working: working, Attention: attention, PendingAttention: false, RunInFlight: false,
			Capsule: nil, LastEventTs: nil, SubagentCount: 0, Terminal: &terminal, PreEvent: true,
		})
		existing[id] = struct{}{}
	}
	return result
}

func codexNativeIdle(codex *core.CodexSnapshot, id string) bool {
	if codex == nil || !codex.Ok || codex.Truncated || codex.LoadedThreadIDs == nil {
		return false
	}
	status := ""
	matches := 0
	for _, thread := range codex.Threads {
		if thread.ThreadID != id {
			continue
		}
		matches++
		status = thread.Status
	}
	return matches == 1 && status == "idle"
}

func seatHasActiveWork(seat HubSessionSeat) bool {
	return seat.Activity.ActiveRun != nil || len(seat.Activity.ActiveRuns) > 0
}

func applyCodexDepartures(
	codexResult CodexSessionsResult,
	split *HubSessionSplit,
	departures map[string]bool,
	guard codexBindingGuard,
	codex *core.CodexSnapshot,
) (CodexSessionsResult, *HubSessionSplit) {
	if len(departures) == 0 || !guard.complete {
		return codexResult, split
	}
	remove := make(map[string]bool)
	retained := make(map[string]bool)
	for i := range codexResult.Sessions {
		session := &codexResult.Sessions[i]
		if !departures[session.ThreadID] || !codexNativeIdle(codex, session.ThreadID) {
			continue
		}
		hasWork := session.RunInFlight
		if split != nil {
			for _, seat := range split.Seats {
				if seat.SessionID != nil && *seat.SessionID == session.ThreadID && seatHasActiveWork(seat) {
					hasWork = true
					break
				}
			}
		}
		if hasWork {
			retained[session.ThreadID] = true
			session.Capsule = nil
			session.PendingAttention = false
			session.Working = false
			session.Attention = false
			continue
		}
		remove[session.ThreadID] = true
	}
	if len(remove) == 0 && len(retained) == 0 {
		return codexResult, split
	}
	if len(remove) > 0 {
		filtered := make([]HubCodexSession, 0, len(codexResult.Sessions))
		for _, session := range codexResult.Sessions {
			if remove[session.ThreadID] {
				continue
			}
			filtered = append(filtered, session)
		}
		codexResult.Sessions = filtered
		if split != nil {
			seats := make([]HubSessionSeat, 0, len(split.Seats))
			for _, seat := range split.Seats {
				if seat.Transport == "codex" && seat.SessionID != nil && remove[*seat.SessionID] {
					continue
				}
				seats = append(seats, seat)
			}
			split.Seats = seats
			if len(split.Seats) == 0 && split.Unlinked.ActiveRun == nil && len(split.Unlinked.ActiveRuns) == 0 {
				split = nil
			}
		}
	}
	return codexResult, split
}
