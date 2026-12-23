package workflow

import (
	"sync"

	"github.com/rafachavantes/jax-os/internal/core"
)

type codexPresenceEntry struct {
	pane             string
	incarnation      string
	departed         bool
	detachedIdleSeen bool
}

// CodexPresence observes verified Codex terminal bindings across complete live
// reads and reports which previously bound conversations have left their pane.
// Its zero value is ready to use; one instance belongs to each HTTP server.
type CodexPresence struct {
	mu      sync.Mutex
	entries map[string]*codexPresenceEntry
}

// Observe records one live observation and returns a fresh set of thread UUIDs
// whose departure from their tracked pane is confirmed. Incomplete or failed
// observations leave the stored evidence unchanged.
func (p *CodexPresence) Observe(
	snapshot *core.CodexSnapshot,
	rows []core.CodexTerminalObservation,
	tmuxOK bool,
	bindings map[string]core.CodexTerminalBinding,
) map[string]bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.entries == nil {
		p.entries = make(map[string]*codexPresenceEntry)
	}
	if !codexPresenceComplete(snapshot, rows, tmuxOK) {
		return p.departedSet()
	}
	loaded := make(map[string]struct{}, len(snapshot.LoadedThreadIDs))
	for _, id := range snapshot.LoadedThreadIDs {
		loaded[id] = struct{}{}
	}
	for id := range p.entries {
		if _, ok := loaded[id]; !ok {
			delete(p.entries, id)
		}
	}
	for id, binding := range bindings {
		if _, ok := loaded[id]; !ok {
			continue
		}
		p.entries[id] = &codexPresenceEntry{
			pane:        binding.Terminal.Pane,
			incarnation: binding.Terminal.TmuxIncarnation,
		}
	}
	statuses := codexThreadStatuses(snapshot)
	for id, entry := range p.entries {
		if _, bound := bindings[id]; bound {
			continue
		}
		status := statuses[id]
		if entry.departed && entry.detachedIdleSeen && status == "active" {
			delete(p.entries, id)
			continue
		}
		if !entry.departed && codexPresenceDeparted(entry, rows, bindings) {
			entry.departed = true
		}
		if entry.departed && status == "idle" {
			entry.detachedIdleSeen = true
		}
	}
	return p.departedSet()
}

func (p *CodexPresence) departedSet() map[string]bool {
	result := make(map[string]bool)
	for id, entry := range p.entries {
		if entry.departed {
			result[id] = true
		}
	}
	return result
}

func codexPresenceComplete(snapshot *core.CodexSnapshot, rows []core.CodexTerminalObservation, tmuxOK bool) bool {
	if !tmuxOK || snapshot == nil || !snapshot.Ok || snapshot.Truncated || snapshot.LoadedThreadIDs == nil {
		return false
	}
	seen := make(map[string]struct{}, len(snapshot.LoadedThreadIDs))
	for _, id := range snapshot.LoadedThreadIDs {
		if !core.UUIDRe.MatchString(id) {
			return false
		}
		if _, duplicate := seen[id]; duplicate {
			return false
		}
		seen[id] = struct{}{}
	}
	if len(rows) == 0 {
		return true
	}
	incarnation := rows[0].TmuxIncarnation
	for _, row := range rows {
		if row.TmuxIncarnation != incarnation {
			return false
		}
	}
	return core.IncarnationRe.MatchString(incarnation)
}

func codexThreadStatuses(snapshot *core.CodexSnapshot) map[string]string {
	result := make(map[string]string)
	ambiguous := make(map[string]bool)
	for _, thread := range snapshot.Threads {
		if _, seen := result[thread.ThreadID]; seen {
			ambiguous[thread.ThreadID] = true
			continue
		}
		result[thread.ThreadID] = thread.Status
	}
	for id := range ambiguous {
		delete(result, id)
	}
	return result
}

func codexPresenceDeparted(
	entry *codexPresenceEntry,
	rows []core.CodexTerminalObservation,
	bindings map[string]core.CodexTerminalBinding,
) bool {
	if len(rows) == 0 {
		return true
	}
	exactPanePresent := false
	for _, row := range rows {
		if row.Pane != entry.pane || row.TmuxIncarnation != entry.incarnation {
			continue
		}
		exactPanePresent = true
		if row.Dead {
			return true
		}
		if row.Command != "" && !IsCodexCommand(row.Command) {
			return true
		}
	}
	if !exactPanePresent {
		return true
	}
	for _, binding := range bindings {
		if binding.Terminal.Pane == entry.pane && binding.Terminal.TmuxIncarnation == entry.incarnation {
			return true
		}
	}
	return false
}
