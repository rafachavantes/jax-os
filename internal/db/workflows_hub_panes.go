package db

import (
	"context"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

func runtimeFromEmitter(emitter string) string {
	switch {
	case strings.HasPrefix(emitter, "claude-"):
		return "claude"
	case strings.HasPrefix(emitter, "codex-"):
		return "codex"
	case strings.HasPrefix(emitter, "agy-"):
		return "agy"
	}
	return "unknown"
}

func paneAgentChanged(emitter, command string) bool {
	switch runtimeFromEmitter(emitter) {
	case "claude":
		return isCodexCommand(command) || isAgyCommand(command)
	case "agy":
		return isCodexCommand(command) || isClaudeCommand(command)
	default:
		return false
	}
}

func GetProjectPanes(
	ctx context.Context,
	reader *DbReader,
	project string,
	live LiveSnapshot,
	nowMs int64,
	isAlive func(session string, eventID int64) bool,
	currentByPaneKey map[string]string,
) ([]HubPane, error) {
	var panes []HubPane
	err := withHubSnapshot(ctx, reader, func(s *hubSnapshot) error {
		evidence, err := loadHubSessionEvidence(s, []string{project}, live, nil, nowMs, currentByPaneKey, true, false)
		if err != nil {
			return err
		}
		panes = evidence.panesForProject(project, isAlive)
		return nil
	})
	return panes, err
}

// nativeAgyCount selects a verified native observation for the current live
// pane, independent of the latest lifecycle event's harness. A projectless
// zero observation is a startup clear and wins over any event fallback.
func nativeAgyCount(live LiveSnapshot, project string, ref PaneRef, isCurrent bool) (int, bool) {
	if !isCurrent || live.Incarnation == nil || ref.TmuxIncarnation != *live.Incarnation {
		return 0, false
	}
	if live.PaneDead[ref.Pane] {
		return 0, false
	}
	observation, ok := live.AgyStatuses[core.PaneKey(ref.Pane, ref.TmuxIncarnation)]
	if !ok {
		return 0, false
	}
	if observation.ConversationID == "" {
		return 0, true
	}
	if observation.Project != project {
		return 0, false
	}
	return observation.RunningCount, true
}

func codexSessionOpen(session HubCodexSession) bool {
	return session.SourceOk && session.Status != "notLoaded" && session.Status != "systemError" && session.Status != "unknown"
}

func paneOrder(a, b HubPane) bool {
	sessionA, sessionB := "", ""
	if a.Session != nil {
		sessionA = *a.Session
	}
	if b.Session != nil {
		sessionB = *b.Session
	}
	if sessionA != sessionB {
		return sessionA < sessionB
	}
	numA, errA := strconv.Atoi(strings.TrimPrefix(a.Pane, "%"))
	numB, errB := strconv.Atoi(strings.TrimPrefix(b.Pane, "%"))
	if errA == nil && errB == nil && numA != numB {
		return numA < numB
	}
	if a.Pane != b.Pane {
		return a.Pane < b.Pane
	}
	return a.TmuxIncarnation < b.TmuxIncarnation
}

// SessionSeats groups live panes by the agent session they host, then adds
// every loaded native Codex thread, in a pure identity order.
func SessionSeats(panes []HubPane, codexSessions []HubCodexSession) []HubSessionSeat {
	seats := make([]HubSessionSeat, 0)
	bySession := make(map[string]int)
	livePanes := make([]HubPane, 0, len(panes))
	for _, pane := range panes {
		if pane.Live {
			livePanes = append(livePanes, pane)
		}
	}
	sort.SliceStable(livePanes, func(i, j int) bool { return paneOrder(livePanes[i], livePanes[j]) })
	for _, pane := range livePanes {
		ref := PaneRef{Pane: pane.Pane, TmuxIncarnation: pane.TmuxIncarnation}
		if pane.HarnessSession != nil {
			if index, ok := bySession[*pane.HarnessSession]; ok {
				seats[index].Panes = append(seats[index].Panes, ref)
				continue
			}
			bySession[*pane.HarnessSession] = len(seats)
			seats = append(seats, HubSessionSeat{SessionID: pane.HarnessSession, Transport: "tmux", Panes: []PaneRef{ref}})
			continue
		}
		seats = append(seats, HubSessionSeat{SessionID: nil, Transport: "tmux", Panes: []PaneRef{ref}})
	}
	codexOpen := make([]HubCodexSession, 0)
	for _, session := range codexSessions {
		if codexSessionOpen(session) {
			codexOpen = append(codexOpen, session)
		}
	}
	sort.SliceStable(codexOpen, func(i, j int) bool { return codexOpen[i].ThreadID < codexOpen[j].ThreadID })
	for _, session := range codexOpen {
		if _, exists := bySession[session.ThreadID]; exists {
			continue
		}
		id := session.ThreadID
		bySession[id] = len(seats)
		seats = append(seats, HubSessionSeat{SessionID: &id, Transport: "codex", Panes: []PaneRef{}})
	}
	return seats
}

func paneCommandBase(cmd string) string { return strings.ToLower(filepath.Base(cmd)) }

func isAgyCommand(cmd string) bool { return paneCommandBase(cmd) == "agy" }

func isClaudeCommand(cmd string) bool {
	base := paneCommandBase(cmd)
	return base == "claude" || strings.HasPrefix(base, "claude")
}

func isCodexCommand(cmd string) bool {
	base := paneCommandBase(cmd)
	return base == "codex" || strings.HasPrefix(base, "codex")
}
