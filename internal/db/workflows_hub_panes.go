package db

import (
	"context"
	"database/sql"
	"errors"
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

// isWorking = open turn AND the pane is live in the CURRENT snapshot with a
// matching incarnation.
func isWorking(ctx context.Context, reader *DbReader, ref PaneRef, live LiveSnapshot) (bool, error) {
	if _, ok := live.PaneIDs[ref.Pane]; !ok || live.Incarnation == nil || *live.Incarnation != ref.TmuxIncarnation {
		return false, nil
	}
	key := core.PaneKey(ref.Pane, ref.TmuxIncarnation)
	var startedID int64
	var startedEmitter string
	err := queryRowScan(ctx, reader,
		"SELECT id, emitter FROM workflow_events WHERE pane_key = ? AND type = 'turn-started' AND "+paneAgentFilter+" ORDER BY id DESC LIMIT 1",
		[]any{key}, &startedID, &startedEmitter)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	var stopped int
	err = queryRowScan(ctx, reader,
		"SELECT 1 FROM workflow_events WHERE pane_key = ? AND type = 'turn-stopped' AND "+paneAgentFilter+" AND id > ? LIMIT 1",
		[]any{key, startedID}, &stopped)
	if err == nil {
		return false, nil
	}
	if !errors.Is(err, sql.ErrNoRows) {
		return false, err
	}
	return !paneAgentChanged(startedEmitter, live.PaneCommands[ref.Pane]), nil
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
	type paneRow struct {
		pane, incarnation, lastEventTs, emitter string
	}
	rowsByKey := make(map[string]paneRow)
	order := make([]string, 0)
	err := queryRows(ctx, reader,
		`SELECT pane, tmux_incarnation, MAX(ts) AS lastEventTs, emitter
		 FROM workflow_events
		 WHERE project = ? AND pane IS NOT NULL AND tmux_incarnation IS NOT NULL AND `+paneAgentFilter+`
		 GROUP BY pane, tmux_incarnation ORDER BY lastEventTs DESC`,
		[]any{project}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row paneRow
				if err := rows.Scan(&row.pane, &row.incarnation, &row.lastEventTs, &row.emitter); err != nil {
					return err
				}
				key := core.PaneKey(row.pane, row.incarnation)
				if _, seen := rowsByKey[key]; !seen {
					order = append(order, key)
				}
				rowsByKey[key] = row
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	type sessionRow struct{ pane, incarnation, registeredAt string }
	sessionRows := make([]sessionRow, 0)
	err = queryRows(ctx, reader,
		"SELECT pane, tmux_incarnation, registered_at FROM workflow_sessions WHERE project = ?",
		[]any{project}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row sessionRow
				if err := rows.Scan(&row.pane, &row.incarnation, &row.registeredAt); err != nil {
					return err
				}
				sessionRows = append(sessionRows, row)
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	if live.Incarnation != nil {
		for _, row := range sessionRows {
			if row.incarnation != *live.Incarnation {
				continue
			}
			if _, present := live.PaneIDs[row.pane]; !present {
				continue
			}
			key := core.PaneKey(row.pane, row.incarnation)
			if _, exists := rowsByKey[key]; !exists {
				order = append(order, key)
				rowsByKey[key] = paneRow{pane: row.pane, incarnation: row.incarnation, lastEventTs: row.registeredAt}
			}
		}
	}
	sort.SliceStable(order, func(i, j int) bool {
		return rowsByKey[order[i]].lastEventTs > rowsByKey[order[j]].lastEventTs
	})
	if currentByPaneKey == nil {
		currentByPaneKey, err = currentProjectByPaneKey(ctx, reader, live)
		if err != nil {
			return nil, err
		}
	}
	panes := make([]HubPane, 0, len(order))
	for _, key := range order {
		row := rowsByKey[key]
		isCurrent := currentByPaneKey[key] == project
		// Codex has its own session card, independent of legacy pane events.
		if command := live.PaneCommands[row.pane]; isCurrent && isCodexCommand(command) && paneAgentChanged(row.emitter, command) {
			continue
		}
		ref := PaneRef{Pane: row.pane, TmuxIncarnation: row.incarnation}
		var session sql.NullString
		var role sql.NullString
		sessionErr := queryRowScan(ctx, reader,
			"SELECT session, role FROM workflow_sessions WHERE pane_key = ?", []any{key}, &session, &role)
		if sessionErr != nil && !errors.Is(sessionErr, sql.ErrNoRows) {
			return nil, sessionErr
		}
		capsule, err := lastCapsule(ctx, reader, ref, project, isCurrent, live, isAlive)
		if err != nil {
			return nil, err
		}
		question, err := pendingQuestionFor(ctx, reader, ref, project)
		if err != nil {
			return nil, err
		}
		harness, err := paneHarnessSession(ctx, reader, ref, project)
		if err != nil {
			return nil, err
		}
		var capsuleSession, questionSession *string
		if capsule != nil {
			capsuleSession, err = recordedSessionOf(ctx, reader, capsule.EventID)
			if err != nil {
				return nil, err
			}
		}
		var questionAnswerable *bool
		if question != nil {
			questionSession, err = recordedSessionOf(ctx, reader, question.EventID)
			if err != nil {
				return nil, err
			}
			owns, err := questionOwnsPaneReader(ctx, reader, question.EventID, project, ref, questionSession)
			if err != nil {
				return nil, err
			}
			questionAnswerable = &owns
		}
		var subagentCount int
		if nativeCount, ok := nativeAgyCount(live, project, ref, isCurrent); ok {
			subagentCount = nativeCount
		} else {
			scopeSQL := "pane_key = ?"
			scopeParams := []any{key}
			if harness != nil {
				scopeSQL = "pane_key = ? AND harness_session = ?"
				scopeParams = []any{key, *harness}
			}
			subagentCount, err = openSubagentCountFor(ctx, reader, project, scopeSQL, scopeParams, nowMs)
			if err != nil {
				return nil, err
			}
		}
		working := false
		if isCurrent {
			working, err = isWorking(ctx, reader, ref, live)
			if err != nil {
				return nil, err
			}
		}
		pane := HubPane{
			Pane: ref.Pane, TmuxIncarnation: ref.TmuxIncarnation,
			Live: isCurrent, Working: working, Capsule: capsule, PendingQuestion: question,
			LastEventTs: row.lastEventTs, SubagentCount: subagentCount,
			Runtime: runtimeFromEmitter(row.emitter), HarnessSession: harness,
			CapsuleSession: capsuleSession, QuestionSession: questionSession,
			QuestionAnswerable: questionAnswerable,
		}
		if session.Valid {
			value := session.String
			pane.Session = &value
		}
		if role.Valid {
			value := role.String
			pane.Role = &value
		}
		panes = append(panes, pane)
	}
	return panes, nil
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
