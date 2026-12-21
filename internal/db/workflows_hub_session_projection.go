package db

import (
	"github.com/rafachavantes/jax-os/internal/core"
)

func (e *hubSessionEvidence) stopAnswered(stopID int64) bool {
	return e.answeredStops[stopID]
}

func (e *hubSessionEvidence) questionOwns(project, key string, harness *string) bool {
	if harness == nil {
		return true
	}
	event, ok := e.latestPaneEvents[key]
	if !ok {
		return false
	}
	if !event.Harness.Valid || event.Harness.String != *harness {
		return false
	}
	current, ok := e.currentProjects[key]
	return ok && current == project
}

func (e *hubSessionEvidence) paneWorking(key, pane, incarnation string) bool {
	if _, ok := e.live.PaneIDs[pane]; !ok || e.live.Incarnation == nil || *e.live.Incarnation != incarnation {
		return false
	}
	start, ok := e.workingStart[key]
	if !ok {
		return false
	}
	if stop, hasStop := e.workingStop[key]; hasStop && stop > start.ID {
		return false
	}
	return !paneAgentChanged(start.Emitter, e.live.PaneCommands[pane])
}

func (e *hubSessionEvidence) capsuleForPane(
	project, key string,
	row hubPaneDisplayRow,
	state *workflowSessionStateRow,
	isCurrent bool,
	isAlive func(session string, eventID int64) bool,
) *Capsule {
	if state == nil || !state.LastTurnStopID.Valid {
		return nil
	}
	stopID := state.LastTurnStopID.Int64
	event, ok := e.events[stopID]
	if !ok || !event.PayloadValid || event.Payload == "" {
		return nil
	}
	if isCurrent && paneAgentChanged(event.Emitter, e.live.PaneCommands[row.Pane]) {
		return nil
	}
	if e.stopAnswered(stopID) {
		return nil
	}
	p := parseStoredPayload(event.Payload)
	status, _ := p["capsule_status"].(string)
	if status == "" {
		return nil
	}
	rule, _ := p["capsule_rule"].(string)
	isAgy := event.Emitter == "agy-stop"
	agyAnswerable := isAgy && event.Harness.Valid && e.live.Incarnation != nil &&
		*e.live.Incarnation == row.Incarnation && !e.live.PaneDead[row.Pane] &&
		isAgyCommand(e.live.PaneCommands[row.Pane])
	if agyAnswerable {
		harness := event.Harness.String
		agyAnswerable = e.questionOwns(project, key, &harness)
	}
	if (status == "needs_input" || status == "blocked") &&
		(rule == "classified" || rule == "trailing_question" || rule == "merge-question") {
		if state.LastTurnStartID.Valid && state.LastTurnStartID.Int64 > stopID {
			return nil
		}
		caller := ""
		switch event.Emitter {
		case "claude-stop":
			caller = "claude"
		case "agy-stop":
			caller = "agy"
		}
		if isCurrent && event.Harness.Valid && caller != "" {
			if run, found := e.waitingRuns[stopID]; found {
				if run.Finished {
					return nil
				}
				answerable := isAgy && agyAnswerable
				if !isAgy {
					answerable = true
				}
				return &Capsule{Status: "waiting", DeclaredAt: run.Ts, EventID: stopID, Answerable: answerable}
			}
		}
	}
	answerable := true
	if status == "needs_input" || status == "blocked" {
		if isAgy {
			answerable = agyAnswerable
		} else {
			answerable = event.Harness.Valid && isAlive != nil && isAlive(event.Harness.String, stopID)
		}
	}
	return capsuleFrom(status, p, stopID, event.Ts, answerable)
}

func (e *hubSessionEvidence) pendingQuestionFor(
	project, key string,
	row hubPaneDisplayRow,
	state *workflowSessionStateRow,
) (*PendingQuestion, *string, *bool) {
	if state == nil || !state.PendingQuestionID.Valid {
		return nil, nil, nil
	}
	eventID := state.PendingQuestionID.Int64
	event, ok := e.events[eventID]
	if !ok {
		return nil, nil, nil
	}
	parsed := map[string]any{}
	if event.PayloadValid {
		parsed = core.ProjectPayload("question", parseStoredPayload(event.Payload))
	}
	question := &PendingQuestion{
		EventID: eventID, Pane: row.Pane, TmuxIncarnation: row.Incarnation, Payload: parsed,
	}
	var questionSession *string
	if event.Harness.Valid {
		value := event.Harness.String
		questionSession = &value
	}
	owns := e.questionOwns(project, key, questionSession)
	return question, questionSession, &owns
}

func (e *hubSessionEvidence) panesForProject(project string, isAlive func(session string, eventID int64) bool) []HubPane {
	rows := e.paneRows[project]
	panes := make([]HubPane, 0, len(rows))
	for _, row := range rows {
		key := core.PaneKey(row.Pane, row.Incarnation)
		isCurrent := e.liveCurrent[key] == project
		if command := e.live.PaneCommands[row.Pane]; isCurrent && isCodexCommand(command) && paneAgentChanged(row.Emitter, command) {
			continue
		}
		state := e.statePane[hubSessionKey{project: project, key: key}]
		capsule := e.capsuleForPane(project, key, row, state, isCurrent, isAlive)
		question, questionSession, questionAnswerable := e.pendingQuestionFor(project, key, row, state)
		var capsuleSession *string
		if capsule != nil && state != nil && state.LastTurnStopID.Valid {
			if event, ok := e.events[state.LastTurnStopID.Int64]; ok && event.Harness.Valid {
				value := event.Harness.String
				capsuleSession = &value
			}
		}
		var harness *string
		if session, ok := e.latestSession[hubSessionKey{project: project, key: key}]; ok {
			value := session
			harness = &value
		}
		ref := PaneRef{Pane: row.Pane, TmuxIncarnation: row.Incarnation}
		var subagentCount int
		if nativeCount, ok := nativeAgyCount(e.live, project, ref, isCurrent); ok {
			subagentCount = nativeCount
		} else {
			subagentCount = e.subagentCounts.forPane(project, key, harness)
		}
		working := false
		if isCurrent {
			working = e.paneWorking(key, row.Pane, row.Incarnation)
		}
		pane := HubPane{
			Pane: ref.Pane, TmuxIncarnation: ref.TmuxIncarnation,
			Live: isCurrent, Working: working, Capsule: capsule, PendingQuestion: question,
			LastEventTs: row.LastEventTs, SubagentCount: subagentCount,
			Runtime: runtimeFromEmitter(row.Emitter), HarnessSession: harness,
			CapsuleSession: capsuleSession, QuestionSession: questionSession,
			QuestionAnswerable: questionAnswerable,
		}
		if registration, ok := e.registrationsByKey[key]; ok {
			session := registration.Session
			role := registration.Role
			pane.Session = &session
			pane.Role = &role
		}
		panes = append(panes, pane)
	}
	return panes
}

func (e *hubSessionEvidence) codexResultForProject(project string) CodexSessionsResult {
	sourceOk := e.codexSnapshot != nil && e.codexSnapshot.Ok
	byID := make(map[string]core.CodexThread)
	if e.codexSnapshot != nil && e.codexSnapshot.Ok {
		for _, thread := range e.codexSnapshot.Threads {
			byID[thread.ThreadID] = thread
		}
	}
	rows := e.codexRows[project]
	sessions := make([]HubCodexSession, 0, len(rows))
	tracked := make(map[string]struct{}, len(rows))
	for _, row := range rows {
		threadID := row.ThreadID
		tracked[threadID] = struct{}{}
		thread, hasThread := byID[threadID]
		state := e.stateCodex[hubSessionKey{project: project, key: threadID}]
		var capsule *Capsule
		if state != nil && state.LastTurnStopID.Valid {
			stopID := state.LastTurnStopID.Int64
			if event, ok := e.events[stopID]; ok && event.PayloadValid && event.Payload != "" && !e.stopAnswered(stopID) {
				p := parseStoredPayload(event.Payload)
				if status, _ := p["capsule_status"].(string); status != "" {
					capsule = capsuleFrom(status, p, stopID, event.Ts, true)
				}
			}
		}
		pendingAttention := false
		if state != nil && state.LastAttentionID.Valid {
			pendingAttention = state.LastAttentionID.Int64 > e.codexTurnStart[hubSessionKey{project: project, key: threadID}]
		}
		runInFlight := e.codexInFlight[hubSessionKey{project: project, key: threadID}]
		status := "unknown"
		activeFlags := []string{}
		attention := false
		working := false
		if hasThread {
			status = thread.Status
			if thread.ActiveFlags != nil {
				activeFlags = thread.ActiveFlags
			}
			if thread.Status == "active" {
				for _, flag := range thread.ActiveFlags {
					if flag == "waitingOnApproval" || flag == "waitingOnUserInput" {
						attention = true
						break
					}
				}
				working = !attention
			}
		}
		lastTs := row.LastTs
		sessions = append(sessions, HubCodexSession{
			ThreadID: threadID, Status: status, ActiveFlags: activeFlags, SourceOk: sourceOk,
			Working: working, Attention: attention, PendingAttention: pendingAttention,
			RunInFlight: runInFlight, Capsule: capsule, LastEventTs: &lastTs,
			SubagentCount: e.subagentCounts.forThread(project, threadID),
		})
	}
	untracked := false
	if e.codexSnapshot != nil && e.codexSnapshot.Ok {
		for _, thread := range e.codexSnapshot.Threads {
			if thread.Owner != nil && *thread.Owner == project {
				if _, ok := tracked[thread.ThreadID]; !ok {
					untracked = true
					break
				}
			}
		}
	}
	return CodexSessionsResult{Sessions: sessions, SourceOk: sourceOk, Untracked: untracked}
}
