package db

func markUnknownLastRun(run *HubLastRun, project string, bindings *runBindingIndex) *HubLastRun {
	if run == nil || bindings == nil {
		return run
	}
	if _, unknown := bindings.unknownRuns[runBindingKey(project, run.RunID)]; !unknown {
		return run
	}
	copied := *run
	copied.OwnershipUnknown = true
	return &copied
}

func markUnknownActive(run *HubActiveRun, project string, bindings *runBindingIndex) *HubActiveRun {
	if run == nil || bindings == nil {
		return run
	}
	if _, unknown := bindings.unknownRuns[runBindingKey(project, run.RunID)]; !unknown {
		return run
	}
	copied := *run
	copied.OwnershipUnknown = true
	return &copied
}

func markUnknownSummaries(runs []HubActiveRunSummary, project string, bindings *runBindingIndex) []HubActiveRunSummary {
	if bindings == nil {
		return runs
	}
	out := make([]HubActiveRunSummary, len(runs))
	copy(out, runs)
	for i := range out {
		if _, unknown := bindings.unknownRuns[runBindingKey(project, out[i].RunID)]; unknown {
			out[i].OwnershipUnknown = true
		}
	}
	return out
}

func markUnknownRun(run *HubLastRun, project string, bindings *runBindingIndex) *HubLastRun {
	return markUnknownLastRun(run, project, bindings)
}

func annotateUnlinked(activity HubScopedActivity, project string, bindings *runBindingIndex) HubScopedActivity {
	if bindings == nil || len(bindings.unknownRuns) == 0 {
		return activity
	}
	activity.ActiveRun = markUnknownActive(activity.ActiveRun, project, bindings)
	activity.ActiveRuns = markUnknownSummaries(activity.ActiveRuns, project, bindings)
	activity.LastRun = markUnknownLastRun(activity.LastRun, project, bindings)
	return activity
}

func scopedActivity(
	project string,
	scope *runScope,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
	sel *hubRunSelection,
	activity *hubActivityData,
) HubScopedActivity {
	key := hubScopeKeyFor(project, scope)
	activeRows := sel.activeRowsFor(project, scope)
	activeRun := activeRunView(activeRows, childLogTail)
	activeRuns := activeRunsView(activeRows)
	lastRun := sel.lastRunForScope(project, scope, relToRepos)
	var status *HubSessionStatus
	if scope != nil && scope.kind == "session" {
		status = sel.sessionStatusFor(project, scope.session)
	}
	return HubScopedActivity{
		Timeline: activity.timelineFor(key), ActiveRun: activeRun, ActiveRuns: activeRuns,
		LastRun: lastRun, Heartbeat: activity.heartbeatFor(key),
		LastAction: activity.lastActionFor(key), NewestEventTs: activity.newestFor(key),
		Status: status,
	}
}

func emptyActivity(nowMs int64) HubScopedActivity {
	return HubScopedActivity{
		Timeline: []HubTimelineEvent{}, ActiveRuns: []HubActiveRunSummary{},
		Heartbeat: heartbeatFromRows(map[string]int{}, nowMs),
	}
}

func getSessionSplit(
	project string,
	seats []HubSessionSeat,
	panes []HubPane,
	nowMs int64,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
	sessionNames map[string]string,
	bindings *runBindingIndex,
	sel *hubRunSelection,
	activity *hubActivityData,
) *HubSessionSplit {
	seatViews := make([]HubSessionSeat, 0, len(seats))
	for _, seat := range seats {
		copied := seat
		if seat.SessionID != nil && sessionNames != nil {
			if name, ok := sessionNames[*seat.SessionID]; ok {
				value := name
				copied.Name = &value
			}
		}
		seatViews = append(seatViews, copied)
	}
	var boundOwners []boundOwner
	if bindings != nil {
		boundOwners = bindings.byDestination[project]
	}
	openSessions := make([]string, 0, len(seatViews))
	for _, seat := range seatViews {
		if seat.SessionID != nil {
			openSessions = append(openSessions, *seat.SessionID)
		}
	}
	unlinkedScope := &runScope{kind: "unlinked", openSessions: openSessions, boundOwners: boundOwners}
	unlinkedActive := sel.activeRowsFor(project, unlinkedScope)
	if len(seatViews) == 0 && len(unlinkedActive) == 0 {
		return nil
	}
	unlinked := scopedActivity(project, unlinkedScope, childLogTail, relToRepos, sel, activity)
	unlinked = annotateUnlinked(unlinked, project, bindings)
	unownedLastRun := markUnknownLastRun(sel.unownedLastRunFor(project, relToRepos, openSessions, boundOwners), project, bindings)
	ownershipUnknown := false
	if len(unlinkedActive) > 0 || unownedLastRun != nil {
		ownershipUnknown = bindings != nil && bindings.unknownByDestination[project]
	}
	if len(seatViews) == 0 {
		return &HubSessionSplit{
			Seats: []HubSessionSeat{}, Unlinked: unlinked, UnownedLastRun: unownedLastRun,
			UnlinkedOwnershipUnknown: ownershipUnknown,
		}
	}
	for i := range seatViews {
		seat := &seatViews[i]
		var seatActivity HubScopedActivity
		if seat.SessionID != nil {
			seatActivity = scopedActivity(project, &runScope{kind: "session", session: *seat.SessionID}, childLogTail, relToRepos, sel, activity)
		} else {
			seatActivity = emptyActivity(nowMs)
		}
		if seat.SessionID != nil && bindings != nil {
			if refs, ok := bindings.byOwner[*seat.SessionID]; ok && len(refs) > 0 {
				combined := sel.ownerCombinedRuns(project, *seat.SessionID, seatCallers(*seat, panes), refs, childLogTail, relToRepos)
				seatActivity.ActiveRun = combined.ActiveRun
				seatActivity.ActiveRuns = combined.ActiveRuns
				seatActivity.LastRun = combined.LastRun
			}
		}
		seat.Activity = seatActivity
	}
	return &HubSessionSplit{
		Seats: seatViews, Unlinked: unlinked, UnownedLastRun: unownedLastRun,
		UnlinkedOwnershipUnknown: ownershipUnknown,
	}
}
