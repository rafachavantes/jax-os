package db

import (
	"context"
	"database/sql"
)

type runBindingIndex struct {
	byOwner              map[string][]runRef
	byDestination        map[string][]boundOwner
	unknownByDestination map[string]bool
	unknownRuns          map[string]struct{}
}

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
	ctx context.Context,
	reader *DbReader,
	project string,
	scope *runScope,
	nowMs int64,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
) (HubScopedActivity, error) {
	ownSQL, ownParams := scopedEventClause(project, scope, "e.")
	params := append([]any{project}, ownParams...)
	var newest sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT MAX(e.ts) FROM workflow_events e WHERE e.project = ? AND e.emitter != 'jaxos'`+ownSQL,
		params, &newest)
	if err != nil {
		return HubScopedActivity{}, err
	}
	timeline, err := getProjectTimeline(ctx, reader, project, scope)
	if err != nil {
		return HubScopedActivity{}, err
	}
	activeRun, err := activeRunFor(ctx, reader, project, childLogTail, scope)
	if err != nil {
		return HubScopedActivity{}, err
	}
	activeRuns, err := activeRunsFor(ctx, reader, project, scope)
	if err != nil {
		return HubScopedActivity{}, err
	}
	lastRun, err := lastRunFor(ctx, reader, project, relToRepos, scope)
	if err != nil {
		return HubScopedActivity{}, err
	}
	heartbeat, err := heartbeatFor(ctx, reader, project, nowMs, scope)
	if err != nil {
		return HubScopedActivity{}, err
	}
	lastAction, err := lastActionFor(ctx, reader, project, nowMs, scope)
	if err != nil {
		return HubScopedActivity{}, err
	}
	var status *HubSessionStatus
	if scope != nil && scope.kind == "session" {
		status, err = sessionStatusFor(ctx, reader, project, scope.session)
		if err != nil {
			return HubScopedActivity{}, err
		}
	}
	activity := HubScopedActivity{
		Timeline: timeline, ActiveRun: activeRun, ActiveRuns: activeRuns, LastRun: lastRun,
		Heartbeat: heartbeat, LastAction: lastAction, Status: status,
	}
	if newest.Valid {
		value := newest.String
		activity.NewestEventTs = &value
	}
	return activity, nil
}

func emptyActivity(nowMs int64) HubScopedActivity {
	return HubScopedActivity{
		Timeline: []HubTimelineEvent{}, ActiveRuns: []HubActiveRunSummary{},
		Heartbeat: heartbeatFromRows(map[string]int{}, nowMs),
	}
}

func getSessionSplit(
	ctx context.Context,
	reader *DbReader,
	project string,
	panes []HubPane,
	codexSessions []HubCodexSession,
	nowMs int64,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
	sessionNames map[string]string,
	bindings *runBindingIndex,
) (*HubSessionSplit, error) {
	rawSeats := SessionSeats(panes, codexSessions)
	seats := make([]HubSessionSeat, 0, len(rawSeats))
	for _, seat := range rawSeats {
		if seat.SessionID != nil && sessionNames != nil {
			if name, ok := sessionNames[*seat.SessionID]; ok {
				value := name
				seat.Name = &value
			}
		}
		seats = append(seats, seat)
	}
	var boundOwners []boundOwner
	if bindings != nil {
		boundOwners = bindings.byDestination[project]
	}
	openSessions := make([]string, 0, len(seats))
	for _, seat := range seats {
		if seat.SessionID != nil {
			openSessions = append(openSessions, *seat.SessionID)
		}
	}
	unlinkedScope := &runScope{kind: "unlinked", openSessions: openSessions, boundOwners: boundOwners}
	unlinkedActive, err := activeRunsFor(ctx, reader, project, unlinkedScope)
	if err != nil {
		return nil, err
	}
	if len(seats) == 0 && len(unlinkedActive) == 0 {
		return nil, nil
	}
	unlinked, err := scopedActivity(ctx, reader, project, unlinkedScope, nowMs, childLogTail, relToRepos)
	if err != nil {
		return nil, err
	}
	unlinked = annotateUnlinked(unlinked, project, bindings)
	unowned, err := unownedLastRunFor(ctx, reader, project, relToRepos, openSessions, boundOwners)
	if err != nil {
		return nil, err
	}
	unownedLastRun := markUnknownLastRun(unowned, project, bindings)
	ownershipUnknown := false
	if len(unlinkedActive) > 0 || unownedLastRun != nil {
		ownershipUnknown = bindings != nil && bindings.unknownByDestination[project]
	}
	if len(seats) == 0 {
		return &HubSessionSplit{
			Seats: []HubSessionSeat{}, Unlinked: unlinked, UnownedLastRun: unownedLastRun,
			UnlinkedOwnershipUnknown: ownershipUnknown,
		}, nil
	}
	seatViews := make([]HubSessionSeat, 0, len(seats))
	for _, seat := range seats {
		var activity HubScopedActivity
		var err error
		if seat.SessionID != nil {
			activity, err = scopedActivity(ctx, reader, project, &runScope{kind: "session", session: *seat.SessionID}, nowMs, childLogTail, relToRepos)
			if err != nil {
				return nil, err
			}
		} else {
			activity = emptyActivity(nowMs)
		}
		if seat.SessionID != nil && bindings != nil {
			if refs, ok := bindings.byOwner[*seat.SessionID]; ok && len(refs) > 0 {
				combined, err := ownerCombinedRuns(ctx, reader, project, *seat.SessionID, seatCallers(seat, panes), refs, childLogTail, relToRepos)
				if err != nil {
					return nil, err
				}
				activity.ActiveRun = combined.ActiveRun
				activity.ActiveRuns = combined.ActiveRuns
				activity.LastRun = combined.LastRun
			}
		}
		seat.Activity = activity
		seatViews = append(seatViews, seat)
	}
	return &HubSessionSplit{
		Seats: seatViews, Unlinked: unlinked, UnownedLastRun: unownedLastRun,
		UnlinkedOwnershipUnknown: ownershipUnknown,
	}, nil
}
