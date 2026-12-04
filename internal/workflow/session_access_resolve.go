package workflow

import (
	"context"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type AccessPane struct {
	Pane            string
	TmuxIncarnation string
	Live            bool
	HarnessSession  *string
	Runtime         string
}

type AccessPaneRef struct {
	Pane            string
	TmuxIncarnation string
}

type AccessSeat struct {
	SessionID *string
	Transport string
	Panes     []AccessPaneRef
}

type AccessCodexSession struct {
	ThreadID string
}

type SessionAccessLive struct {
	PaneIDs     map[string]struct{}
	Incarnation *string
}

type SessionAccessDeps struct {
	Collect       func(ctx context.Context) (SessionAccessSnapshot, error)
	ProjectPanes  func(project string, live SessionAccessLive, nowMs int64) []AccessPane
	SessionSeats  func(panes []AccessPane, codex []AccessCodexSession) []AccessSeat
	Config        func() SessionAccessConfig
	Now           func() int64
	CodexEnabled  func() bool
	CodexSnapshot func(ctx context.Context, timeoutMs int64) (*core.CodexSnapshot, error)
	CodexSessions func(project string, snapshot *core.CodexSnapshot, nowMs int64) []AccessCodexSession
}

func usableSessionBase(base string) bool {
	if base == "" {
		return false
	}
	_, err := BuildTtydFrameURL(base, "$0:@0.%0")
	return err == nil
}

func requireExpectedBinding(expected *ExpectedSessionTarget, target, incarnation string) error {
	if expected != nil && (expected.Target != target || expected.Incarnation != incarnation) {
		return FailSessionAccess(SessionAccessLostTarget)
	}
	return nil
}

func liveSnapshotOf(snapshot SessionAccessSnapshot) SessionAccessLive {
	paneIDs := make(map[string]struct{})
	for _, row := range snapshot.Rows {
		if core.PaneRe.MatchString(row.Pane) && !row.Dead {
			paneIDs[row.Pane] = struct{}{}
		}
	}
	return SessionAccessLive{PaneIDs: paneIDs, Incarnation: snapshot.ServerIncarnation}
}

// ResolveSessionAccess combines one bounded native snapshot with the DB-backed
// project-pane/seat projection; it is always fresh and uncached.
func ResolveSessionAccess(ctx context.Context, selector SessionAccessSelector, expected *ExpectedSessionTarget, deps SessionAccessDeps) (ResolvedSessionAccess, error) {
	config := deps.Config()
	if !config.Enabled || !usableSessionBase(config.RoURL) {
		return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnconfigured)
	}
	requestStartedAt := deps.Now()
	snapshot, err := deps.Collect(ctx)
	if err != nil {
		return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessSourceFailure)
	}
	live := liveSnapshotOf(snapshot)

	var target, incarnation, sessionName string
	runtime := "unknown"

	if selector.Kind == "card" {
		var freshRow *SessionAccessRow
		for i := range snapshot.Rows {
			row := &snapshot.Rows[i]
			if row.Eligible && row.Pane == selector.Pane {
				freshRow = row
				break
			}
		}
		if freshRow != nil && IsCodexCommand(freshRow.Command) {
			if deps.CodexEnabled == nil || !deps.CodexEnabled() || deps.CodexSnapshot == nil || deps.CodexSessions == nil {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			timeoutMs := int64(3000)
			if remaining := 4500 - (deps.Now() - requestStartedAt); remaining < timeoutMs {
				timeoutMs = remaining
			}
			if timeoutMs <= 0 {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessSourceFailure)
			}
			codex, err := deps.CodexSnapshot(ctx, timeoutMs)
			if err != nil || codex == nil {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessSourceFailure)
			}
			if !codex.Ok || codex.Truncated || codex.LoadedThreadIDs == nil {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessSourceFailure)
			}
			roots := make([]core.CodexThread, 0, 1)
			for _, thread := range codex.Threads {
				if thread.ThreadID == derefOr(selector.HarnessSession, "") && isCodexThreadStatus(thread.Status) {
					roots = append(roots, thread)
				}
			}
			if len(roots) != 1 || roots[0].Owner == nil || *roots[0].Owner != selector.Project {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			membership := deps.CodexSessions(selector.Project, codex, deps.Now())
			member := false
			for _, session := range membership {
				if session.ThreadID == derefOr(selector.HarnessSession, "") {
					member = true
					break
				}
			}
			if !member {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			observations := make([]core.CodexTerminalObservation, 0, len(snapshot.Rows))
			for _, row := range snapshot.Rows {
				title := ""
				if row.Title != nil {
					title = *row.Title
				}
				observations = append(observations, core.CodexTerminalObservation{
					Pane: row.Pane, TmuxIncarnation: row.Incarnation, Session: row.SessionName,
					Command: row.Command, Title: title, Dead: row.Dead,
					Eligible: row.Eligible && row.Title != nil,
				})
			}
			binding, bound := CodexTerminalBindings(codex, observations)[derefOr(selector.HarnessSession, "")]
			if !bound {
				if expected != nil {
					return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessLostTarget)
				}
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			if binding.Project != selector.Project {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			if binding.Terminal.Pane != selector.Pane || binding.Terminal.TmuxIncarnation != selector.Incarnation {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessLostTarget)
			}
			var row *SessionAccessRow
			for i := range snapshot.Rows {
				candidate := &snapshot.Rows[i]
				if candidate.Eligible && !candidate.Dead && candidate.Pane == selector.Pane && candidate.Incarnation == selector.Incarnation {
					row = candidate
					break
				}
			}
			if row == nil {
				if expected != nil {
					return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessLostTarget)
				}
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			if err := requireExpectedBinding(expected, row.Target, row.Incarnation); err != nil {
				return ResolvedSessionAccess{}, err
			}
			target, incarnation, sessionName, runtime = row.Target, row.Incarnation, row.SessionName, "codex"
		} else {
			panes := deps.ProjectPanes(selector.Project, live, deps.Now())
			var hub *AccessPane
			for i := range panes {
				entry := &panes[i]
				if entry.Pane == selector.Pane && entry.TmuxIncarnation == selector.Incarnation && entry.Live {
					hub = entry
					break
				}
			}
			if hub == nil {
				if expected != nil {
					return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessLostTarget)
				}
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			if !ptrEqual(hub.HarnessSession, selector.HarnessSession) {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			if deps.SessionSeats == nil {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			var seat *AccessSeat
			seats := deps.SessionSeats(panes, nil)
			for i := range seats {
				candidate := &seats[i]
				if candidate.Transport != "tmux" {
					continue
				}
				matched := false
				for _, ref := range candidate.Panes {
					if ref.Pane == selector.Pane && ref.TmuxIncarnation == selector.Incarnation {
						matched = true
						break
					}
				}
				if matched {
					seat = candidate
					break
				}
			}
			if seat == nil || !ptrEqual(seat.SessionID, selector.HarnessSession) {
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			paneRows := make([]*SessionAccessRow, 0, 1)
			for i := range snapshot.Rows {
				row := &snapshot.Rows[i]
				if row.Eligible && row.Pane == selector.Pane {
					paneRows = append(paneRows, row)
				}
			}
			var row *SessionAccessRow
			for _, candidate := range paneRows {
				if candidate.Incarnation == selector.Incarnation && !candidate.Dead {
					row = candidate
					break
				}
			}
			if row == nil {
				if expected != nil || len(paneRows) > 0 {
					return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessLostTarget)
				}
				return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
			}
			if err := requireExpectedBinding(expected, row.Target, row.Incarnation); err != nil {
				return ResolvedSessionAccess{}, err
			}
			target, incarnation, sessionName, runtime = row.Target, row.Incarnation, row.SessionName, hub.Runtime
		}
	} else if expected != nil {
		var row *SessionAccessRow
		for i := range snapshot.Rows {
			candidate := &snapshot.Rows[i]
			if candidate.Eligible && !candidate.Dead && candidate.Target == expected.Target && candidate.Incarnation == expected.Incarnation {
				row = candidate
				break
			}
		}
		if row == nil {
			return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessLostTarget)
		}
		target, incarnation, sessionName = row.Target, row.Incarnation, row.SessionName
	} else {
		named := make([]*SessionAccessRow, 0, 1)
		for i := range snapshot.Rows {
			row := &snapshot.Rows[i]
			if row.Eligible && row.SessionName == selector.Session {
				named = append(named, row)
			}
		}
		if len(named) == 0 {
			return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
		}
		sessionIDs := make(map[string]struct{})
		for _, row := range named {
			sessionIDs[row.SessionID] = struct{}{}
		}
		if len(sessionIDs) > 1 {
			return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
		}
		active := make([]*SessionAccessRow, 0, 1)
		for _, row := range named {
			if !row.Dead && row.WindowActive && row.PaneActive {
				active = append(active, row)
			}
		}
		if len(active) != 1 {
			return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnavailable)
		}
		target, incarnation, sessionName = active[0].Target, active[0].Incarnation, active[0].SessionName
	}

	roURL, err := BuildTtydFrameURL(config.RoURL, target)
	if err != nil {
		return ResolvedSessionAccess{}, FailSessionAccess(SessionAccessUnconfigured)
	}
	return ResolvedSessionAccess{
		Selector: selector, Expected: ExpectedSessionTarget{Target: target, Incarnation: incarnation},
		SessionName: sessionName, Runtime: runtime,
		ObservedAt: core.FormatTS(time.UnixMilli(deps.Now())), RoURL: roURL,
	}, nil
}

func derefOr(value *string, fallback string) string {
	if value == nil {
		return fallback
	}
	return *value
}

// TakenSessionAccess is the ONLY rwUrl carrier, used after a fresh resolution
// and a successful audit insert.
func TakenSessionAccess(resolved ResolvedSessionAccess, config SessionAccessConfig) (TakenAccess, error) {
	if !config.Enabled || config.RwURL == "" {
		return TakenAccess{}, FailSessionAccess(SessionAccessUnconfigured)
	}
	rwURL, err := BuildTtydFrameURL(config.RwURL, resolved.Expected.Target)
	if err != nil {
		return TakenAccess{}, FailSessionAccess(SessionAccessUnconfigured)
	}
	return TakenAccess{ResolvedSessionAccess: resolved, RwURL: rwURL}, nil
}
