package db

import (
	"database/sql"
	"sort"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type latestPaneEvent struct {
	Project string
	Ts      string
	Harness sql.NullString
}

type hubPaneRegistration struct {
	Session      string
	Pane         string
	Incarnation  string
	Project      string
	Role         string
	RegisteredAt string
}

func (r hubPaneRegistration) key() string { return core.PaneKey(r.Pane, r.Incarnation) }

func livePaneKeys(live LiveSnapshot) []string {
	if live.Incarnation == nil || len(live.PaneIDs) == 0 {
		return nil
	}
	panes := make([]string, 0, len(live.PaneIDs))
	for pane := range live.PaneIDs {
		panes = append(panes, pane)
	}
	sort.Strings(panes)
	keys := make([]string, 0, len(panes))
	for _, pane := range panes {
		keys = append(keys, core.PaneKey(pane, *live.Incarnation))
	}
	return keys
}

func (s *hubSnapshot) latestPaneEventsForKeys(keys []string) (map[string]latestPaneEvent, error) {
	result := make(map[string]latestPaneEvent)
	if len(keys) == 0 {
		return result, nil
	}
	list, err := hubJSONList(keys)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT pane_key, project, ts, harness_session FROM workflow_events
		 WHERE pane_key IN (SELECT value FROM json_each(?)) AND `+paneAgentFilter+`
		 ORDER BY id DESC`, []any{list}, func(rows *sql.Rows) error {
			for rows.Next() {
				var key, project, ts string
				var harness sql.NullString
				if err := rows.Scan(&key, &project, &ts, &harness); err != nil {
					return err
				}
				if _, seen := result[key]; !seen {
					result[key] = latestPaneEvent{Project: project, Ts: ts, Harness: harness}
				}
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) registrationsForKeys(keys []string) (map[string]hubPaneRegistration, error) {
	result := make(map[string]hubPaneRegistration)
	if len(keys) == 0 {
		return result, nil
	}
	list, err := hubJSONList(keys)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT session, pane, tmux_incarnation, project, role, registered_at FROM workflow_sessions
		 WHERE pane_key IN (SELECT value FROM json_each(?))`, []any{list}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row hubPaneRegistration
				if err := rows.Scan(&row.Session, &row.Pane, &row.Incarnation, &row.Project, &row.Role, &row.RegisteredAt); err != nil {
					return err
				}
				result[row.key()] = row
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func resolveCurrentProjects(keys []string, events map[string]latestPaneEvent, registrations map[string]hubPaneRegistration) map[string]string {
	result := make(map[string]string)
	for _, key := range keys {
		event, hasEvent := events[key]
		registration, hasRegistration := registrations[key]
		switch {
		case hasEvent && hasRegistration:
			if event.Ts > registration.RegisteredAt {
				result[key] = event.Project
			} else {
				result[key] = registration.Project
			}
		case hasRegistration:
			result[key] = registration.Project
		case hasEvent:
			result[key] = event.Project
		}
	}
	return result
}

func (s *hubSnapshot) currentProjectByPaneKey(live LiveSnapshot) (map[string]string, error) {
	keys := livePaneKeys(live)
	if len(keys) == 0 {
		return map[string]string{}, nil
	}
	events, err := s.latestPaneEventsForKeys(keys)
	if err != nil {
		return nil, err
	}
	registrations, err := s.registrationsForKeys(keys)
	if err != nil {
		return nil, err
	}
	return resolveCurrentProjects(keys, events, registrations), nil
}

func (s *hubSnapshot) hubMembership(
	byKey map[string]string,
	nowMs int64,
	statusMtimes map[string]string,
	guard codexBindingGuard,
	terminals map[string]core.CodexTerminalBinding,
) ([]string, bool, error) {
	keys := make([]string, 0, len(byKey))
	for key := range byKey {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	liveProjects := make(map[string]struct{})
	liveOrder := make([]string, 0)
	for _, key := range keys {
		project := byKey[key]
		if _, seen := liveProjects[project]; seen {
			continue
		}
		liveProjects[project] = struct{}{}
		liveOrder = append(liveOrder, project)
	}
	verifiedOwners := make(map[string]struct{})
	for id, binding := range terminals {
		if _, scanned := statusMtimes[binding.Project]; !scanned {
			continue
		}
		if _, ok := guard.root(id, binding); !ok {
			continue
		}
		verifiedOwners[binding.Project] = struct{}{}
	}
	owners := make([]string, 0, len(verifiedOwners))
	for owner := range verifiedOwners {
		owners = append(owners, owner)
	}
	sort.Strings(owners)
	for _, owner := range owners {
		if _, seen := liveProjects[owner]; seen {
			continue
		}
		liveProjects[owner] = struct{}{}
		liveOrder = append(liveOrder, owner)
	}
	windowStart := core.FormatTS(time.UnixMilli(nowMs - HubWindowMs))
	type historicalRow struct{ project, newest string }
	historicalAll := make([]historicalRow, 0)
	err := s.queryRows(
		`SELECT project, MAX(ts) AS newest FROM workflow_events INDEXED BY workflow_events_ts
		 WHERE ts > ? AND emitter != 'jaxos'
		 GROUP BY project ORDER BY newest DESC`,
		[]any{windowStart}, func(rows *sql.Rows) error {
			for rows.Next() {
				var row historicalRow
				if err := rows.Scan(&row.project, &row.newest); err != nil {
					return err
				}
				historicalAll = append(historicalAll, row)
			}
			return nil
		})
	if err != nil {
		return nil, false, err
	}
	historical := make([]string, 0)
	for _, row := range historicalAll {
		if _, live := liveProjects[row.project]; !live {
			historical = append(historical, row.project)
		}
	}
	truncated := len(historical) > HistoricalCap
	if len(historical) > HistoricalCap {
		historical = historical[:HistoricalCap]
	}
	projects := append([]string{}, liveOrder...)
	projects = append(projects, historical...)
	return projects, truncated, nil
}

type runScope struct {
	kind         string
	session      string
	openSessions []string
	boundOwners  []boundOwner
}

type boundOwner struct {
	session string
	callers []string
}
