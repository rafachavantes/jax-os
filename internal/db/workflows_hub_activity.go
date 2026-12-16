package db

import (
	"database/sql"
	"encoding/json"
	"sort"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type hubScopeKey struct {
	kind    string
	project string
	key     string
}

func hubProjectScope(project string) hubScopeKey {
	return hubScopeKey{kind: "project", project: project}
}

func hubSessionScope(project, session string) hubScopeKey {
	return hubScopeKey{kind: "session", project: project, key: session}
}

func hubUnlinkedScope(project string) hubScopeKey {
	return hubScopeKey{kind: "unlinked", project: project}
}

func hubScopeKeyFor(project string, scope *runScope) hubScopeKey {
	if scope == nil {
		return hubProjectScope(project)
	}
	switch scope.kind {
	case "session":
		return hubSessionScope(project, scope.session)
	case "unlinked":
		return hubUnlinkedScope(project)
	}
	return hubProjectScope(project)
}

type hubActivityData struct {
	nowMs       int64
	timelines   map[hubScopeKey][]HubTimelineEvent
	newest      map[hubScopeKey]*string
	heartbeats  map[hubScopeKey][]int
	lastActions map[hubScopeKey]*LastAction
	freshness   map[string]int
}

func newHubActivityData(nowMs int64) *hubActivityData {
	return &hubActivityData{
		nowMs:       nowMs,
		timelines:   make(map[hubScopeKey][]HubTimelineEvent),
		newest:      make(map[hubScopeKey]*string),
		heartbeats:  make(map[hubScopeKey][]int),
		lastActions: make(map[hubScopeKey]*LastAction),
		freshness:   make(map[string]int),
	}
}

func (a *hubActivityData) timelineFor(key hubScopeKey) []HubTimelineEvent {
	if rows, ok := a.timelines[key]; ok {
		return rows
	}
	return []HubTimelineEvent{}
}

func (a *hubActivityData) newestFor(key hubScopeKey) *string {
	return a.newest[key]
}

func (a *hubActivityData) heartbeatFor(key hubScopeKey) []int {
	if buckets, ok := a.heartbeats[key]; ok {
		return buckets
	}
	return heartbeatFromRows(map[string]int{}, a.nowMs)
}

func (a *hubActivityData) lastActionFor(key hubScopeKey) *LastAction {
	return a.lastActions[key]
}

type hubActivityBoundOwner struct {
	Session string   `json:"session"`
	Callers []string `json:"callers"`
}

type hubActivityUnlinkedScope struct {
	Project      string                  `json:"project"`
	OpenSessions []string                `json:"openSessions"`
	BoundOwners  []hubActivityBoundOwner `json:"boundOwners"`
}

type hubActivityScopes struct {
	projectsJSON       string
	sessionKeysJSON    string
	unlinkedScopesJSON string
	keys               []hubScopeKey
}

func buildHubActivityScopes(
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	runs *hubRunSelection,
	bindings *runBindingIndex,
) (*hubActivityScopes, error) {
	scopes := &hubActivityScopes{keys: make([]hubScopeKey, 0)}
	seen := make(map[hubScopeKey]struct{})
	addKey := func(key hubScopeKey) bool {
		if _, ok := seen[key]; ok {
			return false
		}
		seen[key] = struct{}{}
		scopes.keys = append(scopes.keys, key)
		return true
	}
	sessionKeys := make([]string, 0)
	seenSessions := make(map[string]struct{})
	unlinkedScopes := make([]hubActivityUnlinkedScope, 0)
	for _, project := range projects {
		addKey(hubProjectScope(project))
		for _, seat := range seatsByProject[project] {
			if seat.SessionID == nil {
				continue
			}
			key := hubSessionScope(project, *seat.SessionID)
			if addKey(key) {
				if _, ok := seenSessions[*seat.SessionID]; !ok {
					seenSessions[*seat.SessionID] = struct{}{}
					sessionKeys = append(sessionKeys, *seat.SessionID)
				}
			}
		}
		local := localSessions(seatsByProject[project])
		owners := bindings.byDestination[project]
		unlinkedScope := &runScope{kind: "unlinked", openSessions: local, boundOwners: owners}
		if len(seatsByProject[project]) == 0 && len(runs.activeRowsFor(project, unlinkedScope)) == 0 {
			continue
		}
		addKey(hubUnlinkedScope(project))
		ownerRecords := make([]hubActivityBoundOwner, 0, len(owners))
		for _, owner := range owners {
			ownerRecords = append(ownerRecords, hubActivityBoundOwner{Session: owner.session, Callers: owner.callers})
		}
		unlinkedScopes = append(unlinkedScopes, hubActivityUnlinkedScope{
			Project: project, OpenSessions: local, BoundOwners: ownerRecords,
		})
	}
	var err error
	if scopes.projectsJSON, err = hubJSONList(projects); err != nil {
		return nil, err
	}
	sort.Strings(sessionKeys)
	if scopes.sessionKeysJSON, err = hubJSONList(sessionKeys); err != nil {
		return nil, err
	}
	unlinkedBytes, err := json.Marshal(unlinkedScopes)
	if err != nil {
		return nil, err
	}
	scopes.unlinkedScopesJSON = string(unlinkedBytes)
	return scopes, nil
}

const hubActivityScopeCTE = `WITH projects AS (
  SELECT value AS project FROM json_each(?)
),
session_keys AS (
  SELECT DISTINCT value AS key FROM json_each(?)
),
unlinked_scopes AS MATERIALIZED (
  SELECT json_extract(value, '$.project') AS project,
         json_extract(value, '$.openSessions') AS open_sessions,
         json_extract(value, '$.boundOwners') AS bound_owners
  FROM json_each(?)
),
unlinked_open AS MATERIALIZED (
  SELECT us.project AS project, json_each.value AS session
  FROM unlinked_scopes us, json_each(us.open_sessions)
),
unlinked_bound AS MATERIALIZED (
  SELECT us.project AS project,
         json_extract(bo.value, '$.session') AS session,
         callers.value AS caller
  FROM unlinked_scopes us, json_each(us.bound_owners) bo,
       json_each(json_extract(bo.value, '$.callers')) callers
), `

const hubTimelinesQuery = hubActivityScopeCTE + `
eligible AS MATERIALIZED (
  SELECT e.id AS id, e.project AS project, e.emitter AS emitter, e.harness_session AS harness_session,
         e.run_id AS run_id, e.payload AS payload,
         r.caller AS run_caller, s.harness_session AS start_session, s.id AS start_id,
         CASE WHEN e.run_id IS NULL THEN e.harness_session ELSE s.harness_session END AS owner_session
  FROM workflow_events e
  LEFT JOIN workflow_run_state r ON r.project = e.project AND r.run_id = e.run_id
  LEFT JOIN workflow_events s ON s.id = r.latest_start_id
  WHERE e.project IN (SELECT project FROM projects)
    AND e.type NOT IN (` + hookTelemetrySQL + `)
    AND e.type <> '` + launchRecordType + `'
),
synthetic AS MATERIALIZED (
  SELECT id, project, payload FROM eligible
  WHERE emitter = 'jaxos' AND harness_session IS NULL
),
owner_matches AS (
  SELECT e.project AS project, e.owner_session AS scope_key, e.id AS id
  FROM eligible e
  WHERE e.owner_session IN (SELECT key FROM session_keys)
),
synthetic_matches AS (
  SELECT e.project AS project, q.harness_session AS scope_key, e.id AS id
  FROM synthetic e
  JOIN workflow_events q
    ON q.id = CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.question_event_id') END
   AND q.project = e.project
  WHERE q.harness_session IN (SELECT key FROM session_keys)
  UNION
  SELECT e.project, q.harness_session, e.id
  FROM synthetic e
  JOIN workflow_events q
    ON q.id = CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.reference_event_id') END
   AND q.project = e.project
  WHERE q.harness_session IN (SELECT key FROM session_keys)
),
session_matches AS (
  SELECT project, scope_key, id FROM owner_matches
  UNION
  SELECT project, scope_key, id FROM synthetic_matches
),
unlinked_matches AS (
  SELECT e.project AS project, e.id AS id
  FROM eligible e
  JOIN unlinked_scopes us ON us.project = e.project
  WHERE e.run_id IS NOT NULL AND e.start_id IS NOT NULL
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_open uo WHERE uo.project = e.project AND uo.session = e.start_session
    )
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_bound ub
      WHERE ub.project = e.project
        AND ub.session = COALESCE(e.start_session, '')
        AND ub.caller = COALESCE(e.run_caller, '')
    )
),
matches AS (
  SELECT 'project' AS kind, e.project AS project, '' AS scope_key, e.id AS id
  FROM eligible e
  UNION ALL
  SELECT 'session', project, scope_key, id FROM session_matches
  UNION ALL
  SELECT 'unlinked', project, '', id FROM unlinked_matches
),
ranked AS (
  SELECT kind, project, scope_key, id,
         ROW_NUMBER() OVER (PARTITION BY project, kind, scope_key ORDER BY id DESC) AS rn
  FROM matches
)
SELECT project, kind, scope_key, id FROM ranked WHERE rn <= ?
ORDER BY project, kind, scope_key, rn`

const hubNewestQuery = hubActivityScopeCTE + `
project_newest AS (
  SELECT p.project AS project,
         (SELECT e.ts FROM workflow_events e
          WHERE e.project = p.project AND e.emitter != 'jaxos'
          ORDER BY e.ts DESC LIMIT 1) AS ts
  FROM projects p
),
no_run AS (
  SELECT e.project AS project, e.ts AS ts, e.harness_session AS owner_session
  FROM workflow_events e
  WHERE e.project IN (SELECT project FROM projects)
    AND e.emitter != 'jaxos'
    AND e.run_id IS NULL
    AND e.harness_session IN (SELECT key FROM session_keys)
),
run_events AS MATERIALIZED (
  SELECT e.project AS project, e.ts AS ts, r.caller AS run_caller,
         s.harness_session AS start_session, s.id AS start_id
  FROM workflow_events e
  JOIN workflow_run_state r ON r.project = e.project AND r.run_id = e.run_id
  JOIN workflow_events s ON s.id = r.latest_start_id
  WHERE e.project IN (SELECT project FROM projects)
    AND e.run_id IS NOT NULL
    AND e.emitter != 'jaxos'
),
session_newest AS (
  SELECT 'session' AS kind, e.project AS project, e.owner_session AS scope_key, MAX(e.ts) AS ts
  FROM (
    SELECT project, ts, start_session AS owner_session FROM run_events
    UNION ALL
    SELECT project, ts, owner_session FROM no_run
  ) e
  WHERE e.owner_session IN (SELECT key FROM session_keys)
  GROUP BY e.project, e.owner_session
),
unlinked_newest AS (
  SELECT 'unlinked' AS kind, e.project AS project, '' AS scope_key, MAX(e.ts) AS ts
  FROM run_events e
  JOIN unlinked_scopes us ON us.project = e.project
  WHERE e.start_id IS NOT NULL
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_open uo WHERE uo.project = e.project AND uo.session = e.start_session
    )
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_bound ub
      WHERE ub.project = e.project
        AND ub.session = COALESCE(e.start_session, '')
        AND ub.caller = COALESCE(e.run_caller, '')
    )
  GROUP BY e.project
)
SELECT 'project' AS kind, project, '' AS scope_key, ts FROM project_newest WHERE ts IS NOT NULL
UNION ALL
SELECT kind, project, scope_key, ts FROM session_newest
UNION ALL
SELECT kind, project, scope_key, ts FROM unlinked_newest`

const hubHeartbeatQuery = hubActivityScopeCTE + `
events AS MATERIALIZED (
  SELECT e.project AS project, e.run_id AS run_id, e.harness_session AS harness_session,
         r.caller AS run_caller, s.harness_session AS start_session, s.id AS start_id,
         CASE WHEN e.run_id IS NULL THEN e.harness_session ELSE s.harness_session END AS owner_session,
         strftime('%Y-%m-%dT%H:%M', e.ts) AS minute
  FROM workflow_events e
  LEFT JOIN workflow_run_state r ON r.project = e.project AND r.run_id = e.run_id
  LEFT JOIN workflow_events s ON s.id = r.latest_start_id
  WHERE e.project IN (SELECT project FROM projects)
    AND e.ts >= ?
    AND e.emitter != 'jaxos'
),
buckets AS (
  SELECT 'project' AS kind, e.project AS project, '' AS scope_key, e.minute AS minute, COUNT(*) AS n
  FROM events e
  GROUP BY e.project, e.minute
  UNION ALL
  SELECT 'session', e.project, e.owner_session, e.minute, COUNT(*)
  FROM events e
  WHERE e.owner_session IN (SELECT key FROM session_keys)
  GROUP BY e.project, e.owner_session, e.minute
  UNION ALL
  SELECT 'unlinked', e.project, '', e.minute, COUNT(*)
  FROM events e
  JOIN unlinked_scopes us ON us.project = e.project
  WHERE e.run_id IS NOT NULL AND e.start_id IS NOT NULL
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_open uo WHERE uo.project = e.project AND uo.session = e.start_session
    )
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_bound ub
      WHERE ub.project = e.project
        AND ub.session = COALESCE(e.start_session, '')
        AND ub.caller = COALESCE(e.run_caller, '')
    )
  GROUP BY e.project, e.minute
)
SELECT kind, project, scope_key, minute, n FROM buckets`

const hubLastActionQuery = hubActivityScopeCTE + `
project_last AS (
  SELECT 'project' AS kind, p.project AS project, '' AS scope_key, w.id AS id, w.ts AS ts
  FROM projects p
  JOIN workflow_events w ON w.id = (
    SELECT e.id FROM workflow_events e
    WHERE e.project = p.project AND e.type = 'tool-used' AND e.ts >= ?
    ORDER BY e.ts DESC, e.id DESC LIMIT 1
  )
),
events AS MATERIALIZED (
  SELECT e.id AS id, e.ts AS ts, e.project AS project, e.emitter AS emitter, e.payload AS payload,
         e.run_id AS run_id, e.harness_session AS harness_session,
         r.caller AS run_caller, s.harness_session AS start_session, s.id AS start_id,
         CASE WHEN e.run_id IS NULL THEN e.harness_session ELSE s.harness_session END AS owner_session
  FROM workflow_events e
  LEFT JOIN workflow_run_state r ON r.project = e.project AND r.run_id = e.run_id
  LEFT JOIN workflow_events s ON s.id = r.latest_start_id
  WHERE e.project IN (SELECT project FROM projects)
    AND e.type = 'tool-used'
    AND e.ts >= ?
    AND (e.run_id IS NOT NULL
         OR e.harness_session IN (SELECT key FROM session_keys)
         OR (e.emitter = 'jaxos' AND e.harness_session IS NULL))
),
scoped_matches AS (
  SELECT 'session' AS kind, e.project AS project, e.owner_session AS scope_key, e.id AS id, e.ts AS ts
  FROM events e
  WHERE e.owner_session IN (SELECT key FROM session_keys)
  UNION
  SELECT 'unlinked', e.project, '', e.id, e.ts
  FROM events e
  JOIN unlinked_scopes us ON us.project = e.project
  WHERE e.run_id IS NOT NULL AND e.start_id IS NOT NULL
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_open uo WHERE uo.project = e.project AND uo.session = e.start_session
    )
    AND NOT EXISTS (
      SELECT 1 FROM unlinked_bound ub
      WHERE ub.project = e.project
        AND ub.session = COALESCE(e.start_session, '')
        AND ub.caller = COALESCE(e.run_caller, '')
    )
  UNION
  SELECT 'session', e.project, q.harness_session, e.id, e.ts
  FROM events e
  JOIN workflow_events q
    ON q.id = CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.question_event_id') END
   AND q.project = e.project
  WHERE e.emitter = 'jaxos' AND e.harness_session IS NULL
    AND q.harness_session IN (SELECT key FROM session_keys)
  UNION
  SELECT 'session', e.project, q.harness_session, e.id, e.ts
  FROM events e
  JOIN workflow_events q
    ON q.id = CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.reference_event_id') END
   AND q.project = e.project
  WHERE e.emitter = 'jaxos' AND e.harness_session IS NULL
    AND q.harness_session IN (SELECT key FROM session_keys)
),
ranked AS (
  SELECT kind, project, scope_key, id, ts,
         ROW_NUMBER() OVER (PARTITION BY project, kind, scope_key ORDER BY ts DESC, id DESC) AS rn
  FROM (
    SELECT kind, project, scope_key, id, ts FROM project_last
    UNION ALL
    SELECT kind, project, scope_key, id, ts FROM scoped_matches
  )
)
SELECT r.kind, r.project, r.scope_key, r.ts,
       CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.tool') END AS tool
FROM ranked r
JOIN workflow_events e ON e.id = r.id
WHERE r.rn = 1`

type hubTimelineSelection struct {
	key hubScopeKey
	id  int64
}

func (s *hubSnapshot) loadHubTimelines(scopes *hubActivityScopes, limit int) (map[hubScopeKey][]HubTimelineEvent, error) {
	result := make(map[hubScopeKey][]HubTimelineEvent, len(scopes.keys))
	for _, key := range scopes.keys {
		result[key] = []HubTimelineEvent{}
	}
	selected := make([]hubTimelineSelection, 0)
	err := s.queryRows(
		hubTimelinesQuery,
		[]any{scopes.projectsJSON, scopes.sessionKeysJSON, scopes.unlinkedScopesJSON, limit},
		func(rows *sql.Rows) error {
			for rows.Next() {
				var project, kind, scopeKey string
				var id int64
				if err := rows.Scan(&project, &kind, &scopeKey, &id); err != nil {
					return err
				}
				selected = append(selected, hubTimelineSelection{
					key: hubScopeKey{kind: kind, project: project, key: scopeKey},
					id:  id,
				})
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	idsSet := make(map[int64]struct{})
	for _, item := range selected {
		idsSet[item.id] = struct{}{}
	}
	events := make(map[int64]HubTimelineEvent)
	if len(idsSet) > 0 {
		idsJSON, err := hubJSONList(idList(idsSet))
		if err != nil {
			return nil, err
		}
		err = s.queryRows(
			`SELECT id, ts, type, pane, role, emitter, payload FROM workflow_events
			 WHERE id IN (SELECT value FROM json_each(?))`, []any{idsJSON}, func(rows *sql.Rows) error {
				for rows.Next() {
					var event HubTimelineEvent
					var pane, role, payload sql.NullString
					if err := rows.Scan(&event.ID, &event.Ts, &event.Type, &pane, &role, &event.Emitter, &payload); err != nil {
						return err
					}
					if pane.Valid {
						value := pane.String
						event.Pane = &value
					}
					if role.Valid {
						value := role.String
						event.Role = &value
					}
					if payload.Valid {
						event.Payload = core.ProjectPayload(event.Type, parseStoredPayload(payload.String))
					}
					events[event.ID] = event
				}
				return nil
			})
		if err != nil {
			return nil, err
		}
	}
	for _, item := range selected {
		if event, ok := events[item.id]; ok {
			result[item.key] = append(result[item.key], event)
		}
	}
	return result, nil
}

func (s *hubSnapshot) loadHubNewest(scopes *hubActivityScopes) (map[hubScopeKey]*string, error) {
	result := make(map[hubScopeKey]*string)
	err := s.queryRows(
		hubNewestQuery,
		[]any{scopes.projectsJSON, scopes.sessionKeysJSON, scopes.unlinkedScopesJSON},
		func(rows *sql.Rows) error {
			for rows.Next() {
				var kind, project, scopeKey string
				var ts sql.NullString
				if err := rows.Scan(&kind, &project, &scopeKey, &ts); err != nil {
					return err
				}
				if ts.Valid {
					value := ts.String
					result[hubScopeKey{kind: kind, project: project, key: scopeKey}] = &value
				}
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadHubHeartbeats(scopes *hubActivityScopes, nowMs int64) (map[hubScopeKey][]int, error) {
	oldestMinute := core.FormatTS(time.UnixMilli(nowMs - 59*60_000))[:16]
	windowStart := oldestMinute + ":00.000Z"
	bucketsByScope := make(map[hubScopeKey]map[string]int)
	err := s.queryRows(
		hubHeartbeatQuery,
		[]any{scopes.projectsJSON, scopes.sessionKeysJSON, scopes.unlinkedScopesJSON, windowStart},
		func(rows *sql.Rows) error {
			for rows.Next() {
				var kind, project, scopeKey, minute string
				var count int
				if err := rows.Scan(&kind, &project, &scopeKey, &minute, &count); err != nil {
					return err
				}
				key := hubScopeKey{kind: kind, project: project, key: scopeKey}
				if bucketsByScope[key] == nil {
					bucketsByScope[key] = make(map[string]int)
				}
				bucketsByScope[key][minute] = count
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	result := make(map[hubScopeKey][]int, len(scopes.keys))
	for _, key := range scopes.keys {
		result[key] = heartbeatFromRows(bucketsByScope[key], nowMs)
	}
	return result, nil
}

func (s *hubSnapshot) loadHubLastActions(scopes *hubActivityScopes, nowMs int64) (map[hubScopeKey]*LastAction, error) {
	result := make(map[hubScopeKey]*LastAction)
	cutoff := core.FormatTS(time.UnixMilli(nowMs - LastActionWindow))
	err := s.queryRows(
		hubLastActionQuery,
		[]any{scopes.projectsJSON, scopes.sessionKeysJSON, scopes.unlinkedScopesJSON, cutoff, cutoff},
		func(rows *sql.Rows) error {
			for rows.Next() {
				var kind, project, scopeKey, ts string
				var tool sql.NullString
				if err := rows.Scan(&kind, &project, &scopeKey, &ts, &tool); err != nil {
					return err
				}
				if !tool.Valid || tool.String == "" {
					continue
				}
				result[hubScopeKey{kind: kind, project: project, key: scopeKey}] = &LastAction{Tool: tool.String, Ts: ts}
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (s *hubSnapshot) loadHubFreshness(projects []string, statusMtimes map[string]string) (map[string]int, error) {
	result := make(map[string]int)
	type freshnessRecord struct {
		Project string `json:"project"`
		Mtime   string `json:"mtime"`
	}
	records := make([]freshnessRecord, 0)
	for _, project := range projects {
		if mtime := statusMtimes[project]; mtime != "" {
			records = append(records, freshnessRecord{Project: project, Mtime: mtime})
		}
	}
	if len(records) == 0 {
		return result, nil
	}
	encoded, err := json.Marshal(records)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT json_extract(value, '$.project') AS project, COUNT(e.id)
		 FROM json_each(?)
		 LEFT JOIN workflow_events e
		   ON e.project = json_extract(value, '$.project')
		  AND e.emitter != 'jaxos'
		  AND e.ts > json_extract(value, '$.mtime')
		 GROUP BY project`, []any{string(encoded)}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project string
				var count int
				if err := rows.Scan(&project, &count); err != nil {
					return err
				}
				result[project] = count
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return result, nil
}

func loadHubActivityData(
	s *hubSnapshot,
	projects []string,
	seatsByProject map[string][]HubSessionSeat,
	runs *hubRunSelection,
	bindings *runBindingIndex,
	statusMtimes map[string]string,
	nowMs int64,
) (*hubActivityData, error) {
	data := newHubActivityData(nowMs)
	freshness, err := s.loadHubFreshness(projects, statusMtimes)
	if err != nil {
		return nil, err
	}
	data.freshness = freshness
	if len(projects) == 0 {
		return data, nil
	}
	scopes, err := buildHubActivityScopes(projects, seatsByProject, runs, bindings)
	if err != nil {
		return nil, err
	}
	data.timelines, err = s.loadHubTimelines(scopes, timelineLimit)
	if err != nil {
		return nil, err
	}
	data.newest, err = s.loadHubNewest(scopes)
	if err != nil {
		return nil, err
	}
	data.heartbeats, err = s.loadHubHeartbeats(scopes, nowMs)
	if err != nil {
		return nil, err
	}
	data.lastActions, err = s.loadHubLastActions(scopes, nowMs)
	if err != nil {
		return nil, err
	}
	return data, nil
}

// heartbeatFromRows folds indexed rows into 60 one-minute buckets.
func heartbeatFromRows(rows map[string]int, nowMs int64) []int {
	out := make([]int, 0, heartbeatBuckets)
	for i := heartbeatBuckets - 1; i >= 0; i-- {
		minute := core.FormatTS(time.UnixMilli(nowMs - int64(i)*60_000))[:16]
		out = append(out, rows[minute])
	}
	return out
}
