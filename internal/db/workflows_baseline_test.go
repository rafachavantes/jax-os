package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	baselineFixtureVersion = 2
	baselineProject        = "proj"
	baselineArchiveProject = "archive"
	baselineClaudeSession  = "11111111-2222-3333-4444-555555555551"
	baselineBuilderSession = "11111111-2222-3333-4444-555555555552"
	baselineCodexThread    = "11111111-2222-3333-4444-555555555553"
	baselineActiveRunID    = "111111111111"
	baselineDoneRunID      = "222222222222"
	baselineWindowTrial    = 20
)

func baselineNow() time.Time {
	return time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
}

func seedHubFacts(t *testing.T, h *DbHandle, now time.Time) int64 {
	t.Helper()
	claudeSession := baselineClaudeSession
	builderSession := baselineBuilderSession
	codexThread := baselineCodexThread
	pane := "%1"
	incarnation := "10:20"
	insertRawEvent(t, h, baselineProject, "turn-started", "claude-userprompt", core.FormatTS(now.Add(-3*time.Minute)), &pane, &incarnation, &claudeSession, map[string]any{})
	insertRawEvent(t, h, baselineProject, "turn-stopped", "claude-stop", core.FormatTS(now.Add(-2*time.Minute)), &pane, &incarnation, &claudeSession, map[string]any{
		"capsule_status": "needs_input", "capsule_rule": "classified", "message_tail": "Ship it?",
	})
	questionID := insertRawEvent(t, h, baselineProject, "question", "claude-pretool", core.FormatTS(now.Add(-time.Minute)), &pane, &incarnation, &claudeSession, map[string]any{
		"tool_use_id": "tu-baseline", "questions": []any{map[string]any{"question": "Ship it?"}}, "delivery": "pending",
	})
	insertRawEvent(t, h, baselineProject, "run-started", "wrapper", core.FormatTS(now.Add(-30*time.Second)), nil, nil, &builderSession, map[string]any{
		"run_id": baselineActiveRunID, "role": "builder", "phase": "p1", "runtime": "claude",
		"kind": "build", "target": "feat/example", "caller": "claude", "caller_session": builderSession,
		"model": "m", "effort": "high", "session": builderSession, "repo": "repo",
	})
	insertRawEvent(t, h, baselineProject, "turn-started", "codex-userprompt", core.FormatTS(now.Add(-20*time.Second)), nil, nil, &codexThread, map[string]any{})
	return questionID
}

func addCompletedRunPair(t *testing.T, h *DbHandle, now time.Time, project, runID, session string) {
	t.Helper()
	insertRawEvent(t, h, project, "run-started", "wrapper", core.FormatTS(now.Add(-15*time.Second)), nil, nil, &session, map[string]any{
		"run_id": runID, "role": "builder", "phase": "p1", "runtime": "claude",
		"kind": "build", "target": "feat/done", "caller": "claude", "caller_session": session,
		"model": "m", "effort": "high", "session": session, "repo": "repo",
	})
	insertRawEvent(t, h, project, "run-finished", "wrapper", core.FormatTS(now.Add(-10*time.Second)), nil, nil, &session, map[string]any{
		"run_id": runID, "role": "builder", "phase": "p1", "exit_code": 0,
		"contract_status": "ok", "report_path": "/r", "summary": "ok",
		"head_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "result": "success",
	})
}

type addedSessionIdentity struct {
	pane    string
	session string
}

func baselineAddedSessions() []addedSessionIdentity {
	sessions := make([]addedSessionIdentity, 0, 8)
	for i := 0; i < 8; i++ {
		sessions = append(sessions, addedSessionIdentity{
			pane:    fmt.Sprintf("%%%d", 10+i),
			session: fmt.Sprintf("44444444-4444-4444-4444-%012d", i+1),
		})
	}
	return sessions
}

func baselineLive(sessions bool) (LiveSnapshot, *core.CodexSnapshot, map[string]core.CodexTerminalBinding) {
	incarnation := "10:20"
	live := testLive("%1", incarnation)
	live.PaneIDs["%2"] = struct{}{}
	live.PaneCommands["%2"] = "codex"
	if sessions {
		for _, added := range baselineAddedSessions() {
			live.PaneIDs[added.pane] = struct{}{}
			live.PaneCommands[added.pane] = "claude"
		}
	}
	owner := baselineProject
	snapshot := &core.CodexSnapshot{
		Ok:              true,
		LoadedThreadIDs: []string{baselineCodexThread},
		Threads: []core.CodexThread{{
			ThreadID: baselineCodexThread, Owner: &owner, Source: "cli", Status: "active",
		}},
	}
	terminals := map[string]core.CodexTerminalBinding{
		baselineCodexThread: {
			Project:  baselineProject,
			Terminal: core.CodexTerminal{Pane: "%2", TmuxIncarnation: incarnation, Session: "agent"},
		},
	}
	return live, snapshot, terminals
}

func readBaselineHub(h *DbHandle, live LiveSnapshot, snapshot *core.CodexSnapshot, terminals map[string]core.CodexTerminalBinding, nowMs int64) (HubEnvelopeData, int, error) {
	reader := *h.Reader()
	queries := 0
	reader.onQuery = func(string) { queries++ }
	data, err := GetHubData(
		context.Background(), &reader, live, nil, snapshot, nowMs, true, nil, nil, false, nil, terminals,
		func(string, int64) bool { return true },
	)
	return data, queries, err
}

type readerFacts struct {
	Projects                 []string `json:"projects"`
	Pane                     string   `json:"pane"`
	PaneLive                 bool     `json:"pane_live"`
	PaneWorking              bool     `json:"pane_working"`
	PaneRuntime              string   `json:"pane_runtime"`
	PaneHarnessSession       string   `json:"pane_harness_session"`
	CapsuleStatus            string   `json:"capsule_status"`
	CapsuleAnswerable        bool     `json:"capsule_answerable"`
	QuestionID               int64    `json:"question_id"`
	QuestionAnswerable       bool     `json:"question_answerable"`
	ProjectQuestionID        int64    `json:"project_question_id"`
	ActiveRunID              string   `json:"active_run_id"`
	ActiveRunKind            string   `json:"active_run_kind"`
	ActiveRunRuntime         string   `json:"active_run_runtime"`
	ActiveRunRole            string   `json:"active_run_role"`
	ActiveRunCount           int      `json:"active_run_count"`
	ActiveRunsCount          int      `json:"active_runs_count"`
	CodexThreadID            string   `json:"codex_thread_id"`
	CodexStatus              string   `json:"codex_status"`
	CodexSourceOK            bool     `json:"codex_source_ok"`
	CodexTerminalPane        string   `json:"codex_terminal_pane"`
	CodexTerminalIncarnation string   `json:"codex_terminal_incarnation"`
	CodexTerminalSession     string   `json:"codex_terminal_session"`
	PaneCount                int      `json:"pane_count"`
	SeatCount                int      `json:"seat_count"`
	SeatSessions             []string `json:"seat_sessions"`
}

func expectedReaderFacts(questionID int64, sessions bool) readerFacts {
	seatSessions := []string{baselineClaudeSession, baselineCodexThread}
	paneCount, seatCount := 1, 2
	if sessions {
		paneCount, seatCount = 9, 10
		for _, added := range baselineAddedSessions() {
			seatSessions = append(seatSessions, added.session)
		}
	}
	sort.Strings(seatSessions)
	return readerFacts{
		Projects:                 []string{baselineProject},
		Pane:                     "%1",
		PaneLive:                 true,
		PaneWorking:              false,
		PaneRuntime:              "claude",
		PaneHarnessSession:       baselineClaudeSession,
		CapsuleStatus:            "needs_input",
		CapsuleAnswerable:        true,
		QuestionID:               questionID,
		QuestionAnswerable:       true,
		ProjectQuestionID:        questionID,
		ActiveRunID:              baselineActiveRunID,
		ActiveRunKind:            "build",
		ActiveRunRuntime:         "claude",
		ActiveRunRole:            "builder",
		ActiveRunCount:           1,
		ActiveRunsCount:          1,
		CodexThreadID:            baselineCodexThread,
		CodexStatus:              "active",
		CodexSourceOK:            true,
		CodexTerminalPane:        "%2",
		CodexTerminalIncarnation: "10:20",
		CodexTerminalSession:     "agent",
		PaneCount:                paneCount,
		SeatCount:                seatCount,
		SeatSessions:             seatSessions,
	}
}

func verifyHubFacts(data HubEnvelopeData, expectedQuestionID int64, sessions bool) (readerFacts, error) {
	projects := make([]string, 0, len(data.ByProject))
	for name := range data.ByProject {
		projects = append(projects, name)
	}
	sort.Strings(projects)
	if len(projects) != 1 || projects[0] != baselineProject {
		return readerFacts{}, fmt.Errorf("owner projects = %v, want [%s]", projects, baselineProject)
	}
	proj, ok := data.ByProject[baselineProject]
	if !ok {
		return readerFacts{}, fmt.Errorf("missing project %s", baselineProject)
	}
	expectedPanes := 1
	if sessions {
		expectedPanes = 9
	}
	if len(proj.Panes) != expectedPanes {
		return readerFacts{}, fmt.Errorf("pane count = %d, want %d", len(proj.Panes), expectedPanes)
	}
	var pane *HubPane
	for i := range proj.Panes {
		if proj.Panes[i].Pane == "%1" && proj.Panes[i].TmuxIncarnation == "10:20" {
			pane = &proj.Panes[i]
			break
		}
	}
	if pane == nil {
		return readerFacts{}, fmt.Errorf("missing pane %%1:10:20")
	}
	switch {
	case pane.HarnessSession == nil:
		return readerFacts{}, fmt.Errorf("pane harness session = nil")
	case pane.Capsule == nil:
		return readerFacts{}, fmt.Errorf("pane capsule = nil")
	case pane.PendingQuestion == nil:
		return readerFacts{}, fmt.Errorf("pane pending question = nil")
	case pane.PendingQuestion.Pane != "%1" || pane.PendingQuestion.TmuxIncarnation != "10:20":
		return readerFacts{}, fmt.Errorf("pending question target = %+v", pane.PendingQuestion)
	case pane.QuestionAnswerable == nil:
		return readerFacts{}, fmt.Errorf("question answerable = nil")
	case proj.PendingQuestion == nil:
		return readerFacts{}, fmt.Errorf("project pending question = nil")
	case proj.ActiveRun == nil:
		return readerFacts{}, fmt.Errorf("active run = nil")
	case proj.ActiveRun.Kind == nil || proj.ActiveRun.Runtime == nil:
		return readerFacts{}, fmt.Errorf("active run state = %+v", proj.ActiveRun)
	}
	activeRole := ""
	if len(proj.ActiveRuns) > 0 {
		activeRole = proj.ActiveRuns[0].Role
	}
	if len(proj.CodexSessions) != 1 {
		return readerFacts{}, fmt.Errorf("codex sessions = %+v", proj.CodexSessions)
	}
	codex := proj.CodexSessions[0]
	if codex.Terminal == nil {
		return readerFacts{}, fmt.Errorf("codex terminal = nil")
	}
	if proj.Split == nil {
		return readerFacts{}, fmt.Errorf("missing session split")
	}
	seatSessions := make([]string, 0, len(proj.Split.Seats))
	seenSeats := make(map[string]struct{}, len(proj.Split.Seats))
	for _, seat := range proj.Split.Seats {
		if seat.SessionID == nil {
			return readerFacts{}, fmt.Errorf("seat without session id: %+v", seat)
		}
		if _, dup := seenSeats[*seat.SessionID]; dup {
			return readerFacts{}, fmt.Errorf("duplicate seat session %s", *seat.SessionID)
		}
		seenSeats[*seat.SessionID] = struct{}{}
		seatSessions = append(seatSessions, *seat.SessionID)
	}
	sort.Strings(seatSessions)
	if sessions {
		for _, added := range baselineAddedSessions() {
			if _, ok := seenSeats[added.session]; !ok {
				return readerFacts{}, fmt.Errorf("missing added session owner %s", added.session)
			}
			found := false
			for _, candidate := range proj.Panes {
				if candidate.Pane == added.pane && candidate.Live && candidate.HarnessSession != nil && *candidate.HarnessSession == added.session {
					found = true
					break
				}
			}
			if !found {
				return readerFacts{}, fmt.Errorf("missing added live pane %s for %s", added.pane, added.session)
			}
		}
	}
	actual := readerFacts{
		Projects:                 projects,
		Pane:                     pane.Pane,
		PaneLive:                 pane.Live,
		PaneWorking:              pane.Working,
		PaneRuntime:              pane.Runtime,
		PaneHarnessSession:       *pane.HarnessSession,
		CapsuleStatus:            pane.Capsule.Status,
		CapsuleAnswerable:        pane.Capsule.Answerable,
		QuestionID:               pane.PendingQuestion.EventID,
		QuestionAnswerable:       *pane.QuestionAnswerable,
		ProjectQuestionID:        proj.PendingQuestion.EventID,
		ActiveRunID:              proj.ActiveRun.RunID,
		ActiveRunKind:            *proj.ActiveRun.Kind,
		ActiveRunRuntime:         *proj.ActiveRun.Runtime,
		ActiveRunRole:            activeRole,
		ActiveRunCount:           proj.ActiveRun.Count,
		ActiveRunsCount:          len(proj.ActiveRuns),
		CodexThreadID:            codex.ThreadID,
		CodexStatus:              codex.Status,
		CodexSourceOK:            codex.SourceOk,
		CodexTerminalPane:        codex.Terminal.Pane,
		CodexTerminalIncarnation: codex.Terminal.TmuxIncarnation,
		CodexTerminalSession:     codex.Terminal.Session,
		PaneCount:                len(proj.Panes),
		SeatCount:                len(proj.Split.Seats),
		SeatSessions:             seatSessions,
	}
	expected := expectedReaderFacts(expectedQuestionID, sessions)
	if !reflect.DeepEqual(actual, expected) {
		return readerFacts{}, fmt.Errorf("hub facts mismatch:\n got: %+v\nwant: %+v", actual, expected)
	}
	return actual, nil
}

func TestFixtureHubFacts(t *testing.T) {
	h := openTestHandle(t)
	if mode := scanReaderOne[string](t, h.Reader(), "PRAGMA journal_mode"); mode != "wal" {
		t.Fatalf("journal_mode = %q, want wal", mode)
	}
	now := baselineNow()
	questionID := seedHubFacts(t, h, now)
	if questionID != 3 {
		t.Fatalf("fixed question id = %d, want 3", questionID)
	}
	live, snapshot, terminals := baselineLive(false)
	data, _, err := readBaselineHub(h, live, snapshot, terminals, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := verifyHubFacts(data, questionID, false); err != nil {
		t.Fatal(err)
	}

	addCompletedRunPair(t, h, now, baselineProject, baselineDoneRunID, baselineBuilderSession)
	data, _, err = readBaselineHub(h, live, snapshot, terminals, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := verifyHubFacts(data, questionID, false); err != nil {
		t.Fatal(err)
	}
	if data.ByProject[baselineProject].LastRun == nil || data.ByProject[baselineProject].LastRun.RunID != baselineDoneRunID {
		t.Fatalf("completed pair last run = %+v", data.ByProject[baselineProject].LastRun)
	}

	seedBaselineHistory(t, h, now, baselineArchiveProject, 4)
	if inversions := scanReaderOne[int](t, h.Reader(), `SELECT COUNT(*) FROM (
		SELECT ts, lag(ts) OVER (ORDER BY id) AS prev FROM workflow_events WHERE project = 'archive'
	) WHERE ts <= prev`); inversions != 0 {
		t.Fatal("history timestamps must increase with event IDs")
	}
}

type readerCondition struct {
	Name          string
	HistoryEvents int
	HistoryTarget string
	Sessions      bool
}

type queryPlan struct {
	Label     string `json:"label"`
	Detail    string `json:"detail"`
	UsesIndex bool   `json:"uses_index"`
	Scan      bool   `json:"scan"`
}

type readerSample struct {
	Condition       string      `json:"condition"`
	Trial           int         `json:"trial"`
	FixtureVersion  int         `json:"fixture_version"`
	DurationUS      int64       `json:"duration_us"`
	EncodeUS        int64       `json:"encode_us"`
	Success         bool        `json:"success"`
	FailureCategory string      `json:"failure_category,omitempty"`
	CacheState      string      `json:"cache_state"`
	ClientCount     int         `json:"client_count"`
	QueryCount      int         `json:"query_count"`
	ResponseBytes   int         `json:"response_bytes"`
	EventRows       int         `json:"event_rows"`
	Facts           readerFacts `json:"facts"`
	QueryPlans      []queryPlan `json:"query_plans"`
}

func seedBaselineHistory(t *testing.T, h *DbHandle, now time.Time, project string, events int) {
	t.Helper()
	if events == 0 {
		return
	}
	if events%2 != 0 {
		t.Fatalf("history events must be even: %d", events)
	}
	pairs := events / 2
	base := now.Add(-45 * 24 * time.Hour)
	startPayload := `{"phase":"p1","runtime":"codex","kind":"spec","target":"x","caller":"codex","caller_session":"s","model":"m","effort":"high","session":"sess","repo":"repo"}`
	finishPayload := `{"phase":"p1","exit_code":0,"contract_status":"ok","report_path":"/r","summary":"ok","head_sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","result":"success"}`
	ctx := context.Background()
	err := h.Writer().WriteTx(ctx, func(tx *Tx) error {
		stmt, err := tx.conn.PrepareContext(ctx,
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery)
			 VALUES (?, ?, ?, 'builder', ?, 'deterministic', 'wrapper', ?, 'local')`)
		if err != nil {
			return err
		}
		defer func() { _ = stmt.Close() }()
		for i := 0; i < pairs; i++ {
			runID := fmt.Sprintf("%012x", i+1)
			start := base.Add(-time.Duration(pairs-i) * 2 * time.Millisecond)
			startTs := core.FormatTS(start)
			finishTs := core.FormatTS(start.Add(time.Millisecond))
			if _, err := stmt.ExecContext(ctx, startTs, runID, project, "run-started", startPayload); err != nil {
				return err
			}
			if _, err := stmt.ExecContext(ctx, finishTs, runID, project, "run-finished", finishPayload); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed history: %v", err)
	}
}

func seedAddedSessions(t *testing.T, h *DbHandle, now time.Time) {
	t.Helper()
	incarnation := "10:20"
	for i, added := range baselineAddedSessions() {
		insertRawEvent(t, h, baselineProject, "turn-started", "claude-userprompt",
			core.FormatTS(now.Add(-time.Duration(5+i)*time.Minute)), &added.pane, &incarnation, &added.session, map[string]any{})
	}
}

func readQueryPlans(t *testing.T, h *DbHandle, nowMs int64) []queryPlan {
	t.Helper()
	windowStart := core.FormatTS(time.UnixMilli(nowMs - HubWindowMs))
	paneKey := core.PaneKey("%1", "10:20")
	cases := []struct {
		label string
		query string
		args  []any
	}{
		{
			label: "membership",
			query: `SELECT project, MAX(ts) AS newest FROM workflow_events
			 WHERE emitter != 'jaxos' AND ts > ? GROUP BY project ORDER BY newest DESC`,
			args: []any{windowStart},
		},
		{
			label: "current-owner-session",
			query: "SELECT project, registered_at FROM workflow_sessions WHERE pane_key = ?",
			args:  []any{paneKey},
		},
		{
			label: "current-owner-event",
			query: "SELECT project, ts FROM workflow_events WHERE pane_key = ? AND " + paneAgentFilter + " ORDER BY id DESC LIMIT 1",
			args:  []any{paneKey},
		},
	}
	plans := make([]queryPlan, 0)
	for _, item := range cases {
		err := h.Reader().query(context.Background(), func(conn *sql.Conn) error {
			rows, err := conn.QueryContext(context.Background(), "EXPLAIN QUERY PLAN "+item.query, item.args...)
			if err != nil {
				return err
			}
			defer func() { _ = rows.Close() }()
			for rows.Next() {
				var id, parent, notUsed int
				var detail string
				if err := rows.Scan(&id, &parent, &notUsed, &detail); err != nil {
					return err
				}
				plans = append(plans, queryPlan{
					Label:     item.label,
					Detail:    detail,
					UsesIndex: strings.Contains(detail, "USING INDEX") || strings.Contains(detail, "USING COVERING INDEX"),
					Scan:      strings.Contains(detail, "SCAN"),
				})
			}
			return rows.Err()
		})
		if err != nil {
			t.Fatalf("explain %s: %v", item.label, err)
		}
	}
	return plans
}

func runReaderTrial(t *testing.T, cond readerCondition, trial int) (readerSample, error) {
	now := baselineNow()
	t.Helper()
	h := openTestHandle(t)
	if mode := scanReaderOne[string](t, h.Reader(), "PRAGMA journal_mode"); mode != "wal" {
		return readerSample{}, fmt.Errorf("journal_mode = %q", mode)
	}
	questionID := seedHubFacts(t, h, now)
	if cond.HistoryEvents > 0 {
		seedBaselineHistory(t, h, now, cond.HistoryTarget, cond.HistoryEvents)
	}
	if cond.Sessions {
		seedAddedSessions(t, h, now)
	}
	expectedRows := 5 + cond.HistoryEvents
	if cond.Sessions {
		expectedRows += 8
	}
	if rows := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); rows != expectedRows {
		return readerSample{}, fmt.Errorf("event row count = %d, want %d", rows, expectedRows)
	}

	live, snapshot, terminals := baselineLive(cond.Sessions)
	sample := readerSample{
		Condition:      cond.Name,
		Trial:          trial,
		FixtureVersion: baselineFixtureVersion,
		CacheState:     "cold",
		ClientCount:    1,
		EventRows:      expectedRows,
	}

	start := time.Now()
	data, queries, getErr := readBaselineHub(h, live, snapshot, terminals, now.UnixMilli())
	sample.DurationUS = time.Since(start).Microseconds()
	sample.QueryCount = queries
	if getErr != nil {
		sample.Success = false
		sample.FailureCategory = "get_hub_data_error"
	} else {
		encodeStart := time.Now()
		encoded, encodeErr := json.Marshal(data)
		sample.EncodeUS = time.Since(encodeStart).Microseconds()
		switch {
		case encodeErr != nil:
			sample.Success = false
			sample.FailureCategory = "marshal_error"
		case len(encoded) == 0:
			sample.Success = false
			sample.FailureCategory = "missing_output"
		default:
			sample.ResponseBytes = len(encoded)
			facts, verifyErr := verifyHubFacts(data, questionID, cond.Sessions)
			if verifyErr != nil {
				return readerSample{}, fmt.Errorf("fact mismatch: %w", verifyErr)
			}
			sample.Facts = facts
			sample.Success = true
		}
	}
	sample.QueryPlans = readQueryPlans(t, h, now.UnixMilli())
	return sample, nil
}

func TestBaselineReader(t *testing.T) {
	if os.Getenv("JAXOS_BASELINE") != "1" {
		t.Skip("set JAXOS_BASELINE=1 to run baseline reader workloads")
	}
	conditions := []readerCondition{
		{Name: "history-0"},
		{Name: "unrelated-5000", HistoryEvents: 5000, HistoryTarget: baselineArchiveProject},
		{Name: "same-project-5000", HistoryEvents: 5000, HistoryTarget: baselineProject},
		{Name: "unrelated-50000", HistoryEvents: 50000, HistoryTarget: baselineArchiveProject},
		{Name: "same-project-50000", HistoryEvents: 50000, HistoryTarget: baselineProject},
		{Name: "unrelated-5000-sessions", HistoryEvents: 5000, HistoryTarget: baselineArchiveProject, Sessions: true},
	}
	for _, cond := range conditions {
		t.Run(cond.Name, func(t *testing.T) {
			measured := 0
			for trial := 0; trial <= baselineWindowTrial; trial++ {
				ok := t.Run(fmt.Sprintf("trial-%02d", trial), func(t *testing.T) {
					sample, fixtureErr := runReaderTrial(t, cond, trial)
					if fixtureErr != nil {
						t.Fatal(fixtureErr)
					}
					if trial == 0 && !sample.Success {
						t.Fatal("fixture warm-up failed")
					}
					if trial > 0 {
						encoded, err := json.Marshal(sample)
						if err != nil {
							t.Fatal(err)
						}
						t.Logf("BASELINE %s", encoded)
						measured++
					}
				})
				if !ok {
					break
				}
			}
			if measured != baselineWindowTrial {
				t.Fatalf("reported %d measured samples, want %d", measured, baselineWindowTrial)
			}
		})
	}
}
