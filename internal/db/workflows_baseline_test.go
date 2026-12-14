package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	baselineFixtureVersion = 1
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

type hubFixtureIDs struct {
	questionEventID int64
}

func seedHubFacts(t *testing.T, h *DbHandle, now time.Time) hubFixtureIDs {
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
	return hubFixtureIDs{questionEventID: questionID}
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

func baselineLive(sessions bool) (LiveSnapshot, *core.CodexSnapshot, map[string]core.CodexTerminalBinding) {
	incarnation := "10:20"
	live := testLive("%1", incarnation)
	live.PaneIDs["%2"] = struct{}{}
	live.PaneCommands["%2"] = "codex"
	if sessions {
		for i := 0; i < 8; i++ {
			pane := fmt.Sprintf("%%%d", 10+i)
			live.PaneIDs[pane] = struct{}{}
			live.PaneCommands[pane] = "claude"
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
	ActiveRunID              string   `json:"active_run_id"`
	ActiveRunKind            string   `json:"active_run_kind"`
	ActiveRunRole            string   `json:"active_run_role"`
	CodexThreadID            string   `json:"codex_thread_id"`
	CodexStatus              string   `json:"codex_status"`
	CodexTerminalPane        string   `json:"codex_terminal_pane"`
	CodexTerminalIncarnation string   `json:"codex_terminal_incarnation"`
	PaneCount                int      `json:"pane_count"`
	SeatCount                int      `json:"seat_count"`
	SeatSessions             []string `json:"seat_sessions"`
}

func verifyHubFacts(data HubEnvelopeData, expectedQuestionID int64, sessions bool) (readerFacts, error) {
	projects := make([]string, 0, len(data.ByProject))
	for name := range data.ByProject {
		projects = append(projects, name)
	}
	sort.Strings(projects)
	if strings.Join(projects, ",") != baselineProject {
		return readerFacts{}, fmt.Errorf("owner projects = %v, want [proj]", projects)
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
		}
	}
	if pane == nil {
		return readerFacts{}, fmt.Errorf("missing pane %%1:10:20")
	}
	if !pane.Live || pane.Working || pane.Runtime != "claude" {
		return readerFacts{}, fmt.Errorf("pane state live=%v working=%v runtime=%s", pane.Live, pane.Working, pane.Runtime)
	}
	if pane.HarnessSession == nil || *pane.HarnessSession != baselineClaudeSession {
		return readerFacts{}, fmt.Errorf("pane harness session = %v", pane.HarnessSession)
	}
	if pane.Capsule == nil || pane.Capsule.Status != "needs_input" || !pane.Capsule.Answerable {
		return readerFacts{}, fmt.Errorf("pane capsule = %+v", pane.Capsule)
	}
	if pane.PendingQuestion == nil || pane.PendingQuestion.EventID != expectedQuestionID {
		return readerFacts{}, fmt.Errorf("pane pending question = %+v, want id %d", pane.PendingQuestion, expectedQuestionID)
	}
	if pane.PendingQuestion.Pane != "%1" || pane.PendingQuestion.TmuxIncarnation != "10:20" {
		return readerFacts{}, fmt.Errorf("pending question target = %+v", pane.PendingQuestion)
	}
	if pane.QuestionAnswerable == nil || !*pane.QuestionAnswerable {
		return readerFacts{}, fmt.Errorf("question answerable = %v", pane.QuestionAnswerable)
	}
	if proj.PendingQuestion == nil || proj.PendingQuestion.EventID != expectedQuestionID {
		return readerFacts{}, fmt.Errorf("project pending question = %+v", proj.PendingQuestion)
	}
	if proj.ActiveRun == nil || proj.ActiveRun.RunID != baselineActiveRunID {
		return readerFacts{}, fmt.Errorf("active run = %+v", proj.ActiveRun)
	}
	if proj.ActiveRun.Count != 1 || proj.ActiveRun.Kind == nil || *proj.ActiveRun.Kind != "build" ||
		proj.ActiveRun.Runtime == nil || *proj.ActiveRun.Runtime != "claude" {
		return readerFacts{}, fmt.Errorf("active run state = %+v", proj.ActiveRun)
	}
	if len(proj.ActiveRuns) != 1 || proj.ActiveRuns[0].RunID != baselineActiveRunID || proj.ActiveRuns[0].Role != "builder" {
		return readerFacts{}, fmt.Errorf("active runs = %+v", proj.ActiveRuns)
	}
	if len(proj.CodexSessions) != 1 {
		return readerFacts{}, fmt.Errorf("codex sessions = %+v", proj.CodexSessions)
	}
	codex := proj.CodexSessions[0]
	if codex.ThreadID != baselineCodexThread || codex.Status != "active" || !codex.SourceOk {
		return readerFacts{}, fmt.Errorf("codex session = %+v", codex)
	}
	if codex.Terminal == nil || codex.Terminal.Pane != "%2" || codex.Terminal.TmuxIncarnation != "10:20" || codex.Terminal.Session != "agent" {
		return readerFacts{}, fmt.Errorf("codex terminal = %+v", codex.Terminal)
	}
	if proj.Split == nil {
		return readerFacts{}, fmt.Errorf("missing session split")
	}
	expectedSeats := 2
	if sessions {
		expectedSeats = 10
	}
	if len(proj.Split.Seats) != expectedSeats {
		return readerFacts{}, fmt.Errorf("seat count = %d, want %d", len(proj.Split.Seats), expectedSeats)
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
		for i := 0; i < 8; i++ {
			paneName := fmt.Sprintf("%%%d", 10+i)
			sessionID := fmt.Sprintf("44444444-4444-4444-4444-%012d", i+1)
			if _, ok := seenSeats[sessionID]; !ok {
				return readerFacts{}, fmt.Errorf("missing added session owner %s", sessionID)
			}
			found := false
			for _, candidate := range proj.Panes {
				if candidate.Pane == paneName && candidate.Live && candidate.HarnessSession != nil && *candidate.HarnessSession == sessionID {
					found = true
				}
			}
			if !found {
				return readerFacts{}, fmt.Errorf("missing added live pane %s for %s", paneName, sessionID)
			}
		}
	}
	return readerFacts{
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
		ActiveRunID:              proj.ActiveRun.RunID,
		ActiveRunKind:            *proj.ActiveRun.Kind,
		ActiveRunRole:            proj.ActiveRuns[0].Role,
		CodexThreadID:            codex.ThreadID,
		CodexStatus:              codex.Status,
		CodexTerminalPane:        codex.Terminal.Pane,
		CodexTerminalIncarnation: codex.Terminal.TmuxIncarnation,
		PaneCount:                len(proj.Panes),
		SeatCount:                len(proj.Split.Seats),
		SeatSessions:             seatSessions,
	}, nil
}

func TestFixtureHubFacts(t *testing.T) {
	h := openTestHandle(t)
	if mode := scanReaderOne[string](t, h.Reader(), "PRAGMA journal_mode"); mode != "wal" {
		t.Fatalf("journal_mode = %q, want wal", mode)
	}
	now := baselineNow()
	ids := seedHubFacts(t, h, now)
	if ids.questionEventID != 3 {
		t.Fatalf("fixed question id = %d, want 3", ids.questionEventID)
	}
	live, snapshot, terminals := baselineLive(false)
	data, _, err := readBaselineHub(h, live, snapshot, terminals, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := verifyHubFacts(data, ids.questionEventID, false); err != nil {
		t.Fatal(err)
	}

	addCompletedRunPair(t, h, now, baselineProject, baselineDoneRunID, baselineBuilderSession)
	data, _, err = readBaselineHub(h, live, snapshot, terminals, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := verifyHubFacts(data, ids.questionEventID, false); err != nil {
		t.Fatal(err)
	}
	if data.ByProject[baselineProject].LastRun == nil || data.ByProject[baselineProject].LastRun.RunID != baselineDoneRunID {
		t.Fatalf("completed pair last run = %+v", data.ByProject[baselineProject].LastRun)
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
			startTs := core.FormatTS(base.Add(-time.Duration(i) * 2 * time.Millisecond))
			finishTs := core.FormatTS(base.Add(-time.Duration(i)*2*time.Millisecond + time.Millisecond))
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
	for i := 0; i < 8; i++ {
		pane := fmt.Sprintf("%%%d", 10+i)
		session := fmt.Sprintf("44444444-4444-4444-4444-%012d", i+1)
		insertRawEvent(t, h, baselineProject, "turn-started", "claude-userprompt",
			core.FormatTS(now.Add(-time.Duration(5+i)*time.Minute)), &pane, &incarnation, &session, map[string]any{})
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
	h, err := OpenFile(context.Background(), filepath.Join(t.TempDir(), "jaxos.db"))
	if err != nil {
		return readerSample{}, fmt.Errorf("open file: %w", err)
	}
	t.Cleanup(func() { _ = h.Close() })
	if mode := scanReaderOne[string](t, h.Reader(), "PRAGMA journal_mode"); mode != "wal" {
		return readerSample{}, fmt.Errorf("journal_mode = %q", mode)
	}
	ids := seedHubFacts(t, h, now)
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
			facts, verifyErr := verifyHubFacts(data, ids.questionEventID, cond.Sessions)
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
