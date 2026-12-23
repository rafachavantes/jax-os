package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func queryRows(ctx context.Context, reader *DbReader, query string, args []any, scan func(*sql.Rows) error) error {
	if reader.onQuery != nil {
		reader.onQuery(query)
	}
	return reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, query, args...)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		if err := scan(rows); err != nil {
			return err
		}
		return rows.Err()
	})
}

func (r *DbReader) WithQueryObserver(observe func()) *DbReader {
	c := *r
	prev := c.onQuery
	c.onQuery = func(q string) {
		if prev != nil {
			prev(q)
		}
		observe()
	}
	return &c
}

func queryRowScan(ctx context.Context, reader *DbReader, query string, args []any, dest ...any) error {
	if reader.onQuery != nil {
		reader.onQuery(query)
	}
	return reader.query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, query, args...).Scan(dest...)
	})
}

// ParseWorkflowTs parses a stored RFC3339 timestamp with JavaScript Date.parse
// tolerance; ok=false mirrors a non-finite date.
func ParseWorkflowTs(ts string) (int64, bool) {
	if ts == "" || len(ts) > 128 {
		return 0, false
	}
	layouts := []string{
		time.RFC3339Nano,
		"2006-01-02T15:04:05",
		"2006-01-02T15:04Z07:00",
		"2006-01-02",
	}
	for _, layout := range layouts {
		if parsed, err := time.Parse(layout, ts); err == nil {
			return parsed.UnixMilli(), true
		}
	}
	return 0, false
}

func ptrInt(v int) *int { return &v }

func deriveQuestion(messageTail *string) *string {
	if messageTail == nil || *messageTail == "" {
		return nil
	}
	lines := make([]string, 0)
	for _, raw := range strings.Split(*messageTail, "\n") {
		line := core.TrimJSWhitespace(strings.TrimSuffix(raw, "\r"))
		if line != "" {
			lines = append(lines, line)
		}
	}
	if len(lines) == 0 {
		return nil
	}
	chosen := lines[len(lines)-1]
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.Contains(lines[i], "?") {
			chosen = lines[i]
			break
		}
	}
	if len(chosen) > core.WorkflowLimitCapsuleExcerpt {
		chosen = truncateUTF16Units(chosen, core.WorkflowLimitCapsuleExcerpt)
	}
	return &chosen
}

func truncateUTF16Units(s string, max int) string {
	units := 0
	for i, r := range s {
		width := 1
		if r > 0xFFFF {
			width = 2
		}
		if units+width > max {
			return s[:i]
		}
		units += width
	}
	return s
}

func mergeFields(p map[string]any) (mergeAsk *float64, branch, target string) {
	ask, ok := jsonFloat(p["merge_ask"])
	if !ok {
		return nil, "", ""
	}
	mergeAsk = &ask
	if ask == 1 {
		b, bok := p["merge_branch"].(string)
		t, tok := p["merge_target"].(string)
		if bok && tok {
			return mergeAsk, b, t
		}
	}
	return mergeAsk, "", ""
}

func jsonFloat(value any) (float64, bool) {
	switch v := value.(type) {
	case float64:
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			return v, true
		}
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case json.Number:
		if f, err := v.Float64(); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
			return f, true
		}
	}
	return 0, false
}

func jsonNumber(value any) (int, bool) {
	switch v := value.(type) {
	case float64:
		if math.Trunc(v) == v {
			return int(v), true
		}
	case int:
		return v, true
	case int64:
		return int(v), true
	case json.Number:
		if n, err := v.Int64(); err == nil {
			return int(n), true
		}
	}
	return 0, false
}

func rawNumber(value any) *int {
	if n, ok := jsonNumber(value); ok {
		return ptrInt(n)
	}
	return nil
}

func capsuleFrom(status string, p map[string]any, rowID int64, rowTs string, answerable bool) *Capsule {
	mergeAsk, branch, target := mergeFields(p)
	var tail *string
	if text, ok := p["message_tail"].(string); ok {
		tail = &text
	}
	capsule := &Capsule{
		Status: status, Minutes: rawNumber(p["capsule_minutes"]), DeclaredAt: rowTs,
		EventID: rowID, MergeAsk: mergeAsk, Question: deriveQuestion(tail), Answerable: answerable,
	}
	if branch != "" && target != "" {
		capsule.MergeBranch = branch
		capsule.MergeTarget = target
	}
	return capsule
}

// --- membership -------------------------------------------------------------

func GetHubData(
	ctx context.Context,
	reader *DbReader,
	live LiveSnapshot,
	statusMtimes map[string]string,
	codex *core.CodexSnapshot,
	nowMs int64,
	tmuxSourceOK bool,
	childLogTail ChildLogTailFn,
	relToRepos RelToRepos,
	codexAbsent bool,
	sessionNames map[string]string,
	terminals map[string]core.CodexTerminalBinding,
	isAlive func(session string, eventID int64) bool,
) (HubEnvelopeData, error) {
	codexSource := "absent"
	if !codexAbsent {
		if codex == nil {
			codexSource = "failed"
		} else if codex.Ok {
			if codex.Truncated {
				codexSource = "truncated"
			} else {
				codexSource = "ok"
			}
		} else {
			codexSource = "failed"
		}
	}
	guard := newCodexBindingGuard(codex, codexSource)
	terminalsByThread := map[string]core.CodexTerminalBinding{}
	if tmuxSourceOK {
		terminalsByThread = terminals
	}
	var currentByPaneKey map[string]string
	var projects []string
	var historicalTruncated bool
	var evidence *hubSessionEvidence
	var runs *hubRunSelection
	var bindings *runBindingIndex
	var prefs map[string]ProjectPrefs
	var activity *hubActivityData
	var loopData *hubLoopData
	seatsByProject := make(map[string][]HubSessionSeat)
	err := withHubSnapshot(ctx, reader, func(s *hubSnapshot) error {
		var err error
		currentByPaneKey, err = s.currentProjectByPaneKey(live)
		if err != nil {
			return err
		}
		projects, historicalTruncated, err = s.hubMembership(currentByPaneKey, nowMs, statusMtimes, guard, terminalsByThread)
		if err != nil {
			return err
		}
		evidence, err = loadHubSessionEvidence(s, projects, live, codex, nowMs, currentByPaneKey, true, true)
		if err != nil {
			return err
		}
		seatPanes := make(map[string][]HubPane, len(projects))
		for _, project := range projects {
			panes := evidence.panesForProject(project, nil)
			seatPanes[project] = panes
			codexResult := evidence.codexResultForProject(project)
			seatsByProject[project] = SessionSeats(panes, codexResult.Sessions)
		}
		runs, bindings, err = loadHubRunSelection(s, projects, seatsByProject, seatPanes, tmuxSourceOK, codexSource)
		if err != nil {
			return err
		}
		activity, err = loadHubActivityData(s, projects, seatsByProject, runs, bindings, statusMtimes, nowMs)
		if err != nil {
			return err
		}
		loopData, err = s.loadHubLoopData(projects)
		if err != nil {
			return err
		}
		err = s.queryRows("SELECT project, pinned, hidden_at FROM project_prefs", nil, func(rows *sql.Rows) error {
			prefs, err = scanProjectPrefs(rows)
			return err
		})
		return err
	})
	if err != nil {
		return HubEnvelopeData{}, err
	}
	panesByProject := make(map[string][]HubPane, len(projects))
	codexByProject := make(map[string]CodexSessionsResult, len(projects))
	for _, project := range projects {
		panes := evidence.panesForProject(project, isAlive)
		panesByProject[project] = panes
		codexResult := evidence.codexResultForProject(project)
		if terminalsByThread != nil {
			for i := range codexResult.Sessions {
				binding, ok := terminalsByThread[codexResult.Sessions[i].ThreadID]
				if ok && binding.Project == project {
					terminal := binding.Terminal
					codexResult.Sessions[i].Terminal = &terminal
				}
			}
		}
		codexByProject[project] = codexResult
	}
	byProject := make(map[string]HubProject, len(projects))
	for _, project := range projects {
		panes := panesByProject[project]
		codexResult := codexByProject[project]
		var pendingQuestion *PendingQuestion
		for _, pane := range panes {
			if pane.PendingQuestion != nil {
				pendingQuestion = pane.PendingQuestion
				break
			}
		}
		freshnessCount := activity.freshness[project]
		projectKey := hubProjectScope(project)
		newest := activity.newestFor(projectKey)
		lastRun := runs.lastRunForProject(project, relToRepos)
		timeline := activity.timelineFor(projectKey)
		activeRows := runs.activeRowsFor(project, nil)
		activeRun := activeRunView(activeRows, childLogTail)
		activeRuns := activeRunsView(activeRows)
		loop := loopData.summaryFor(project)
		heartbeat := activity.heartbeatFor(projectKey)
		lastAction := activity.lastActionFor(projectKey)
		if lastRun != nil {
			lastRun = markUnknownRun(lastRun, project, bindings)
		}
		split := getSessionSplit(project, seatsByProject[project], panes, nowMs, childLogTail, relToRepos, sessionNames, bindings, runs, activity)
		// Display-only threads cannot participate in run ownership or activity selection.
		fresh := preEventCodexSessions(project, statusMtimes, guard, terminalsByThread, codexResult.Sessions, seatsByProject[project])
		if len(fresh) > 0 {
			if split == nil {
				split = &HubSessionSplit{Unlinked: emptyActivity(nowMs)}
			}
			for _, seat := range SessionSeats(nil, fresh) {
				if name, ok := sessionNames[*seat.SessionID]; ok {
					seat.Name = &name
				}
				seat.Activity = emptyActivity(nowMs)
				split.Seats = append(split.Seats, seat)
			}
			codexResult.Sessions = append(codexResult.Sessions, fresh...)
			sort.Slice(codexResult.Sessions, func(i, j int) bool {
				return codexResult.Sessions[i].ThreadID < codexResult.Sessions[j].ThreadID
			})
			sort.SliceStable(split.Seats, func(i, j int) bool {
				a, b := split.Seats[i], split.Seats[j]
				if a.Transport != b.Transport {
					return a.Transport == "tmux"
				}
				return a.Transport == "codex" && *a.SessionID < *b.SessionID
			})
		}
		codexResult, split = applyCodexDepartures(codexResult, split, live.DepartedCodex, guard, codex)
		entry := HubProject{
			Panes: panes, CodexSessions: codexResult.Sessions, CodexUntracked: codexResult.Untracked,
			PendingQuestion: pendingQuestion, FreshnessCount: freshnessCount, NewestEventTs: newest,
			Timeline: timeline, ActiveRun: activeRun, ActiveRuns: activeRuns, LastRun: lastRun,
			LoopSummary: loop, Heartbeat: heartbeat, LastAction: lastAction,
		}
		if split != nil {
			entry.Split = split
		}
		byProject[project] = entry
	}
	tmuxSource := "ok"
	if !tmuxSourceOK {
		tmuxSource = "failed"
	}
	return HubEnvelopeData{
		ByProject: byProject, HistoricalTruncated: historicalTruncated,
		CodexSource: codexSource, TmuxSource: tmuxSource,
		Prefs: prefs,
	}, nil
}
