package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"math"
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

func isAnswered(ctx context.Context, reader *DbReader, eventID int64) (bool, error) {
	var one int
	err := queryRowScan(ctx, reader,
		`SELECT 1 FROM workflow_events WHERE type = 'question-answered'
		 AND json_extract(payload, '$.ok') = 1 AND json_extract(payload, '$.question_event_id') = ? LIMIT 1`, []any{eventID}, &one)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	return err == nil, err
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
	currentByPaneKey, err := currentProjectByPaneKey(ctx, reader, live)
	if err != nil {
		return HubEnvelopeData{}, err
	}
	projects, historicalTruncated, err := hubMembership(ctx, reader, currentByPaneKey, nowMs)
	if err != nil {
		return HubEnvelopeData{}, err
	}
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
	terminalsByThread := map[string]core.CodexTerminalBinding{}
	if tmuxSourceOK {
		terminalsByThread = terminals
	}
	panesByProject := make(map[string][]HubPane, len(projects))
	codexByProject := make(map[string]CodexSessionsResult, len(projects))
	seatsByProject := make(map[string][]HubSessionSeat)
	for _, project := range projects {
		panes, err := GetProjectPanes(ctx, reader, project, live, nowMs, isAlive, currentByPaneKey)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		panesByProject[project] = panes
		codexResult, err := GetCodexSessions(ctx, reader, project, codex, nowMs)
		if err != nil {
			return HubEnvelopeData{}, err
		}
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
		seatsByProject[project] = SessionSeats(panes, codexResult.Sessions)
	}
	bindings := buildRunBindings(ctx, reader, projects, seatsByProject, panesByProject, tmuxSourceOK, codexSource)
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
		mtime := statusMtimes[project]
		freshnessCount := 0
		if mtime != "" {
			freshnessCount, err = countFreshEvents(ctx, reader, project, mtime)
			if err != nil {
				return HubEnvelopeData{}, err
			}
		}
		newest, err := newestEventTs(ctx, reader, project)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		lastRun, err := lastRunFor(ctx, reader, project, relToRepos, nil)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		timeline, err := getProjectTimeline(ctx, reader, project, nil)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		activeRun, err := activeRunFor(ctx, reader, project, childLogTail, nil)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		activeRuns, err := activeRunsFor(ctx, reader, project, nil)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		loop, err := getLoopSummary(ctx, reader, project)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		heartbeat, err := heartbeatFor(ctx, reader, project, nowMs, nil)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		lastAction, err := lastActionFor(ctx, reader, project, nowMs, nil)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		if lastRun != nil {
			lastRun = markUnknownRun(lastRun, project, bindings)
		}
		byProject[project] = HubProject{
			Panes: panes, CodexSessions: codexResult.Sessions, CodexUntracked: codexResult.Untracked,
			PendingQuestion: pendingQuestion, FreshnessCount: freshnessCount, NewestEventTs: newest,
			Timeline: timeline, ActiveRun: activeRun, ActiveRuns: activeRuns, LastRun: lastRun,
			LoopSummary: loop, Heartbeat: heartbeat, LastAction: lastAction,
		}
		split, err := getSessionSplit(ctx, reader, project, panes, codexResult.Sessions, nowMs, childLogTail, relToRepos, sessionNames, bindings)
		if err != nil {
			return HubEnvelopeData{}, err
		}
		if split != nil {
			entry := byProject[project]
			entry.Split = split
			byProject[project] = entry
		}
	}
	prefs, err := GetProjectPrefs(ctx, reader)
	if err != nil {
		return HubEnvelopeData{}, err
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
