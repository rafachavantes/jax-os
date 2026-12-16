package db

import (
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func executionURLValues(raw string) url.Values {
	values, _ := url.ParseQuery(raw)
	return values
}

func TestParseExecutionSearch(t *testing.T) {
	filters, message := ParseExecutionSearch(executionURLValues(""))
	if message != "" || filters.Kind != "all" || filters.State != "all" || filters.Period != "30d" || filters.Limit != 20 {
		t.Fatalf("unexpected defaults %+v %q", filters, message)
	}
	filters, message = ParseExecutionSearch(executionURLValues("project=p1&run=aaaaaaaaaaaa"))
	if message != "" || filters.Period != "all" || filters.Run == nil || filters.Run.RunID != "aaaaaaaaaaaa" {
		t.Fatalf("run context should imply period all: %+v %q", filters, message)
	}
	if _, message := ParseExecutionSearch(executionURLValues("run=aaaaaaaaaaaa")); message != "run requires a destination" {
		t.Fatalf("unexpected %q", message)
	}
	if _, message := ParseExecutionSearch(executionURLValues("project=p1&run=aaaaaaaaaaaa&period=7d")); message != "run context uses period all" {
		t.Fatalf("unexpected %q", message)
	}
	if _, message := ParseExecutionSearch(executionURLValues("project=p1&run=aaaaaaaaaaaa&period=all")); message != "" {
		t.Fatalf("explicit all must succeed: %q", message)
	}
	for raw, want := range map[string]string{
		"unknown=1":           "unknown parameter: unknown",
		"limit=0":             "invalid limit",
		"limit=21":            "invalid limit",
		"kind=nope":           "invalid kind",
		"state=nope":          "invalid state",
		"period=nope":         "invalid period",
		"project=bad\x7f":     "invalid project",
		"run=zzzzzzzzzzzz":    "invalid run",
		"project=a&project=b": "duplicate parameter: project",
	} {
		if _, message := ParseExecutionSearch(executionURLValues(raw)); message != want {
			t.Fatalf("%q: got %q want %q", raw, message, want)
		}
	}
}

func seedExecution(t *testing.T, h *DbHandle, project, runID, role string, startOffset, finishOffset time.Duration, finishPayload map[string]any, session string) {
	t.Helper()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	start := map[string]any{
		"run_id": runID, "kind": "build", "role": role, "phase": "wave2c", "target": "feat/x",
		"runtime": "claude", "caller": "claude", "session": session,
	}
	insertRawEvent(t, h, project, "run-started", "wrapper", core.FormatTS(now.Add(startOffset)), nil, nil, strPtr(session), start)
	if finishPayload != nil {
		payload := map[string]any{"run_id": runID, "role": role, "contract_status": "ok"}
		for key, value := range finishPayload {
			payload[key] = value
		}
		var harness *string
		if session != "" {
			harness = &session
		}
		insertRawEvent(t, h, project, "run-finished", "wrapper", core.FormatTS(now.Add(finishOffset)), nil, nil, harness, payload)
	}
}

func TestQueryExecutionsPaginationAndMergeExclusion(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	seedExecution(t, h, "p1", "111111111111", "builder", -3*time.Minute, -2*time.Minute, map[string]any{"result": "success"}, "s1")
	seedExecution(t, h, "p1", "222222222222", "builder", -2*time.Minute, 0, nil, "s1")
	seedExecution(t, h, "p1", "333333333333", "reviewer", -1*time.Minute, 0, nil, "s1")
	insertRawEvent(t, h, "p1", "run-started", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "444444444444", "kind": "merge", "role": "lead",
	})
	insertRawEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "444444444444", "role": "lead", "contract_status": "ok",
	})
	filters := ExecutionFilters{Kind: "all", State: "all", Period: "all", Limit: 2}
	page, err := QueryExecutions(testCtx(), h.Reader(), filters, nil, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Rows) != 2 || page.NextCursor == nil {
		t.Fatalf("unexpected first page %+v", page)
	}
	for _, row := range page.Rows {
		if row.RunID == "444444444444" {
			t.Fatalf("merge run must be excluded")
		}
	}
	cursor, ok := DecodeExecutionCursor(*page.NextCursor)
	if !ok {
		t.Fatalf("cursor must decode")
	}
	second, err := QueryExecutions(testCtx(), h.Reader(), filters, cursor, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if len(second.Rows) != 1 {
		t.Fatalf("unexpected second page %+v", second)
	}
	seen := map[string]bool{}
	for _, row := range append(page.Rows, second.Rows...) {
		if seen[row.RunID] {
			t.Fatalf("duplicate row %s", row.RunID)
		}
		seen[row.RunID] = true
	}
	if len(seen) != 3 {
		t.Fatalf("expected 3 unique executions, got %d", len(seen))
	}
	badFilters := filters
	badFilters.Kind = "build"
	if _, err := QueryExecutions(testCtx(), h.Reader(), badFilters, cursor, now.UnixMilli()); err == nil {
		t.Fatalf("cursor identity mismatch must fail")
	}
}

func TestExecutionWarningsAndOrphan(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertRawEvent(t, h, "p1", "run-finished", "wrapper", core.FormatTS(now), nil, nil, nil, map[string]any{
		"run_id": "555555555555", "role": "builder", "contract_status": "ok", "result": "success",
	})
	filters := ExecutionFilters{Kind: "all", State: "all", Period: "all", Limit: 20}
	page, err := QueryExecutions(testCtx(), h.Reader(), filters, nil, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Rows) != 1 {
		t.Fatalf("expected one row")
	}
	row := page.Rows[0]
	if !row.Terminal || row.Outcome != "success" {
		t.Fatalf("unexpected row %+v", row)
	}
	found := false
	for _, warning := range row.Warnings {
		if warning == "orphan" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected orphan warning, got %v", row.Warnings)
	}
}

func seedProjectedEvent(t *testing.T, h *DbHandle, project, runID, role, eventType, ts string, harness *string, payload map[string]any) int64 {
	t.Helper()
	body := map[string]any{"run_id": runID, "role": role}
	for key, value := range payload {
		body[key] = value
	}
	return insertHubEvent(t, h, project, eventType, "wrapper", ts, nil, nil, harness, body)
}

func TestGetCurrentRunStatesAttemptSession(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	seedProjectedEvent(t, h, "p1", "111111111111", "builder", "run-started", core.FormatTS(now.Add(-time.Minute)), &session, map[string]any{
		"kind": "build", "session": session,
	})
	states, err := GetCurrentRunStates(testCtx(), h.Reader(), []ExecutionSelector{{Destination: "p1", RunID: "111111111111"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(states) != 1 || states[0].AttemptSession == nil || *states[0].AttemptSession != session {
		t.Fatalf("unexpected states %+v", states)
	}
	if states[0].Row == nil || states[0].Row.Terminal || states[0].StartEventID == nil {
		t.Fatalf("unexpected row %+v", states[0].Row)
	}
}

func TestGetCurrentRunStatesRepeatedSelectorsBounded(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	startID := seedProjectedEvent(t, h, "p1", "111111111111", "builder", "run-started", core.FormatTS(now.Add(-2*time.Minute)), nil, map[string]any{
		"kind": "build", "session": "s1",
	})
	seedProjectedEvent(t, h, "p1", "111111111111", "builder", "run-finished", core.FormatTS(now.Add(-time.Minute)), nil, map[string]any{
		"contract_status": "ok", "result": "success",
	})
	selectors := make([]ExecutionSelector, 20)
	for i := range selectors {
		selectors[i] = ExecutionSelector{Destination: "p1", RunID: "111111111111"}
	}
	var observed []string
	h.Reader().onQuery = func(query string) { observed = append(observed, query) }
	defer func() { h.Reader().onQuery = nil }()
	start := time.Now()
	states, err := GetCurrentRunStates(testCtx(), h.Reader(), selectors)
	if err != nil {
		t.Fatal(err)
	}
	if time.Since(start) > 2*time.Second {
		t.Fatalf("repeated selectors took too long: %v", time.Since(start))
	}
	if len(observed) != 1 || !strings.Contains(observed[0], "workflow_run_state") {
		t.Fatalf("expected one bounded state query, got %d: %v", len(observed), observed)
	}
	if len(states) != 20 {
		t.Fatalf("expected 20 states, got %d", len(states))
	}
	for i, state := range states {
		if state.Destination != "p1" || state.RunID != "111111111111" {
			t.Fatalf("selector %d mismatch: %+v", i, state)
		}
		if state.Row == nil || !state.Row.Terminal || state.Row.Outcome != "success" || state.FinishEventID == nil {
			t.Fatalf("selector %d unexpected row: %+v", i, state.Row)
		}
		if state.StartEventID == nil || *state.StartEventID != startID {
			t.Fatalf("selector %d start id = %v want %d", i, state.StartEventID, startID)
		}
	}
}

func TestGetCurrentRunStatesRegression(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	ts := func(offset time.Duration) string { return core.FormatTS(now.Add(offset)) }

	// Finish below a later retry: open and non-terminal, finish ID retained.
	start1 := seedProjectedEvent(t, h, "p1", "111111111111", "builder", "run-started", ts(-4*time.Minute), nil, map[string]any{"kind": "build"})
	finish1 := seedProjectedEvent(t, h, "p1", "111111111111", "builder", "run-finished", ts(-3*time.Minute), nil, map[string]any{
		"contract_status": "ok", "result": "success",
	})
	start2 := seedProjectedEvent(t, h, "p1", "111111111111", "builder", "run-started", ts(-2*time.Minute), nil, map[string]any{"kind": "build"})

	// Terminal-only run with conflicting finishes.
	terminalFinish1 := seedProjectedEvent(t, h, "p1", "222222222222", "builder", "run-finished", ts(-3*time.Minute), nil, map[string]any{
		"contract_status": "ok", "result": "success",
	})
	terminalFinish2 := seedProjectedEvent(t, h, "p1", "222222222222", "builder", "run-finished", ts(-2*time.Minute), nil, map[string]any{
		"contract_status": "ok", "result": "failure",
	})

	// Invalid timestamps on start and finish; only the finish timestamp is valid.
	seedProjectedEvent(t, h, "p1", "333333333333", "builder", "run-started", "not-a-time", nil, map[string]any{"kind": "build"})
	seedProjectedEvent(t, h, "p1", "333333333333", "builder", "run-finished", ts(-time.Minute), nil, map[string]any{
		"contract_status": "ok", "result": "success",
	})

	// Raw null session column with a caller_session fallback must not become AttemptSession.
	seedProjectedEvent(t, h, "p1", "444444444444", "builder", "run-started", ts(-time.Minute), nil, map[string]any{
		"kind": "build", "caller_session": "fallback-session",
	})

	selectors := []ExecutionSelector{
		{Destination: "p1", RunID: "111111111111"},
		{Destination: "p1", RunID: "111111111111"},
		{Destination: "p1", RunID: "999999999999"},
		{Destination: "p1", RunID: "222222222222"},
		{Destination: "p1", RunID: "333333333333"},
		{Destination: "p1", RunID: "444444444444"},
	}
	var queries []string
	h.Reader().onQuery = func(query string) { queries = append(queries, query) }
	defer func() { h.Reader().onQuery = nil }()
	states, err := GetCurrentRunStates(testCtx(), h.Reader(), selectors)
	if err != nil {
		t.Fatal(err)
	}
	if len(queries) != 1 || !strings.Contains(queries[0], "workflow_run_state") {
		t.Fatalf("expected one bounded state query, got %d: %v", len(queries), queries)
	}
	if len(states) != len(selectors) {
		t.Fatalf("states = %d want %d", len(states), len(selectors))
	}

	retry := states[0]
	if retry.Row == nil || retry.Row.Terminal || retry.Row.Outcome != "open" {
		t.Fatalf("retry row = %+v", retry.Row)
	}
	if retry.StartEventID == nil || *retry.StartEventID != start2 || retry.FinishEventID == nil || *retry.FinishEventID != finish1 {
		t.Fatalf("retry ids start=%v finish=%v want %d/%d (first start %d)", retry.StartEventID, retry.FinishEventID, start2, finish1, start1)
	}
	if retry.Row.LatestEventID != start2 {
		t.Fatalf("retry latest id = %d want %d", retry.Row.LatestEventID, start2)
	}
	if len(retry.Row.Warnings) != 0 {
		t.Fatalf("retry warnings = %v, finish below retry must not conflict", retry.Row.Warnings)
	}
	if states[1].StartEventID == nil || *states[1].StartEventID != start2 {
		t.Fatalf("repeated selector state = %+v", states[1])
	}
	if states[2].Row != nil || states[2].FinishEventID != nil || states[2].StartEventID != nil {
		t.Fatalf("missing selector state = %+v", states[2])
	}

	orphan := states[3]
	if orphan.Row == nil || !orphan.Row.Terminal || orphan.Row.Outcome != "failure" || orphan.StartEventID != nil {
		t.Fatalf("terminal-only row = %+v", orphan.Row)
	}
	if orphan.FinishEventID == nil || *orphan.FinishEventID != terminalFinish2 {
		t.Fatalf("terminal-only finish id = %v want %d (first %d)", orphan.FinishEventID, terminalFinish2, terminalFinish1)
	}
	if !containsString(orphan.Row.Warnings, "orphan") || !containsString(orphan.Row.Warnings, "finish-conflict") {
		t.Fatalf("terminal-only warnings = %v", orphan.Row.Warnings)
	}

	invalid := states[4]
	if invalid.Row == nil || !invalid.Row.Terminal || invalid.Row.AttemptStartedAt != nil || invalid.Row.FirstDispatchedAt != nil {
		t.Fatalf("invalid timestamp row = %+v", invalid.Row)
	}
	if !containsString(invalid.Row.Warnings, "attempt-timestamp-unknown") || !containsString(invalid.Row.Warnings, "duration-unknown") {
		t.Fatalf("invalid timestamp warnings = %v", invalid.Row.Warnings)
	}
	if invalid.Row.FinishedAt == nil || *invalid.Row.FinishedAt != ts(-time.Minute) {
		t.Fatalf("invalid timestamp finishedAt = %v", invalid.Row.FinishedAt)
	}

	nullSession := states[5]
	if nullSession.Row == nil || nullSession.AttemptSession != nil {
		t.Fatalf("null session fallback leaked into AttemptSession: %+v", nullSession)
	}
}

func TestExecutionCurrentStateAndFencedContinuation(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	ts := func(offset time.Duration) string { return core.FormatTS(now.Add(offset)) }
	olderStart := seedProjectedEvent(t, h, "p1", "aaaaaaaaaaaa", "builder", "run-started", ts(-10*24*time.Hour), nil, map[string]any{"kind": "build"})
	seedProjectedEvent(t, h, "p1", "bbbbbbbbbbbb", "builder", "run-started", ts(-time.Hour), nil, map[string]any{"kind": "build"})

	filters := ExecutionFilters{Kind: "all", State: "all", Period: "30d", Limit: 1}
	page, err := QueryExecutions(testCtx(), h.Reader(), filters, nil, now.UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Rows) != 1 || page.NextCursor == nil || page.Rows[0].RunID != "bbbbbbbbbbbb" {
		t.Fatalf("first page = %+v", page)
	}
	cursor, ok := DecodeExecutionCursor(*page.NextCursor)
	if !ok || cursor.Cutoff == nil {
		t.Fatalf("cursor = %+v", cursor)
	}

	finishID := seedProjectedEvent(t, h, "p1", "aaaaaaaaaaaa", "builder", "run-finished", ts(-30*time.Minute), nil, map[string]any{
		"contract_status": "ok", "result": "success",
	})
	current, err := GetCurrentRunStates(testCtx(), h.Reader(), []ExecutionSelector{{Destination: "p1", RunID: "aaaaaaaaaaaa"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(current) != 1 || current[0].Row == nil || !current[0].Row.Terminal || current[0].Row.Outcome != "success" {
		t.Fatalf("current state = %+v", current)
	}
	if current[0].FinishEventID == nil || *current[0].FinishEventID != finishID || current[0].StartEventID == nil || *current[0].StartEventID != olderStart {
		t.Fatalf("current ids = %+v", current[0])
	}

	continuation, err := QueryExecutions(testCtx(), h.Reader(), filters, cursor, now.Add(100*24*time.Hour).UnixMilli())
	if err != nil {
		t.Fatal(err)
	}
	if len(continuation.Rows) != 1 {
		t.Fatalf("continuation rows = %+v", continuation.Rows)
	}
	row := continuation.Rows[0]
	if row.RunID != "aaaaaaaaaaaa" || row.Terminal || row.FinishEventID != nil || row.StartEventID == nil || *row.StartEventID != olderStart {
		t.Fatalf("continuation row = %+v", row)
	}
}

func TestExecutionFiltersIdentityEncodesUnsetProjectAsNull(t *testing.T) {
	got := ExecutionFilters{Kind: "all", State: "all", Period: "30d"}.identity()
	want := `{"project":null,"kind":"all","state":"all","period":"30d","run":null}`
	if got != want {
		t.Fatalf("got %s, want %s", got, want)
	}
	withProject := ExecutionFilters{Project: "jax-os", Kind: "build", State: "open", Period: "7d"}.identity()
	wantWithProject := `{"project":"jax-os","kind":"build","state":"open","period":"7d","run":null}`
	if withProject != wantWithProject {
		t.Fatalf("got %s, want %s", withProject, wantWithProject)
	}
}
