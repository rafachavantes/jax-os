package db

import (
	"net/url"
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

func TestGetCurrentRunStatesAttemptSession(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	seedExecution(t, h, "p1", "111111111111", "builder", -time.Minute, 0, nil, session)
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
	seedExecution(t, h, "p1", "111111111111", "builder", -2*time.Minute, -time.Minute, map[string]any{"result": "success"}, "s1")
	selectors := make([]ExecutionSelector, 20)
	for i := range selectors {
		selectors[i] = ExecutionSelector{Destination: "p1", RunID: "111111111111"}
	}
	start := time.Now()
	states, err := GetCurrentRunStates(testCtx(), h.Reader(), selectors)
	if err != nil {
		t.Fatal(err)
	}
	if time.Since(start) > 2*time.Second {
		t.Fatalf("repeated selectors took too long: %v", time.Since(start))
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
