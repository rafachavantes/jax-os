package db

import (
	"database/sql"
	"reflect"
	"testing"
)

func rollupTableRows(t *testing.T, h *DbHandle) (days, sessionDays []string) {
	t.Helper()
	days = readerStrings(t, h.Reader(),
		`SELECT json_array(day, project, agent, model, cost_currency, cost_present, items,
		                   all_input, all_output, cache_read, cache_write, reasoning, cost_sum, identity_conflict)
		   FROM native_usage_days
		  ORDER BY day, project, agent, model, cost_currency, cost_present`)
	sessionDays = readerStrings(t, h.Reader(),
		`SELECT json_array(day, harness, session_id, child_id, is_child, canonical, project, agent, model, v1_gap_items)
		   FROM native_usage_session_days
		  ORDER BY day, harness, session_id, child_id, project, agent, model`)
	return days, sessionDays
}

func assertRollupsMatchFullRecompute(t *testing.T, h *DbHandle) {
	t.Helper()
	beforeDays, beforeSessions := rollupTableRows(t, h)
	if err := RecomputeUsageRange(usageCtx(), h.Writer(), "0000-00-00", "9999-12-31"); err != nil {
		t.Fatalf("forced recompute: %v", err)
	}
	afterDays, afterSessions := rollupTableRows(t, h)
	if !reflect.DeepEqual(beforeDays, afterDays) {
		t.Fatalf("native_usage_days mismatch:\n got %v\nwant %v", beforeDays, afterDays)
	}
	if !reflect.DeepEqual(beforeSessions, afterSessions) {
		t.Fatalf("native_usage_session_days mismatch:\n got %v\nwant %v", beforeSessions, afterSessions)
	}
}

type rollupState struct {
	fullRefreshDay   sql.NullString
	frozenThroughDay sql.NullString
	dirtyFromDay     sql.NullString
}

func validString(value string) sql.NullString {
	return sql.NullString{String: value, Valid: true}
}

func readRollupState(t *testing.T, h *DbHandle) rollupState {
	t.Helper()
	var state rollupState
	err := h.Reader().query(usageCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(usageCtx(),
			"SELECT full_refresh_day, frozen_through_day, dirty_from_day FROM native_usage_rollup_state WHERE id = 1").
			Scan(&state.fullRefreshDay, &state.frozenThroughDay, &state.dirtyFromDay)
	})
	if err != nil {
		t.Fatalf("rollup state: %v", err)
	}
	return state
}

func assertRollupState(t *testing.T, h *DbHandle, want rollupState) {
	t.Helper()
	if got := readRollupState(t, h); got != want {
		t.Fatalf("rollup state = %+v want %+v", got, want)
	}
}

func refreshUsage(t *testing.T, h *DbHandle, now int64) {
	t.Helper()
	if err := RefreshUsageRollups(usageCtx(), h.Writer(), now); err != nil {
		t.Fatal(err)
	}
}

func assertZeroWrites(t *testing.T, h *DbHandle, fn func()) {
	t.Helper()
	before := scanWriterOne[int](t, h.Writer(), "SELECT total_changes()")
	fn()
	after := scanWriterOne[int](t, h.Writer(), "SELECT total_changes()")
	if after != before {
		t.Fatalf("writes = %d want 0", after-before)
	}
}

func TestUsageRollupUnchangedRefreshSkipsSummaryWrites(t *testing.T) {
	h := openTestHandle(t)
	claude := baseItem("claude", "m1", "s1", "2026-11-17", 10, 5)
	opencodeV1 := baseItem("opencode", "ses-a|m1|v1", "ses-a", "2026-11-17", 7, 3)
	opencodeV1.Agent = "OpenCode"
	opencodeV1.Projection = ptrOf("v1")
	opencodeV2 := baseItem("opencode", "ses-a|m2|v2", "ses-a", "2026-11-17", 100, 20)
	opencodeV2.Agent = "OpenCode"
	opencodeV2.Projection = ptrOf("v2")
	for _, item := range []NativeUsageItem{claude, opencodeV1, opencodeV2} {
		mustInsertItem(t, h, item)
	}
	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18")})
	beforeDays, beforeSessions := rollupTableRows(t, h)
	if len(beforeDays) == 0 || len(beforeSessions) == 0 {
		t.Fatalf("expected summary rows, got days=%v sessions=%v", beforeDays, beforeSessions)
	}

	for _, item := range []NativeUsageItem{claude, opencodeV1, opencodeV2} {
		mustInsertItem(t, h, item)
	}
	assertZeroWrites(t, h, func() { refreshUsage(t, h, usageNow) })
	afterDays, afterSessions := rollupTableRows(t, h)
	if !reflect.DeepEqual(beforeDays, afterDays) || !reflect.DeepEqual(beforeSessions, afterSessions) {
		t.Fatalf("summary changed after clean refresh")
	}
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18")})
}

func TestUsageRollupRecoveryAfterLateItemAndFailedRefresh(t *testing.T) {
	h := openTestHandle(t)
	mustInsertItem(t, h, baseItem("claude", "m1", "s1", "2026-11-17", 10, 5))
	refreshUsage(t, h, usageNow)
	beforeDays, beforeSessions := rollupTableRows(t, h)

	mustInsertItem(t, h, baseItem("claude", "late", "s1", "2026-11-10", 40, 8))
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-10")})

	execWrite(t, h.Writer(),
		`CREATE TRIGGER fail_session_days_insert BEFORE INSERT ON native_usage_session_days
		 BEGIN SELECT RAISE(ABORT, 'rollup failed'); END`)
	if err := RefreshUsageRollups(usageCtx(), h.Writer(), usageNow); err == nil {
		t.Fatal("expected failed refresh")
	}
	afterFailDays, afterFailSessions := rollupTableRows(t, h)
	if !reflect.DeepEqual(beforeDays, afterFailDays) || !reflect.DeepEqual(beforeSessions, afterFailSessions) {
		t.Fatal("failed refresh did not roll back both summary tables")
	}
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-10")})

	execWrite(t, h.Writer(), `DROP TRIGGER fail_session_days_insert`)
	path := h.Path()
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := OpenFile(usageCtx(), path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reopened.Close() })
	refreshUsage(t, reopened, usageNow)
	assertRollupState(t, reopened, rollupState{fullRefreshDay: validString("2026-11-18")})
	snapshot := querySnapshot(t, reopened, UsageQueryParams{From: ptrOf("2026-11-10"), To: ptrOf("2026-11-10")})
	if snapshot.TotalTokens != 48 {
		t.Fatalf("late day tokens = %d want 48", snapshot.TotalTokens)
	}
	assertRollupsMatchFullRecompute(t, reopened)
}

func TestUsageRollupDirtyTriggersCoverEditsMovesAndMetadata(t *testing.T) {
	h := openTestHandle(t)
	mustInsertItem(t, h, baseItem("claude", "m1", "s1", "2026-11-15", 10, 5))
	execWrite(t, h.Writer(),
		"UPDATE native_usage_items SET model = 'old-model', project = 'project-a' WHERE item_id = 'm1'")
	refreshUsage(t, h, usageNow)

	execWrite(t, h.Writer(), "UPDATE native_usage_items SET model = 'new-model' WHERE item_id = 'm1'")
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-15")})
	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18")})
	assertRollupsMatchFullRecompute(t, h)

	execWrite(t, h.Writer(), "UPDATE native_usage_items SET project = 'project-b' WHERE item_id = 'm1'")
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-15")})
	refreshUsage(t, h, usageNow)
	if got := scanReaderOne[string](t, h.Reader(), "SELECT model FROM native_usage_days WHERE day = '2026-11-15'"); got != "new-model" {
		t.Fatalf("summary model = %q", got)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT project FROM native_usage_days WHERE day = '2026-11-15'"); got != "project-b" {
		t.Fatalf("summary project = %q", got)
	}
	assertRollupsMatchFullRecompute(t, h)

	execWrite(t, h.Writer(), "UPDATE native_usage_items SET day = '2026-11-16' WHERE item_id = 'm1'")
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-15")})
	refreshUsage(t, h, usageNow)
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM native_usage_days WHERE day = '2026-11-15'"); got != 0 {
		t.Fatalf("old day rows = %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM native_usage_days WHERE day = '2026-11-16'"); got != 1 {
		t.Fatalf("moved day rows = %d", got)
	}
	assertRollupsMatchFullRecompute(t, h)

	execWrite(t, h.Writer(),
		"UPDATE native_usage_items SET updated_ts = updated_ts + 1, cwd = '/other', raw_model = 'other' WHERE item_id = 'm1'")
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18")})
	assertZeroWrites(t, h, func() { refreshUsage(t, h, usageNow) })
}

func TestUsageRollupOpenCodeGapTriggers(t *testing.T) {
	h := openTestHandle(t)
	opencodeItem := func(itemID, sessionID, day, projection string, input, output int64) NativeUsageItem {
		item := baseItem("opencode", itemID, sessionID, day, input, output)
		item.Agent = "OpenCode"
		item.Projection = ptrOf(projection)
		return item
	}
	gaps := func() int {
		return scanReaderOne[int](t, h.Reader(),
			"SELECT COALESCE(SUM(v1_gap_items), 0) FROM native_usage_session_days")
	}

	mustInsertItem(t, h, opencodeItem("ses-a|m1|v1", "ses-a", "2026-11-10", "v1", 10, 5))
	refreshUsage(t, h, usageNow)
	if got := querySnapshot(t, h, UsageQueryParams{From: ptrOf("2026-11-10"), To: ptrOf("2026-11-10")}).TotalTokens; got != 15 {
		t.Fatalf("v1 tokens = %d want 15", got)
	}

	execWrite(t, h.Writer(),
		`INSERT INTO native_usage_session_facts (harness, session_id, projection, time_updated)
		 VALUES ('opencode', 'ses-a', 'v2', 1)`)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-10")})
	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18")})
	if gaps() != 1 {
		t.Fatalf("gap after v2 fact = %d want 1", gaps())
	}
	if got := querySnapshot(t, h, UsageQueryParams{From: ptrOf("2026-11-10"), To: ptrOf("2026-11-10")}).TotalTokens; got != 0 {
		t.Fatalf("suppressed v1 tokens = %d want 0", got)
	}
	assertRollupsMatchFullRecompute(t, h)

	mustInsertItem(t, h, opencodeItem("ses-a|m1|v2", "ses-a", "2026-11-12", "v2", 100, 20))
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-10")})
	refreshUsage(t, h, usageNow)
	if gaps() != 0 {
		t.Fatalf("gap after mirror = %d want 0", gaps())
	}
	if got := querySnapshot(t, h, UsageQueryParams{From: ptrOf("2026-11-12"), To: ptrOf("2026-11-12")}).TotalTokens; got != 120 {
		t.Fatalf("mirror tokens = %d want 120", got)
	}
	assertRollupsMatchFullRecompute(t, h)

	mustInsertItem(t, h, opencodeItem("ses-b|m1|v1", "ses-b", "2026-11-09", "v1", 10, 5))
	mustInsertItem(t, h, opencodeItem("ses-b|m2|v1", "ses-b", "2026-11-11", "v1", 7, 2))
	refreshUsage(t, h, usageNow)
	mustInsertItem(t, h, opencodeItem("ses-b|m9|v2", "ses-b", "2026-11-12", "v2", 50, 10))
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-09")})
	refreshUsage(t, h, usageNow)
	for _, day := range []string{"2026-11-09", "2026-11-11"} {
		if got := querySnapshot(t, h, UsageQueryParams{From: ptrOf(day), To: ptrOf(day)}).TotalTokens; got != 0 {
			t.Fatalf("%s suppressed v1 tokens = %d want 0", day, got)
		}
	}
	assertRollupsMatchFullRecompute(t, h)
}

func TestUsageRollupRetriesFullRefreshWhileIndexing(t *testing.T) {
	h := openTestHandle(t)
	mustInsertItem(t, h, baseItem("claude", "m1", "s1", "2026-11-17", 10, 5))
	execWrite(t, h.Writer(),
		`INSERT INTO native_usage_sources (source, state, updated_at) VALUES ('claude', 'indexing', 1)`)

	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{})
	if got := querySnapshot(t, h, UsageQueryParams{From: ptrOf("2026-11-17"), To: ptrOf("2026-11-17")}).TotalTokens; got != 15 {
		t.Fatalf("tokens while indexing = %d want 15", got)
	}

	mustInsertItem(t, h, baseItem("claude", "late", "s1", "2026-11-10", 40, 8))
	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{})
	if got := querySnapshot(t, h, UsageQueryParams{From: ptrOf("2026-11-10"), To: ptrOf("2026-11-10")}).TotalTokens; got != 48 {
		t.Fatalf("late tokens while indexing = %d want 48", got)
	}

	execWrite(t, h.Writer(), "UPDATE native_usage_sources SET state = 'available' WHERE source = 'claude'")
	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18")})
	assertRollupsMatchFullRecompute(t, h)
}

func TestUsageRollupFutureMarkerDoesNotBlockOrWriteEarly(t *testing.T) {
	h := openTestHandle(t)
	mustInsertItem(t, h, baseItem("claude", "m1", "s1", "2026-11-17", 10, 5))
	refreshUsage(t, h, usageNow)

	mustInsertItem(t, h, baseItem("claude", "future", "s1", "2026-11-20", 20, 10))
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-20")})
	assertZeroWrites(t, h, func() { refreshUsage(t, h, usageNow) })
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-20")})

	execWrite(t, h.Writer(),
		"DELETE FROM native_usage_days",
		"DELETE FROM native_usage_session_days",
		"UPDATE native_usage_rollup_state SET full_refresh_day = NULL WHERE id = 1")
	refreshUsage(t, h, usageNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-18"), dirtyFromDay: validString("2026-11-20")})
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM native_usage_days WHERE day = '2026-11-17'"); got != 1 {
		t.Fatalf("summary day 17 rows = %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM native_usage_days WHERE day = '2026-11-20'"); got != 0 {
		t.Fatalf("summary day 20 rows = %d", got)
	}

	laterNow := usageNow + 2*86400
	refreshUsage(t, h, laterNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-20")})
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM native_usage_days WHERE day = '2026-11-20'"); got != 1 {
		t.Fatalf("future day rows = %d", got)
	}
	assertRollupsMatchFullRecompute(t, h)

	mustInsertItem(t, h, baseItem("claude", "same-day", "s1", "2026-11-20", 3, 1))
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-20"), dirtyFromDay: validString("2026-11-20")})
	refreshUsage(t, h, laterNow)
	assertRollupState(t, h, rollupState{fullRefreshDay: validString("2026-11-20")})
	assertRollupsMatchFullRecompute(t, h)
}
