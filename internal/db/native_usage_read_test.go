package db

import (
	"context"
	"errors"
	"testing"
)

const usageNow = int64(1795003200) // 2026-11-18T12:00:00Z

func usageCtx() context.Context { return context.Background() }

func ptrOf[T any](value T) *T { return &value }

func recomputeAll(t *testing.T, handle *DbHandle) {
	t.Helper()
	if err := RecomputeUsageRange(usageCtx(), handle.Writer(), "0000-00-00", "9999-12-31"); err != nil {
		t.Fatalf("recompute: %v", err)
	}
}

func mustInsertItem(t *testing.T, handle *DbHandle, item NativeUsageItem) {
	t.Helper()
	if _, err := UpsertNativeUsageItem(usageCtx(), handle.Writer(), item); err != nil {
		t.Fatalf("upsert: %v", err)
	}
}

func baseItem(harness, itemID, sessionID, day string, input, output int64) NativeUsageItem {
	ts := int64(1794909600)
	return NativeUsageItem{
		Harness: harness, ItemID: itemID, SessionID: sessionID,
		Provenance: "lead", Agent: "Claude Code",
		Ts: ts, UpdatedTs: ts, Day: day,
		AllInput: input, AllOutput: output,
		Details: NativeItemDetails{Input: &input, Output: &output},
	}
}

func querySnapshot(t *testing.T, handle *DbHandle, params UsageQueryParams) *NativeUsageSnapshot {
	t.Helper()
	snapshot, err := QueryTokensUsage(usageCtx(), handle.Reader(), params, usageNow)
	if err != nil {
		t.Fatalf("query: %v", err)
	}
	return snapshot
}

func TestParseDayRange(t *testing.T) {
	if value, err := ParseDayRange("", "", usageNow); value != nil || err != nil {
		t.Fatalf("empty range = %v, %v", value, err)
	}
	if _, err := ParseDayRange("2026-11-17", "", usageNow); !errors.Is(err, ErrBadDateRange) {
		t.Fatalf("half range error = %v", err)
	}
	for _, pair := range [][2]string{
		{"2026-02-30", "2026-03-01"},
		{"2026-11-18", "2026-11-17"},
		{"2026-11-17", "2026-11-19"},
		{"2026-11-1", "2026-11-18"},
	} {
		if _, err := ParseDayRange(pair[0], pair[1], usageNow); !errors.Is(err, ErrBadDateRange) {
			t.Fatalf("%v error = %v", pair, err)
		}
	}
	value, err := ParseDayRange("2026-11-17", "2026-11-18", usageNow)
	if err != nil || value.From != "2026-11-17" || value.To != "2026-11-18" {
		t.Fatalf("valid range = %v, %v", value, err)
	}
	if IsUsageRange("14d") || !IsUsageRange("7d") || !IsUsageRange("90d") {
		t.Fatal("usage range validation failed")
	}
}

func TestSnapshotDenseDailyAndClamp(t *testing.T) {
	handle := openMemory(t)
	mustInsertItem(t, handle, baseItem("claude", "m1", "s1", "2026-11-17", 10, 5))
	recomputeAll(t, handle)

	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 7})
	if len(snapshot.Daily) != 7 || snapshot.Daily[0].Date != "2026-11-12" || snapshot.Daily[6].Date != "2026-11-18" {
		t.Fatalf("daily = %+v", snapshot.Daily)
	}
	if snapshot.Daily[5].Tokens != 15 || snapshot.Daily[0].Tokens != 0 {
		t.Fatalf("daily tokens = %+v", snapshot.Daily)
	}
	custom := querySnapshot(t, handle, UsageQueryParams{
		From: ptrOf("2026-11-01"), To: ptrOf("2026-11-05"),
	})
	if custom.StartDay != "2026-11-05" || custom.EndDay != "2026-11-05" || custom.Period != 1 {
		t.Fatalf("clamp = %+v", custom)
	}
}

func TestSnapshotSentinelFiltersAndUTF16Order(t *testing.T) {
	handle := openMemory(t)
	// U+E000 and U+10000 have equal token totals; UTF-16 sorts U+10000 first.
	high := baseItem("claude", "high", "s1", "2026-11-17", 5, 5)
	high.Model = ptrOf("\U00010000")
	private := baseItem("claude", "private", "s2", "2026-11-17", 5, 5)
	private.Model = ptrOf("\uE000")
	unknown := baseItem("claude", "unknown", "s3", "2026-11-17", 5, 5)
	mustInsertItem(t, handle, high)
	mustInsertItem(t, handle, private)
	mustInsertItem(t, handle, unknown)
	recomputeAll(t, handle)

	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if len(snapshot.ByModel) != 3 || snapshot.ByModel[0].Name != "\U00010000" ||
		snapshot.ByModel[1].Name != "\uE000" || snapshot.ByModel[2].Name != UnknownModelFilter {
		t.Fatalf("byModel = %+v", snapshot.ByModel)
	}
	if snapshot.Filters.Models[0] != "" && snapshot.Filters.Models[0] != UnknownModelFilter {
		t.Fatalf("filters.models = %v", snapshot.Filters.Models)
	}
	unknownOnly := querySnapshot(t, handle, UsageQueryParams{Range: 30, Model: ptrOf(UnknownModelFilter)})
	if unknownOnly.TotalTokens != 10 {
		t.Fatalf("unknown filter = %d", unknownOnly.TotalTokens)
	}
}

func TestSnapshotProjectSentinels(t *testing.T) {
	handle := openMemory(t)
	mustInsertItem(t, handle, baseItem("claude", "a1", "s1", "2026-11-17", 10, 5))
	mustInsertItem(t, handle, baseItem("claude", "b1", "s2", "2026-11-17", 100, 20))
	mustInsertItem(t, handle, baseItem("claude", "n1", "s3", "2026-11-17", 1, 0))
	recomputeAll(t, handle)
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		if _, err := tx.ExecContext(usageCtx(), "UPDATE native_usage_items SET project = 'alpha' WHERE item_id = 'a1'"); err != nil {
			return err
		}
		_, err := tx.ExecContext(usageCtx(), "UPDATE native_usage_items SET project = 'beta' WHERE item_id = 'b1'")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	recomputeAll(t, handle)

	all := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if len(all.ByProject) != 3 || all.ByProject[0].Name != "beta" || all.ByProject[1].Name != "alpha" ||
		all.ByProject[2].Name != NoProjectFilter || all.ByProject[2].Tokens != 1 {
		t.Fatalf("byProject = %+v", all.ByProject)
	}
	if len(all.Filters.Projects) != 3 || all.Filters.Projects[2] != NoProjectFilter {
		t.Fatalf("filters.projects = %v", all.Filters.Projects)
	}
	none := querySnapshot(t, handle, UsageQueryParams{Range: 30, Project: ptrOf(NoProjectFilter)})
	if none.TotalTokens != 1 {
		t.Fatalf("none project = %d", none.TotalTokens)
	}
	alpha := querySnapshot(t, handle, UsageQueryParams{Range: 30, Project: ptrOf("alpha")})
	if alpha.TotalTokens != 15 || len(alpha.ByProject) != 1 {
		t.Fatalf("alpha = %+v", alpha.ByProject)
	}
}

func TestSnapshotCostCoverage(t *testing.T) {
	handle := openMemory(t)
	opencode := baseItem("opencode", "oc", "s1", "2026-11-17", 100, 30)
	opencode.Agent = "OpenCode"
	opencode.Projection = ptrOf("v2")
	amount := 12.5
	opencode.Cost = &UsageCost{Amount: amount, Provenance: "source-reported"}
	mustInsertItem(t, handle, opencode)
	mustInsertItem(t, handle, baseItem("claude", "c1", "s2", "2026-11-17", 10, 5))
	recomputeAll(t, handle)

	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if snapshot.TotalCost != nil || snapshot.CostCurrency != nil {
		t.Fatalf("cost = %v %v", snapshot.TotalCost, snapshot.CostCurrency)
	}
	if snapshot.CostCoverage != (CostCoverage{Measured: 0, Total: 2, UnknownUnit: 1}) {
		t.Fatalf("coverage = %+v", snapshot.CostCoverage)
	}
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(usageCtx(), "UPDATE native_usage_items SET cost_currency = 'USD' WHERE item_id = 'oc'")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	recomputeAll(t, handle)
	measured := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if measured.TotalCost == nil || *measured.TotalCost != 12.5 || *measured.CostCurrency != "USD" {
		t.Fatalf("measured = %v %v", measured.TotalCost, measured.CostCurrency)
	}
	if measured.CostCoverage != (CostCoverage{Measured: 1, Total: 2, UnknownUnit: 0}) {
		t.Fatalf("coverage = %+v", measured.CostCoverage)
	}
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(usageCtx(), "UPDATE native_usage_items SET cost_amount = 1, cost_currency = 'EUR' WHERE item_id = 'c1'")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	recomputeAll(t, handle)
	multi := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if multi.TotalCost != nil || multi.CostCurrency != nil {
		t.Fatalf("multi currency = %v %v", multi.TotalCost, multi.CostCurrency)
	}
}

func TestSnapshotMixedProjectionDiagnostics(t *testing.T) {
	handle := openMemory(t)
	v1 := baseItem("opencode", "ses|msg|v1", "ses", "2026-11-17", 1, 1)
	v1.Agent = "OpenCode"
	v1.Projection = ptrOf("v1")
	v2 := baseItem("opencode", "ses|msg|v2", "ses", "2026-11-17", 100, 30)
	v2.Agent = "OpenCode"
	v2.Projection = ptrOf("v2")
	unmatched := baseItem("opencode", "ses|other|v1", "ses", "2026-11-17", 2, 2)
	unmatched.Agent = "OpenCode"
	unmatched.Projection = ptrOf("v1")
	mustInsertItem(t, handle, v1)
	mustInsertItem(t, handle, v2)
	mustInsertItem(t, handle, unmatched)
	recomputeAll(t, handle)

	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if snapshot.TotalTokens != 130 {
		t.Fatalf("tokens = %d", snapshot.TotalTokens)
	}
	if snapshot.MixedProjectionSessions != 1 || snapshot.ExcludedV1Items != 1 {
		t.Fatalf("diagnostics = %d/%d", snapshot.MixedProjectionSessions, snapshot.ExcludedV1Items)
	}
	found := false
	for _, warning := range snapshot.Warnings {
		if warning == "mixed-projection" {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings = %v", snapshot.Warnings)
	}
}

func TestSnapshotIdentityConflictAndSources(t *testing.T) {
	handle := openMemory(t)
	first := baseItem("claude", "same", "s1", "2026-11-17", 1, 1)
	second := baseItem("claude", "same", "s2", "2026-11-17", 1, 1)
	mustInsertItem(t, handle, first)
	mustInsertItem(t, handle, second)
	recomputeAll(t, handle)

	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	found := false
	for _, warning := range snapshot.Warnings {
		if warning == "identity-conflict" {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings = %v", snapshot.Warnings)
	}
	if len(snapshot.Sources) != 4 || snapshot.Sources[0].Source != "claude" || snapshot.Sources[3].Source != "agy" {
		t.Fatalf("sources = %+v", snapshot.Sources)
	}
	for _, source := range snapshot.Sources {
		if source.State != "indexing" || source.Warnings == nil {
			t.Fatalf("source = %+v", source)
		}
	}
	if !snapshot.History.Indexing || snapshot.History.CutoffDay != "2026-11-17" {
		t.Fatalf("history = %+v", snapshot.History)
	}
}

func TestSnapshotAggregateOverflow(t *testing.T) {
	handle := openMemory(t)
	huge := int64(5_000_000_000_000_000)
	mustInsertItem(t, handle, baseItem("claude", "m1", "s1", "2026-11-17", huge, 0))
	mustInsertItem(t, handle, baseItem("claude", "m2", "s1", "2026-11-17", huge, 0))
	recomputeAll(t, handle)
	_, err := QueryTokensUsage(usageCtx(), handle.Reader(), UsageQueryParams{Range: 7}, usageNow)
	if !errors.Is(err, ErrAggregateOverflow) {
		t.Fatalf("error = %v", err)
	}
}

func TestSnapshotProjectTotalsAllTime(t *testing.T) {
	handle := openMemory(t)
	mustInsertItem(t, handle, baseItem("claude", "m1", "s1", "2026-11-17", 10, 5))
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(usageCtx(), "UPDATE native_usage_items SET project = 'alpha'")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	recomputeAll(t, handle)
	snapshot := querySnapshot(t, handle, UsageQueryParams{From: ptrOf("2026-11-01"), To: ptrOf("2026-11-05")})
	if snapshot.TotalTokens != 0 {
		t.Fatalf("range tokens = %d", snapshot.TotalTokens)
	}
	if len(snapshot.ProjectTotals) != 1 || snapshot.ProjectTotals[0].Tokens != 15 {
		t.Fatalf("projectTotals = %+v", snapshot.ProjectTotals)
	}
	if snapshot.ProjectTotalsSince == nil || *snapshot.ProjectTotalsSince != "2026-11-17" {
		t.Fatalf("since = %v", snapshot.ProjectTotalsSince)
	}
}
