package db

import (
	"database/sql"
	"errors"
	"reflect"
	"testing"
	"time"
)

func readStoredNativeItem(t *testing.T, handle *DbHandle, harness, itemID string) NativeUsageItem {
	t.Helper()
	var item NativeUsageItem
	err := handle.Reader().query(usageCtx(), func(conn *sql.Conn) error {
		var err error
		item, err = scanNativeItem(conn.QueryRowContext(usageCtx(), nativeItemLookupSQL, harness, itemID))
		return err
	})
	if err != nil {
		t.Fatalf("read item %s/%s: %v", harness, itemID, err)
	}
	return item
}

func insertLaunchEvent(t *testing.T, handle *DbHandle, at int64, model, worktree, runtimeModel string) {
	t.Helper()
	launched := time.Unix(at, 0).UTC().Format(time.RFC3339)
	payload := `{"worktree":"` + worktree + `","runtime_model":"` + runtimeModel + `","model":"` + model + `","launched_at":"` + launched + `"}`
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(usageCtx(),
			`INSERT INTO workflow_events (ts, project, type, source, emitter, payload, delivery)
			 VALUES (?, 'p', 'builder-launched', 'deterministic', 'wrapper', ?, 'pending')`,
			launched, payload)
		return err
	}); err != nil {
		t.Fatalf("launch: %v", err)
	}
}

func TestMergeNativeItemTiebreaks(t *testing.T) {
	early := baseItem("claude", "m1", "sess-a", "2026-11-17", 10, 1)
	late := baseItem("claude", "m1", "sess-a", "2026-11-17", 10, 9)
	late.Ts = early.Ts + 60
	late.UpdatedTs = late.Ts
	merged, err := MergeNativeItem(early, late)
	if err != nil {
		t.Fatal(err)
	}
	if merged.AllOutput != 9 || merged.SessionID != "sess-a" || merged.Ts != early.Ts || merged.Day != "2026-11-17" {
		t.Fatalf("merged = %+v", merged)
	}
	if merged.IdentityConflict {
		t.Fatal("one session should not conflict")
	}

	conflicting := baseItem("claude", "m1", "sess-b", "2026-11-17", 10, 9)
	conflicting.Ts = early.Ts
	conflicting.UpdatedTs = early.Ts
	conflicting, _ = MergeNativeItem(early, conflicting)
	if !conflicting.IdentityConflict || conflicting.SessionID != "sess-a" {
		t.Fatalf("conflict = %+v", conflicting)
	}

	modelA := baseItem("claude", "m2", "s1", "2026-11-17", 1, 1)
	modelA.Model = ptrOf("a")
	modelB := baseItem("claude", "m2", "s1", "2026-11-17", 1, 1)
	modelB.Model = ptrOf("b")
	modelMerged, _ := MergeNativeItem(modelA, modelB)
	if !modelMerged.ModelConflict || modelMerged.Model != nil {
		t.Fatalf("model = %+v", modelMerged)
	}

	cwdA := baseItem("claude", "m3", "s1", "2026-11-17", 1, 1)
	cwdB := cwdA
	cwdA.Cwd = ptrOf("/b")
	cwdB.Cwd = ptrOf("/a")
	cwdMerged, _ := MergeNativeItem(cwdA, cwdB)
	if cwdMerged.Cwd == nil || *cwdMerged.Cwd != "/a" {
		t.Fatalf("cwd = %v", cwdMerged.Cwd)
	}
}

func TestMergeNativeItemOpenCodeOverride(t *testing.T) {
	handle := openMemory(t)
	first := baseItem("opencode", "ses|msg|v2", "ses", "2026-11-17", 1, 1)
	first.Agent = "OpenCode"
	first.Projection = ptrOf("v2")
	first.Model = ptrOf("opencode-go/jaxflow-builder-default")
	first.RawModel = first.Model
	first.Cwd = ptrOf("/w")
	first.ModelConflict = true
	mustInsertItem(t, handle, first)
	incoming := first
	incoming.Model = ptrOf("opencode-go/jaxflow-builder-default")
	incoming.ModelConflict = false
	status, err := UpsertNativeUsageItem(usageCtx(), handle.Writer(), incoming)
	if err != nil || status != "updated" {
		t.Fatalf("status = %q err = %v", status, err)
	}
	var model, cwd, rawModel string
	var conflict int
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		return tx.QueryRowContext(usageCtx(),
			"SELECT model, model_conflict, cwd, raw_model FROM native_usage_items WHERE harness = 'opencode' AND item_id = 'ses|msg|v2'",
		).Scan(&model, &conflict, &cwd, &rawModel)
	}); err != nil {
		t.Fatal(err)
	}
	if conflict != 0 || model != "opencode-go/jaxflow-builder-default" || cwd != "/w" || rawModel != model {
		t.Fatalf("row = %q %d %q %q", model, conflict, cwd, rawModel)
	}
}

func TestCodexContextBackfillAndConflict(t *testing.T) {
	handle := openMemory(t)
	item := baseItem("codex", "thread-1|resp-1", "thread-1", "2026-11-17", 100, 20)
	item.Agent = "Codex"
	item.FileIdentity = ptrOf("r.jsonl")
	item.TurnID = ptrOf("turn-1")
	item.RootTurnID = ptrOf("turn-1")
	mustInsertItem(t, handle, item)
	recomputeAll(t, handle)
	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if len(snapshot.ByModel) != 1 || snapshot.ByModel[0].Name != UnknownModelFilter {
		t.Fatalf("models = %+v", snapshot.ByModel)
	}

	context := NativeContext{FileIdentity: "r.jsonl", TurnID: "turn-1", RootTurnID: "turn-1", Model: "gpt-5.6-luna"}
	if status, err := InsertNativeContext(usageCtx(), handle.Writer(), context, usageNow); err != nil || status != "inserted" {
		t.Fatalf("context = %q %v", status, err)
	}
	if _, err := UpsertNativeUsageItem(usageCtx(), handle.Writer(), item); err != nil {
		t.Fatal(err)
	}
	recomputeAll(t, handle)
	snapshot = querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if len(snapshot.ByModel) != 1 || snapshot.ByModel[0].Name != "gpt-5.6-luna" {
		t.Fatalf("models = %+v", snapshot.ByModel)
	}

	if status, err := InsertNativeContext(usageCtx(), handle.Writer(), NativeContext{
		FileIdentity: "r.jsonl", TurnID: "turn-1", RootTurnID: "turn-1", Model: "other",
	}, usageNow); err != nil || status != "conflict" {
		t.Fatalf("conflict = %q %v", status, err)
	}
	recomputeAll(t, handle)
	snapshot = querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if len(snapshot.ByModel) != 1 || snapshot.ByModel[0].Name != UnknownModelFilter {
		t.Fatalf("models after conflict = %+v", snapshot.ByModel)
	}
}

func TestSelectIngestionCandidatesHotAndFair(t *testing.T) {
	handle := openMemory(t)
	ids := []string{"p/a.jsonl", "p/b.jsonl", "p/c.jsonl", "p/d.jsonl", "p/e.jsonl", "p/f.jsonl", "p/g.jsonl", "p/h.jsonl"}
	for _, identity := range ids {
		if _, err := RegisterNativeFile(usageCtx(), handle.Writer(), "claude", identity, false, usageNow); err != nil {
			t.Fatal(err)
		}
	}
	for _, identity := range ids {
		if err := MarkFileCurrent(usageCtx(), handle.Writer(), "claude", identity, 1, usageNow-3600, usageNow, nil); err != nil {
			t.Fatal(err)
		}
	}
	if err := MarkFileCurrent(usageCtx(), handle.Writer(), "claude", "p/g.jsonl", 1, usageNow, usageNow, nil); err != nil {
		t.Fatal(err)
	}
	if err := MarkFileCurrent(usageCtx(), handle.Writer(), "claude", "p/h.jsonl", 1, usageNow, usageNow, nil); err != nil {
		t.Fatal(err)
	}
	first, err := SelectIngestionCandidates(usageCtx(), handle.Writer(), "claude", usageNow, 6)
	if err != nil {
		t.Fatal(err)
	}
	if len(first) != 6 || first[0].Identity != "p/g.jsonl" || first[1].Identity != "p/h.jsonl" {
		t.Fatalf("first = %+v", first)
	}
	second, err := SelectIngestionCandidates(usageCtx(), handle.Writer(), "claude", usageNow, 6)
	if err != nil {
		t.Fatal(err)
	}
	fairFirst := map[string]struct{}{}
	for _, candidate := range first[2:] {
		fairFirst[candidate.Identity] = struct{}{}
	}
	rotated := false
	for _, candidate := range second[2:] {
		if _, ok := fairFirst[candidate.Identity]; !ok {
			rotated = true
		}
	}
	if !rotated {
		t.Fatalf("fair rotation did not advance: %+v -> %+v", first, second)
	}
}

func TestApplyFileBatchOptimisticLock(t *testing.T) {
	handle := openMemory(t)
	checkpoint := NativeFileCheckpoint{
		Source: "claude", Identity: "p/one.jsonl", Generation: "1:1", Dev: "1", Ino: "1",
		Size: 100, Mtime: usageNow, Offset: 50, Done: true, ProcessedAt: usageNow,
	}
	if _, err := ApplyFileBatch(usageCtx(), handle.Writer(), FileBatch{
		Checkpoint: checkpoint, ExpectedPrior: nil, Now: usageNow,
	}); err != nil {
		t.Fatal(err)
	}
	wrongPrior := checkpoint
	wrongPrior.Offset = 49
	next := checkpoint
	next.Offset = 100
	if _, err := ApplyFileBatch(usageCtx(), handle.Writer(), FileBatch{
		Checkpoint: next, ExpectedPrior: &wrongPrior, Items: []NativeUsageItem{baseItem("claude", "m1", "s1", "2026-11-17", 1, 1)}, Now: usageNow,
	}); !errors.Is(err, ErrCheckpointConflict) {
		t.Fatalf("error = %v", err)
	}
	var count int
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		return tx.QueryRowContext(usageCtx(), "SELECT COUNT(*) FROM native_usage_items").Scan(&count)
	}); err != nil {
		t.Fatal(err)
	}
	if count != 0 {
		t.Fatalf("items = %d", count)
	}
	stored, err := GetFileCheckpoint(usageCtx(), handle.Reader(), "claude", "p/one.jsonl")
	if err != nil || stored == nil || stored.Offset != 50 {
		t.Fatalf("checkpoint = %+v %v", stored, err)
	}
}

func TestPrunePreservesFrozenRollups(t *testing.T) {
	handle := openMemory(t)
	old := baseItem("claude", "old", "s1", "2026-08-01", 3, 0)
	mustInsertItem(t, handle, old)
	recomputeAll(t, handle)
	deleted, err := PruneNativeUsage(usageCtx(), handle.Writer(), usageNow)
	if err != nil || deleted != 1 {
		t.Fatalf("prune = %d %v", deleted, err)
	}
	var frozen string
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		return tx.QueryRowContext(usageCtx(), "SELECT frozen_through_day FROM native_usage_rollup_state WHERE id = 1").Scan(&frozen)
	}); err != nil {
		t.Fatal(err)
	}
	if frozen != "2026-08-20" {
		t.Fatalf("frozen = %q", frozen)
	}
	if err := RefreshUsageRollups(usageCtx(), handle.Writer(), usageNow); err != nil {
		t.Fatal(err)
	}
	again := querySnapshot(t, handle, UsageQueryParams{From: ptrOf("2026-07-18"), To: ptrOf("2026-08-05")})
	if again.TotalTokens != 3 || again.StartDay != "2026-08-01" {
		t.Fatalf("frozen = %+v", again)
	}
	if err := RefreshUsageRollups(usageCtx(), handle.Writer(), usageNow); err != nil {
		t.Fatal(err)
	}
	last := querySnapshot(t, handle, UsageQueryParams{From: ptrOf("2026-07-18"), To: ptrOf("2026-08-05")})
	if last.TotalTokens != 3 {
		t.Fatalf("frozen wiped = %+v", last)
	}
	// Pending work before frozen_through_day clamps to frozen_through_day.
	mustInsertItem(t, handle, baseItem("claude", "frozen-late", "s1", "2026-08-01", 3, 0))
	if state := readRollupState(t, handle); state.dirtyFromDay.String != "2026-08-01" {
		t.Fatalf("marker = %+v", state)
	}
	if err := RefreshUsageRollups(usageCtx(), handle.Writer(), usageNow); err != nil {
		t.Fatal(err)
	}
	if state := readRollupState(t, handle); state.dirtyFromDay.Valid {
		t.Fatalf("marker after clamped refresh = %+v", state)
	}
	clamped := querySnapshot(t, handle, UsageQueryParams{From: ptrOf("2026-07-18"), To: ptrOf("2026-08-05")})
	if clamped.TotalTokens != 3 {
		t.Fatalf("frozen wiped by dirty day = %+v", clamped)
	}
}

func TestAttributeOpenCodeModels(t *testing.T) {
	handle := openMemory(t)
	insertLaunchEvent(t, handle, 1000, "opencode-go/deepseek-v4.1-flash", "/w1", "opencode-go/jaxflow-builder-default")
	insertLaunchEvent(t, handle, 2000, "xai/grok-4.7", "/w1", "opencode-go/jaxflow-builder-default")
	makeItem := func(itemID string, ts int64, cwd string) NativeUsageItem {
		item := baseItem("opencode", itemID, "ses", "2026-11-17", 1, 1)
		item.Agent = "OpenCode"
		item.Projection = ptrOf("v2")
		item.Cwd = ptrOf(cwd)
		item.RawModel = ptrOf("opencode-go/jaxflow-builder-default")
		item.Model = item.RawModel
		item.Ts = ts
		item.UpdatedTs = ts
		return item
	}
	for _, item := range []NativeUsageItem{
		makeItem("between", 1500, "/w1"),
		makeItem("after", 2500, "/w1"),
		makeItem("before", 500, "/w1"),
		makeItem("other-cwd", 2500, "/w2"),
	} {
		mustInsertItem(t, handle, item)
	}
	changed, err := AttributeOpenCodeModels(usageCtx(), handle)
	if err != nil || changed != 2 {
		t.Fatalf("changed = %d err = %v", changed, err)
	}
	modelOf := func(itemID string) string {
		var model string
		if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
			return tx.QueryRowContext(usageCtx(),
				"SELECT model FROM native_usage_items WHERE item_id = ?", itemID).Scan(&model)
		}); err != nil {
			t.Fatal(err)
		}
		return model
	}
	if modelOf("between") != "opencode-go/deepseek-v4.1-flash" || modelOf("after") != "xai/grok-4.7" {
		t.Fatalf("attribution = %q %q", modelOf("between"), modelOf("after"))
	}
	if modelOf("before") != "opencode-go/jaxflow-builder-default" || modelOf("other-cwd") != "opencode-go/jaxflow-builder-default" {
		t.Fatalf("unmatched = %q %q", modelOf("before"), modelOf("other-cwd"))
	}
	begins := 0
	handle.Writer().BeforeBeginImmediate = func() { begins++ }
	if changed, err := AttributeOpenCodeModels(usageCtx(), handle); err != nil || changed != 0 {
		t.Fatalf("idempotent = %d %v", changed, err)
	}
	if begins != 0 {
		t.Fatalf("unchanged attribution began %d writer transactions", begins)
	}
}

func TestOpenCodeCursorFailClosed(t *testing.T) {
	handle := openMemory(t)
	fresh, err := GetOpenCodeCursor(usageCtx(), handle.Reader())
	if err != nil || fresh != (OpenCodeCursorState{V: 1}) {
		t.Fatalf("fresh = %+v %v", fresh, err)
	}
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(usageCtx(),
			`INSERT INTO native_usage_sources (source, state, progress, updated_at) VALUES ('opencode', 'indexing', ?, 1)`,
			`{"v":1,"complete":true,"v1":{"after":"01","ceiling":null,"done":false},"v2":{"after":"5","ceiling":"7","done":true}}`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	cursor, err := GetOpenCodeCursor(usageCtx(), handle.Reader())
	if err != nil {
		t.Fatal(err)
	}
	if !cursor.Complete || cursor.V2.After == nil || *cursor.V2.After != "5" || cursor.V1.After != nil {
		t.Fatalf("cursor = %+v", cursor)
	}
}

func TestOpenCodeCursorNullAndEmptyProgress(t *testing.T) {
	handle := openMemory(t)
	if err := SetNativeSourceStatus(usageCtx(), handle.Writer(), SourceCoverage{
		Source: "opencode", State: "disabled", Warnings: []string{},
	}, 1); err != nil {
		t.Fatal(err)
	}
	cursor, err := GetOpenCodeCursor(usageCtx(), handle.Reader())
	if err != nil || cursor != (OpenCodeCursorState{V: 1}) {
		t.Fatalf("null progress cursor = %+v err = %v", cursor, err)
	}
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(usageCtx(),
			"UPDATE native_usage_sources SET progress = '' WHERE source = 'opencode'")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	cursor, err = GetOpenCodeCursor(usageCtx(), handle.Reader())
	if err != nil || cursor != (OpenCodeCursorState{V: 1}) {
		t.Fatalf("empty progress cursor = %+v err = %v", cursor, err)
	}
}

func TestGetRegistryCountsEmptySource(t *testing.T) {
	handle := openMemory(t)
	counts, err := GetRegistryCounts(usageCtx(), handle.Reader(), "claude", usageNow)
	if err != nil {
		t.Fatalf("empty counts err = %v", err)
	}
	if counts != (RegistryCounts{}) {
		t.Fatalf("counts = %+v want zero", counts)
	}
}

func TestRecomputeCanonicalizesOpenCodeV2OverV1(t *testing.T) {
	handle := openMemory(t)
	for _, item := range []NativeUsageItem{
		func() NativeUsageItem {
			value := baseItem("opencode", "ses|m|v1", "ses", "2026-11-17", 1, 1)
			value.Agent = "OpenCode"
			value.Projection = ptrOf("v1")
			return value
		}(),
		func() NativeUsageItem {
			value := baseItem("opencode", "ses|m|v2", "ses", "2026-11-17", 100, 30)
			value.Agent = "OpenCode"
			value.Projection = ptrOf("v2")
			return value
		}(),
	} {
		mustInsertItem(t, handle, item)
	}
	recomputeAll(t, handle)
	snapshot := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if snapshot.TotalTokens != 130 {
		t.Fatalf("tokens = %d", snapshot.TotalTokens)
	}
	var gaps int
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		return tx.QueryRowContext(usageCtx(), "SELECT COALESCE(SUM(v1_gap_items), 0) FROM native_usage_session_days").Scan(&gaps)
	}); err != nil {
		t.Fatal(err)
	}
	if gaps != 0 {
		t.Fatalf("gaps = %d", gaps)
	}
}

func TestApplyFileBatchReusesPreparedStatements(t *testing.T) {
	handle := openTestHandle(t)
	first := baseItem("claude", "m1", "s1", "2026-11-17", 10, 5)
	first.Model = ptrOf("model-a")
	first.Cwd = ptrOf("/w1")
	first.Cost = &UsageCost{Amount: 1.5, Provenance: "source-reported", Currency: ptrOf("USD")}
	repeat := baseItem("claude", "m1", "s1", "2026-11-17", 25, 9)
	repeat.Ts = first.Ts + 60
	repeat.UpdatedTs = repeat.Ts
	repeat.Model = ptrOf("model-a")
	repeat.Cwd = ptrOf("/w1")
	repeat.Cost = &UsageCost{Amount: 2.5, Provenance: "source-reported", Currency: ptrOf("EUR")}
	v1 := baseItem("opencode", "ses-v1|m1|v1", "ses-v1", "2026-11-17", 7, 3)
	v1.Agent = "OpenCode"
	v1.Model = nil
	v1.Details = NativeItemDetails{}
	v1.Projection = ptrOf("v1")
	v2 := baseItem("opencode", "ses-v2|m1|v2", "ses-v2", "2026-11-17", 100, 20)
	v2.Agent = "OpenCode"
	v2.Projection = ptrOf("v2")
	v2.RawModel = ptrOf("opencode/raw-v2")
	v2.Model = v2.RawModel
	v2.UpdatedTs = usageNow
	v2Later := baseItem("opencode", "ses-v2|m2|v2", "ses-v2", "2026-11-17", 40, 10)
	v2Later.Agent = "OpenCode"
	v2Later.Projection = ptrOf("v2")
	v2Later.UpdatedTs = usageNow - 3600
	rejected := baseItem("claude", "old", "s1", "2026-08-19", 1, 1)
	checkpoint := NativeFileCheckpoint{
		Source: "claude", Identity: "p/many.jsonl", Generation: "1:1", Dev: "1", Ino: "1",
		Size: 300, Mtime: usageNow, Offset: 100, Done: true, ProcessedAt: usageNow,
	}
	result, err := ApplyFileBatch(usageCtx(), handle.Writer(), FileBatch{
		Checkpoint: checkpoint, ExpectedPrior: nil, Now: usageNow,
		Items: []NativeUsageItem{first, repeat, v1, v2, v2Later, rejected},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Inserted != 4 || result.Updated != 1 || result.Rejected != 1 || !result.CheckpointAdvanced {
		t.Fatalf("first result = %+v", result)
	}
	storedCheckpoint, err := GetFileCheckpoint(usageCtx(), handle.Reader(), "claude", "p/many.jsonl")
	if err != nil || storedCheckpoint == nil || storedCheckpoint.Offset != 100 || !storedCheckpoint.Done {
		t.Fatalf("checkpoint = %+v err = %v", storedCheckpoint, err)
	}
	m1 := readStoredNativeItem(t, handle, "claude", "m1")
	if m1.AllInput != 25 || m1.AllOutput != 9 || m1.Cost == nil || m1.Cost.Amount != 2.5 ||
		m1.Cost.Currency == nil || *m1.Cost.Currency != "EUR" || m1.Cwd == nil || *m1.Cwd != "/w1" {
		t.Fatalf("m1 = %+v", m1)
	}
	storedV1 := readStoredNativeItem(t, handle, "opencode", "ses-v1|m1|v1")
	if storedV1.Day != "2026-11-17" || storedV1.AllInput != 7 || storedV1.AllOutput != 3 ||
		storedV1.Details.Input != nil || storedV1.Projection == nil || *storedV1.Projection != "v1" {
		t.Fatalf("v1 = %+v", storedV1)
	}
	storedV2 := readStoredNativeItem(t, handle, "opencode", "ses-v2|m1|v2")
	if storedV2.Model == nil || *storedV2.Model != "opencode/raw-v2" || storedV2.RawModel == nil ||
		*storedV2.RawModel != "opencode/raw-v2" || storedV2.Projection == nil || *storedV2.Projection != "v2" {
		t.Fatalf("v2 = %+v", storedV2)
	}
	if got := readStoredNativeItem(t, handle, "opencode", "ses-v2|m2|v2").AllInput; got != 40 {
		t.Fatalf("later v2 input = %d", got)
	}
	if count := scanReaderOne[int](t, handle.Reader(), "SELECT COUNT(*) FROM native_usage_items"); count != 4 {
		t.Fatalf("item count = %d want 4", count)
	}
	factTime := func(sessionID, projection string) int64 {
		return scanReaderOne[int64](t, handle.Reader(),
			"SELECT time_updated FROM native_usage_session_facts WHERE harness = 'opencode' AND session_id = ? AND projection = ?",
			sessionID, projection)
	}
	if factTime("ses-v1", "v1") != v1.UpdatedTs || factTime("ses-v2", "v2") != usageNow {
		t.Fatalf("session facts = v1 %d v2 %d", factTime("ses-v1", "v1"), factTime("ses-v2", "v2"))
	}

	in, out := int64(150), int64(30)
	second := v2
	second.AllInput, second.AllOutput = in, out
	second.Details = NativeItemDetails{Input: &in, Output: &out}
	second.UpdatedTs = usageNow + 60
	extra := baseItem("opencode", "ses-v3|m1|v1", "ses-v3", "2026-11-17", 11, 4)
	extra.Agent = "OpenCode"
	extra.Projection = ptrOf("v1")
	nextCheckpoint := checkpoint
	nextCheckpoint.Offset = 200
	result, err = ApplyFileBatch(usageCtx(), handle.Writer(), FileBatch{
		Checkpoint: nextCheckpoint, ExpectedPrior: &checkpoint, Now: usageNow,
		Items: []NativeUsageItem{second, extra},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Inserted != 1 || result.Updated != 1 || result.Rejected != 0 || !result.CheckpointAdvanced {
		t.Fatalf("second result = %+v", result)
	}
	storedCheckpoint, err = GetFileCheckpoint(usageCtx(), handle.Reader(), "claude", "p/many.jsonl")
	if err != nil || storedCheckpoint == nil || storedCheckpoint.Offset != 200 {
		t.Fatalf("second checkpoint = %+v err = %v", storedCheckpoint, err)
	}
	updatedV2 := readStoredNativeItem(t, handle, "opencode", "ses-v2|m1|v2")
	if updatedV2.AllInput != 150 || updatedV2.AllOutput != 30 || updatedV2.Details.Input == nil || *updatedV2.Details.Input != 150 {
		t.Fatalf("updated v2 = %+v", updatedV2)
	}
	if factTime("ses-v2", "v2") != usageNow+60 {
		t.Fatalf("updated v2 fact = %d", factTime("ses-v2", "v2"))
	}
	if err := RefreshUsageRollups(usageCtx(), handle.Writer(), usageNow); err != nil {
		t.Fatal(err)
	}
	snapshot := querySnapshot(t, handle, UsageQueryParams{From: ptrOf("2026-11-17"), To: ptrOf("2026-11-17")})
	if snapshot.TotalTokens != 34+10+180+50+15 {
		t.Fatalf("snapshot total = %d want %d", snapshot.TotalTokens, 34+10+180+50+15)
	}
}

func TestApplyFileBatchRollsBackFailedLaterItem(t *testing.T) {
	handle := openTestHandle(t)
	execWrite(t, handle.Writer(),
		`CREATE TRIGGER fail_later_item BEFORE INSERT ON native_usage_items
		 WHEN NEW.item_id = 'm2'
		 BEGIN SELECT RAISE(ABORT, 'later item failed'); END`)
	checkpoint := NativeFileCheckpoint{
		Source: "claude", Identity: "p/fail.jsonl", Generation: "1:1", Dev: "1", Ino: "1",
		Size: 200, Mtime: usageNow, Offset: 100, Done: true, ProcessedAt: usageNow,
	}
	_, err := ApplyFileBatch(usageCtx(), handle.Writer(), FileBatch{
		Checkpoint: checkpoint, ExpectedPrior: nil, Now: usageNow,
		Items: []NativeUsageItem{
			baseItem("claude", "m1", "s1", "2026-11-17", 1, 1),
			baseItem("claude", "m2", "s1", "2026-11-17", 2, 2),
		},
	})
	if err == nil {
		t.Fatal("expected later item failure")
	}
	if count := scanReaderOne[int](t, handle.Reader(), "SELECT COUNT(*) FROM native_usage_items"); count != 0 {
		t.Fatalf("items after rollback = %d", count)
	}
	stored, err := GetFileCheckpoint(usageCtx(), handle.Reader(), "claude", "p/fail.jsonl")
	if err != nil || stored != nil {
		t.Fatalf("checkpoint after rollback = %+v err = %v", stored, err)
	}
}

func TestPersistOpenCodeBatchCursorAndSecondBatch(t *testing.T) {
	handle := openTestHandle(t)
	v1 := baseItem("opencode", "ses-a|m1|v1", "ses-a", "2026-11-17", 7, 3)
	v1.Agent = "OpenCode"
	v1.Projection = ptrOf("v1")
	v2 := baseItem("opencode", "ses-a|m2|v2", "ses-a", "2026-11-17", 100, 20)
	v2.Agent = "OpenCode"
	v2.Projection = ptrOf("v2")
	rejected := baseItem("opencode", "old|m|v1", "old", "2026-08-19", 1, 1)
	state := OpenCodeCursorState{
		V:  1,
		V1: OpenCodeTableCursor{After: ptrOf("10"), Ceiling: ptrOf("20"), Done: false},
		V2: OpenCodeTableCursor{Done: true},
	}
	result, err := PersistOpenCodeBatch(usageCtx(), handle.Writer(), []NativeUsageItem{v1, v2, rejected}, state, usageNow)
	if err != nil {
		t.Fatal(err)
	}
	if result.Inserted != 2 || result.Updated != 0 || result.Rejected != 1 || result.CheckpointAdvanced {
		t.Fatalf("result = %+v", result)
	}
	cursor, err := GetOpenCodeCursor(usageCtx(), handle.Reader())
	if err != nil || !reflect.DeepEqual(cursor, state) {
		t.Fatalf("cursor = %+v want %+v err = %v", cursor, state, err)
	}
	in, out := int64(150), int64(30)
	repeat := v2
	repeat.AllInput, repeat.AllOutput = in, out
	repeat.Details = NativeItemDetails{Input: &in, Output: &out}
	repeat.UpdatedTs = usageNow + 60
	next := state
	next.V2.After = ptrOf("30")
	next.Complete = true
	result, err = PersistOpenCodeBatch(usageCtx(), handle.Writer(), []NativeUsageItem{repeat}, next, usageNow+60)
	if err != nil {
		t.Fatal(err)
	}
	if result.Inserted != 0 || result.Updated != 1 || result.Rejected != 0 || result.CheckpointAdvanced {
		t.Fatalf("second result = %+v", result)
	}
	cursor, err = GetOpenCodeCursor(usageCtx(), handle.Reader())
	if err != nil || !reflect.DeepEqual(cursor, next) {
		t.Fatalf("second cursor = %+v want %+v err = %v", cursor, next, err)
	}
	if stored := readStoredNativeItem(t, handle, "opencode", "ses-a|m2|v2"); stored.AllInput != 150 || stored.AllOutput != 30 {
		t.Fatalf("repeat = %+v", stored)
	}
}

func TestUpsertNativeUsageItemSingletonStatus(t *testing.T) {
	handle := openTestHandle(t)
	old := baseItem("claude", "old-singleton", "s1", "2020-01-01", 3, 1)
	status, err := UpsertNativeUsageItem(usageCtx(), handle.Writer(), old)
	if err != nil || status != "inserted" {
		t.Fatalf("insert = %q %v", status, err)
	}
	updated := old
	updated.AllInput = 6
	updated.Details = NativeItemDetails{Input: ptrOf(int64(6)), Output: ptrOf(int64(1))}
	updated.UpdatedTs = old.UpdatedTs + 60
	status, err = UpsertNativeUsageItem(usageCtx(), handle.Writer(), updated)
	if err != nil || status != "updated" {
		t.Fatalf("update = %q %v", status, err)
	}
}

func TestPruneDoesNotResurrectOpenCodeV1WhenV2Pruned(t *testing.T) {
	handle := openMemory(t)
	oldV2 := baseItem("opencode", "ses-mixed|old|v2", "ses-mixed", "2026-08-01", 100, 20)
	oldV2.Agent = "OpenCode"
	oldV2.Projection = ptrOf("v2")
	oldV2.Ts = usageNow - 109*86400
	oldV2.UpdatedTs = oldV2.Ts

	newV1 := baseItem("opencode", "ses-mixed|new|v1", "ses-mixed", "2026-11-17", 50, 10)
	newV1.Agent = "OpenCode"
	newV1.Projection = ptrOf("v1")
	newV1.Ts = usageNow - 86400
	newV1.UpdatedTs = newV1.Ts

	mustInsertItem(t, handle, oldV2)
	mustInsertItem(t, handle, newV1)
	recomputeAll(t, handle)

	deleted, err := PruneNativeUsage(usageCtx(), handle.Writer(), usageNow)
	if err != nil || deleted != 1 {
		t.Fatalf("prune deleted = %d err = %v", deleted, err)
	}
	var retainedV2Facts int
	if err := handle.Writer().WriteTx(usageCtx(), func(tx *Tx) error {
		return tx.QueryRowContext(usageCtx(),
			`SELECT COUNT(*) FROM native_usage_session_facts
			  WHERE harness = 'opencode' AND session_id = 'ses-mixed' AND projection = 'v2'`).Scan(&retainedV2Facts)
	}); err != nil {
		t.Fatal(err)
	}
	if retainedV2Facts != 1 {
		t.Fatalf("retained v2 session facts = %d want 1", retainedV2Facts)
	}

	if err := RefreshUsageRollups(usageCtx(), handle.Writer(), usageNow); err != nil {
		t.Fatal(err)
	}
	recent := querySnapshot(t, handle, UsageQueryParams{Range: 30})
	if recent.TotalTokens != 0 {
		t.Fatalf("v1 resurrected in recent totals: %+v", recent)
	}
	if recent.ExcludedV1Items != 1 || recent.MixedProjectionSessions != 1 {
		t.Fatalf("v1 gap diagnostics = items:%d sessions:%d want 1/1", recent.ExcludedV1Items, recent.MixedProjectionSessions)
	}
	frozen := querySnapshot(t, handle, UsageQueryParams{From: ptrOf("2026-08-01"), To: ptrOf("2026-08-05")})
	if frozen.TotalTokens != 120 {
		t.Fatalf("frozen v2 total = %d want 120", frozen.TotalTokens)
	}
}
