package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"sort"
	"time"
)

func int64Ptr(value sql.NullInt64) *int64 {
	if !value.Valid {
		return nil
	}
	v := value.Int64
	return &v
}

type nativeItemRow struct {
	harness          string
	itemID           string
	sessionID        string
	childID          string
	parentID         sql.NullString
	isChild          int64
	provenance       string
	agent            string
	model            sql.NullString
	modelConflict    int64
	identityConflict int64
	ts               int64
	updatedTs        int64
	day              string
	allInput         int64
	allOutput        int64
	inputTokens      sql.NullInt64
	outputTokens     sql.NullInt64
	cacheRead        sql.NullInt64
	cacheWrite       sql.NullInt64
	reasoning        sql.NullInt64
	costAmount       sql.NullFloat64
	costProvenance   sql.NullString
	costCurrency     sql.NullString
	projection       sql.NullString
	fileIdentity     sql.NullString
	turnID           sql.NullString
	rootTurnID       sql.NullString
	cwd              sql.NullString
	rawModel         sql.NullString
}

const nativeItemColumns = `harness, item_id, session_id, child_id, parent_id, is_child, provenance, agent,
	model, model_conflict, identity_conflict, ts, updated_ts, day, all_input, all_output,
	input_tokens, output_tokens, cache_read, cache_write, reasoning, cost_amount,
	cost_provenance, cost_currency, projection, file_identity, turn_id, root_turn_id, cwd, raw_model`

func rowToNativeItem(row nativeItemRow) NativeUsageItem {
	item := NativeUsageItem{
		Harness:          row.harness,
		ItemID:           row.itemID,
		SessionID:        row.sessionID,
		ChildID:          stringPtr(sql.NullString{String: row.childID, Valid: row.childID != ""}),
		ParentID:         stringPtr(row.parentID),
		IsChild:          row.isChild == 1,
		Provenance:       row.provenance,
		Agent:            row.agent,
		Model:            stringPtr(row.model),
		ModelConflict:    row.modelConflict == 1,
		IdentityConflict: row.identityConflict == 1,
		Ts:               row.ts,
		UpdatedTs:        row.updatedTs,
		Day:              row.day,
		AllInput:         row.allInput,
		AllOutput:        row.allOutput,
		Details: NativeItemDetails{
			Input:      int64Ptr(row.inputTokens),
			Output:     int64Ptr(row.outputTokens),
			CacheRead:  int64Ptr(row.cacheRead),
			CacheWrite: int64Ptr(row.cacheWrite),
			Reasoning:  int64Ptr(row.reasoning),
		},
		Projection:   stringPtr(row.projection),
		FileIdentity: stringPtr(row.fileIdentity),
		TurnID:       stringPtr(row.turnID),
		RootTurnID:   stringPtr(row.rootTurnID),
		Cwd:          stringPtr(row.cwd),
		RawModel:     stringPtr(row.rawModel),
	}
	if row.costAmount.Valid {
		item.Cost = &UsageCost{
			Amount:     row.costAmount.Float64,
			Provenance: "source-reported",
			Currency:   stringPtr(row.costCurrency),
		}
	}
	return item
}

func scanNativeItem(scanner interface{ Scan(...any) error }) (NativeUsageItem, error) {
	var row nativeItemRow
	err := scanner.Scan(
		&row.harness, &row.itemID, &row.sessionID, &row.childID, &row.parentID, &row.isChild,
		&row.provenance, &row.agent, &row.model, &row.modelConflict, &row.identityConflict,
		&row.ts, &row.updatedTs, &row.day, &row.allInput, &row.allOutput,
		&row.inputTokens, &row.outputTokens, &row.cacheRead, &row.cacheWrite, &row.reasoning,
		&row.costAmount, &row.costProvenance, &row.costCurrency, &row.projection,
		&row.fileIdentity, &row.turnID, &row.rootTurnID, &row.cwd, &row.rawModel,
	)
	return rowToNativeItem(row), err
}

func getNativeItemRow(ctx context.Context, tx *Tx, harness, itemID string) (*NativeUsageItem, error) {
	row := tx.QueryRowContext(ctx,
		"SELECT "+nativeItemColumns+" FROM native_usage_items WHERE harness = ? AND item_id = ?", harness, itemID)
	item, err := scanNativeItem(row)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &item, nil
}

func counterTuple(item NativeUsageItem) []int64 {
	return []int64{
		derefInt64(item.Details.Output),
		derefInt64(item.Details.Input),
		derefInt64(item.Details.CacheRead),
		derefInt64(item.Details.CacheWrite),
		derefInt64(item.Details.Reasoning),
	}
}

func derefInt64(value *int64) int64 {
	if value == nil {
		return 0
	}
	return *value
}

func compareTuples(a, b []int64) int {
	length := len(a)
	if len(b) > length {
		length = len(b)
	}
	for i := 0; i < length; i++ {
		av, bv := int64(0), int64(0)
		if i < len(a) {
			av = a[i]
		}
		if i < len(b) {
			bv = b[i]
		}
		if av != bv {
			if av > bv {
				return 1
			}
			return -1
		}
	}
	return 0
}

func attributionKey(item NativeUsageItem) [4]any {
	qualifier := "lead"
	if item.IsChild {
		qualifier = "child"
	}
	child := ""
	if item.ChildID != nil {
		child = *item.ChildID
	}
	return [4]any{item.Ts, item.SessionID, child, qualifier}
}

func compareAttribution(a, b [4]any) int {
	for i := 0; i < len(a); i++ {
		switch av := a[i].(type) {
		case int64:
			bv := b[i].(int64)
			if av != bv {
				if av < bv {
					return -1
				}
				return 1
			}
		case string:
			bv := b[i].(string)
			if cmp := compareUTF16(av, bv); cmp != 0 {
				return cmp
			}
		}
	}
	return 0
}

func earliestAttribution(a, b NativeUsageItem) NativeUsageItem {
	if compareAttribution(attributionKey(a), attributionKey(b)) <= 0 {
		return a
	}
	return b
}

func mergeCwd(a, b *string) *string {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	if compareUTF16(*a, *b) <= 0 {
		return a
	}
	return b
}

// MergeNativeItem is the deterministic, order-independent merge for a repeated
// native identity.
func MergeNativeItem(a, b NativeUsageItem) (NativeUsageItem, error) {
	if a.Harness != b.Harness || a.ItemID != b.ItemID {
		return NativeUsageItem{}, sql.ErrNoRows
	}
	counterWinner := a
	if a.UpdatedTs != b.UpdatedTs {
		if b.UpdatedTs > a.UpdatedTs {
			counterWinner = b
		}
	} else if compareTuples(counterTuple(a), counterTuple(b)) < 0 {
		counterWinner = b
	}
	attribution := earliestAttribution(a, b)
	ts := a.Ts
	if b.Ts < ts {
		ts = b.Ts
	}
	modelConflict := a.ModelConflict || b.ModelConflict ||
		(a.Model != nil && b.Model != nil && *a.Model != *b.Model)
	merged := counterWinner
	merged.SessionID = attribution.SessionID
	merged.ChildID = attribution.ChildID
	merged.ParentID = attribution.ParentID
	merged.IsChild = attribution.IsChild
	merged.Provenance = attribution.Provenance
	merged.Ts = ts
	merged.Day = dayOf(ts)
	if modelConflict {
		merged.Model = nil
	} else if a.Model != nil {
		merged.Model = a.Model
	} else {
		merged.Model = b.Model
	}
	merged.Cwd = mergeCwd(a.Cwd, b.Cwd)
	merged.ModelConflict = modelConflict
	childA, childB := "", ""
	if a.ChildID != nil {
		childA = *a.ChildID
	}
	if b.ChildID != nil {
		childB = *b.ChildID
	}
	merged.IdentityConflict = a.IdentityConflict || b.IdentityConflict ||
		a.SessionID != b.SessionID || childA != childB || a.IsChild != b.IsChild
	return merged, nil
}

func resolveCodexModelTx(ctx context.Context, tx *Tx, item NativeUsageItem) (NativeUsageItem, error) {
	if item.Harness != "codex" || item.Model != nil ||
		item.FileIdentity == nil || item.TurnID == nil || item.RootTurnID == nil {
		return item, nil
	}
	var model sql.NullString
	var conflict int64
	var cwd sql.NullString
	err := tx.QueryRowContext(ctx,
		"SELECT model, conflict, cwd FROM native_usage_contexts WHERE file_identity = ? AND turn_id = ? AND root_turn_id = ?",
		*item.FileIdentity, *item.TurnID, *item.RootTurnID).Scan(&model, &conflict, &cwd)
	if err == sql.ErrNoRows {
		return item, nil
	}
	if err != nil {
		return item, err
	}
	if item.Cwd == nil && cwd.Valid {
		value := cwd.String
		item.Cwd = &value
	}
	if conflict == 1 {
		item.ModelConflict = true
		return item, nil
	}
	if model.Valid {
		value := model.String
		item.Model = &value
	}
	return item, nil
}

func writeItemTx(ctx context.Context, tx *Tx, item NativeUsageItem) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_items (`+nativeItemColumns+`)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT (harness, item_id) DO UPDATE SET
		   session_id = excluded.session_id, child_id = excluded.child_id,
		   parent_id = excluded.parent_id, is_child = excluded.is_child,
		   provenance = excluded.provenance, agent = excluded.agent,
		   model = excluded.model, model_conflict = excluded.model_conflict,
		   identity_conflict = excluded.identity_conflict, ts = excluded.ts, updated_ts = excluded.updated_ts, day = excluded.day,
		   all_input = excluded.all_input, all_output = excluded.all_output,
		   input_tokens = excluded.input_tokens, output_tokens = excluded.output_tokens,
		   cache_read = excluded.cache_read, cache_write = excluded.cache_write,
		   reasoning = excluded.reasoning, cost_amount = excluded.cost_amount,
		   cost_provenance = excluded.cost_provenance, cost_currency = excluded.cost_currency,
		   projection = excluded.projection, file_identity = excluded.file_identity,
		   turn_id = excluded.turn_id, root_turn_id = excluded.root_turn_id,
		   cwd = excluded.cwd, raw_model = excluded.raw_model`,
		item.Harness, item.ItemID, item.SessionID, derefString(item.ChildID), nullableString(item.ParentID),
		boolInt(item.IsChild), item.Provenance, item.Agent, nullableString(item.Model),
		boolInt(item.ModelConflict), boolInt(item.IdentityConflict), item.Ts, item.UpdatedTs, item.Day,
		item.AllInput, item.AllOutput,
		nullableInt64(item.Details.Input), nullableInt64(item.Details.Output),
		nullableInt64(item.Details.CacheRead), nullableInt64(item.Details.CacheWrite),
		nullableInt64(item.Details.Reasoning),
		nullableFloat(item.Cost), costProvenance(item.Cost), costCurrency(item.Cost),
		nullableString(item.Projection), nullableString(item.FileIdentity),
		nullableString(item.TurnID), nullableString(item.RootTurnID),
		nullableString(item.Cwd), nullableString(item.RawModel),
	)
	return err
}

func derefString(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

func boolInt(value bool) int {
	if value {
		return 1
	}
	return 0
}

func nullableInt64(value *int64) any {
	if value == nil {
		return nil
	}
	return *value
}

func nullableFloat(cost *UsageCost) any {
	if cost == nil {
		return nil
	}
	return cost.Amount
}

func costProvenance(cost *UsageCost) any {
	if cost == nil {
		return nil
	}
	return cost.Provenance
}

func costCurrency(cost *UsageCost) any {
	if cost == nil {
		return nil
	}
	return nullableString(cost.Currency)
}

// UpsertOpenCodeSessionFact records the latest OpenCode projection fact for a
// session.
func UpsertOpenCodeSessionFact(ctx context.Context, writer *DbWriter, sessionID, projection string, updatedTs int64) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		return upsertOpenCodeSessionFactTx(ctx, tx, sessionID, projection, updatedTs)
	})
}

func upsertOpenCodeSessionFactTx(ctx context.Context, tx *Tx, sessionID, projection string, updatedTs int64) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_session_facts (harness, session_id, projection, time_updated)
		 VALUES ('opencode', ?, ?, ?)
		 ON CONFLICT (harness, session_id, projection) DO UPDATE SET
		   time_updated = MAX(native_usage_session_facts.time_updated, excluded.time_updated)`,
		sessionID, projection, updatedTs)
	return err
}

func upsertNativeUsageItemTx(ctx context.Context, tx *Tx, item NativeUsageItem) (string, string, error) {
	resolved, err := resolveCodexModelTx(ctx, tx, item)
	if err != nil {
		return "", "", err
	}
	existing, err := getNativeItemRow(ctx, tx, resolved.Harness, resolved.ItemID)
	if err != nil {
		return "", "", err
	}
	merged := resolved
	if existing != nil {
		merged, err = MergeNativeItem(*existing, resolved)
		if err != nil {
			return "", "", err
		}
	}
	if resolved.Harness == "opencode" {
		merged.Model = resolved.Model
		merged.ModelConflict = false
		merged.Cwd = resolved.Cwd
		merged.RawModel = resolved.RawModel
	}
	if err := writeItemTx(ctx, tx, merged); err != nil {
		return "", "", err
	}
	if merged.Harness == "opencode" {
		projection := ""
		if merged.Projection != nil {
			projection = *merged.Projection
		}
		if err := upsertOpenCodeSessionFactTx(ctx, tx, merged.SessionID, projection, merged.UpdatedTs); err != nil {
			return "", "", err
		}
	}
	if existing != nil {
		return "updated", merged.Day, nil
	}
	return "inserted", merged.Day, nil
}

// UpsertNativeUsageItem stores one normalized item and returns inserted/updated.
func UpsertNativeUsageItem(ctx context.Context, writer *DbWriter, item NativeUsageItem) (string, error) {
	status := ""
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		status, _, err = upsertNativeUsageItemTx(ctx, tx, item)
		return err
	})
	return status, err
}

func insertNativeContextTx(ctx context.Context, tx *Tx, context NativeContext, now int64) (string, error) {
	var existingModel sql.NullString
	var existingConflict int64
	err := tx.QueryRowContext(ctx,
		"SELECT model, conflict FROM native_usage_contexts WHERE file_identity = ? AND turn_id = ? AND root_turn_id = ?",
		context.FileIdentity, context.TurnID, context.RootTurnID).Scan(&existingModel, &existingConflict)
	exists := err == nil
	if err != nil && err != sql.ErrNoRows {
		return "", err
	}
	if exists && (existingConflict == 1 || !existingModel.Valid || existingModel.String != context.Model) {
		if _, err := tx.ExecContext(ctx,
			"UPDATE native_usage_contexts SET model = NULL, conflict = 1 WHERE file_identity = ? AND turn_id = ? AND root_turn_id = ?",
			context.FileIdentity, context.TurnID, context.RootTurnID); err != nil {
			return "", err
		}
		if _, err := tx.ExecContext(ctx,
			`UPDATE native_usage_items SET model = NULL, model_conflict = 1
			  WHERE harness = 'codex' AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
			context.FileIdentity, context.TurnID, context.RootTurnID); err != nil {
			return "", err
		}
		return "conflict", nil
	}
	if _, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_contexts (file_identity, turn_id, root_turn_id, model, conflict, created_at, cwd)
		 VALUES (?, ?, ?, ?, 0, ?, ?)
		 ON CONFLICT (file_identity, turn_id, root_turn_id) DO UPDATE SET
		   model = excluded.model,
		   cwd = COALESCE(excluded.cwd, native_usage_contexts.cwd)`,
		context.FileIdentity, context.TurnID, context.RootTurnID, context.Model, now,
		nullableString(context.Cwd)); err != nil {
		return "", err
	}
	if _, err := tx.ExecContext(ctx,
		`UPDATE native_usage_items SET model = ?
		  WHERE harness = 'codex' AND model IS NULL AND model_conflict = 0
		    AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
		context.Model, context.FileIdentity, context.TurnID, context.RootTurnID); err != nil {
		return "", err
	}
	if context.Cwd != nil {
		if _, err := tx.ExecContext(ctx,
			`UPDATE native_usage_items SET cwd = ?
			  WHERE harness = 'codex' AND cwd IS NULL
			    AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
			*context.Cwd, context.FileIdentity, context.TurnID, context.RootTurnID); err != nil {
			return "", err
		}
	}
	return "inserted", nil
}

// InsertNativeContext records a Codex turn context and backfills matching items.
func InsertNativeContext(ctx context.Context, writer *DbWriter, context NativeContext, now int64) (string, error) {
	status := ""
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		status, err = insertNativeContextTx(ctx, tx, context, now)
		return err
	})
	return status, err
}

// GetFileCheckpoint returns one registered file checkpoint.
func GetFileCheckpoint(ctx context.Context, reader *DbReader, source, identity string) (*NativeFileCheckpoint, error) {
	var checkpoint *NativeFileCheckpoint
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var row NativeFileCheckpoint
		var child, discarding, done int64
		var dev, ino sql.NullString
		var size, mtime, processedAt sql.NullInt64
		var warning sql.NullString
		err := conn.QueryRowContext(ctx,
			`SELECT source, identity, child, generation, dev, ino, size, mtime, offset, discarding, done,
			        processed_at, last_warning
			   FROM native_usage_files WHERE source = ? AND identity = ?`, source, identity).Scan(
			&row.Source, &row.Identity, &child, &row.Generation, &dev, &ino, &size, &mtime,
			&row.Offset, &discarding, &done, &processedAt, &warning)
		if err == sql.ErrNoRows {
			checkpoint = nil
			return nil
		}
		if err != nil {
			return err
		}
		row.Child = child == 1
		row.Discarding = discarding == 1
		row.Done = done == 1
		row.Dev = derefString(stringPtr(dev))
		row.Ino = derefString(stringPtr(ino))
		row.Size = int64OrZero(size)
		row.Mtime = int64OrZero(mtime)
		row.ProcessedAt = int64OrZero(processedAt)
		row.Warning = stringPtr(warning)
		checkpoint = &row
		return nil
	})
	return checkpoint, err
}

func writeFileCheckpointTx(ctx context.Context, tx *Tx, checkpoint NativeFileCheckpoint, now int64) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_files
		   (source, identity, child, generation, dev, ino, size, mtime, offset, discarding, done, processed_at, last_warning, updated_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT (source, identity) DO UPDATE SET
		   child = excluded.child,
		   generation = excluded.generation, dev = excluded.dev, ino = excluded.ino,
		   size = excluded.size, mtime = excluded.mtime, offset = excluded.offset,
		   discarding = excluded.discarding, done = excluded.done,
		   processed_at = excluded.processed_at, updated_at = excluded.updated_at,
		   failed_until = 0, last_warning = excluded.last_warning`,
		checkpoint.Source, checkpoint.Identity, boolInt(checkpoint.Child), checkpoint.Generation,
		checkpoint.Dev, checkpoint.Ino, checkpoint.Size, checkpoint.Mtime, checkpoint.Offset,
		boolInt(checkpoint.Discarding), boolInt(checkpoint.Done), checkpoint.ProcessedAt,
		nullableString(checkpoint.Warning), now)
	return err
}

// MarkFileCurrent records a confirmed healthy file state.
func MarkFileCurrent(ctx context.Context, writer *DbWriter, source, identity string, size, mtime, now int64, warning *string) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx,
			`UPDATE native_usage_files SET size = ?, mtime = ?, failed_until = 0, last_warning = ?, updated_at = ?
			  WHERE source = ? AND identity = ?`, size, mtime, nullableString(warning), now, source, identity)
		return err
	})
}

// MarkFileFailed stores a retryable failure fact.
func MarkFileFailed(ctx context.Context, writer *DbWriter, source, identity string, retryAt, now int64, warning string) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx,
			"UPDATE native_usage_files SET failed_until = ?, last_warning = ?, updated_at = ? WHERE source = ? AND identity = ?",
			retryAt, warning, now, source, identity)
		return err
	})
}

// SetNativeSourceStatus records one source coverage row.
func SetNativeSourceStatus(ctx context.Context, writer *DbWriter, status SourceCoverage, now int64) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		return setNativeSourceStatusTx(ctx, tx, status, now)
	})
}

func setNativeSourceStatusTx(ctx context.Context, tx *Tx, status SourceCoverage, now int64) error {
	warnings := status.Warnings
	if warnings == nil {
		warnings = []string{}
	}
	encoded, err := json.Marshal(warnings)
	if err != nil {
		return err
	}
	var filesDone, filesTotal int64
	if status.Progress != nil {
		filesDone = status.Progress.FilesDone
		filesTotal = status.Progress.FilesTotal
	}
	_, err = tx.ExecContext(ctx,
		`INSERT INTO native_usage_sources
		   (source, state, last_refresh, warnings, files_done, files_total, updated_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT (source) DO UPDATE SET
		   state = excluded.state, last_refresh = excluded.last_refresh,
		   warnings = excluded.warnings, files_done = excluded.files_done,
		   files_total = excluded.files_total, updated_at = excluded.updated_at`,
		status.Source, status.State, nullableInt64(status.LastRefresh), string(encoded), filesDone, filesTotal, now)
	return err
}

type launchRecord struct {
	worktree     string
	runtimeModel string
	model        string
	seconds      int64
}

// AttributeOpenCodeModels rewrites alias-labelled OpenCode rows from the latest
// launch at or before their timestamp.
func AttributeOpenCodeModels(ctx context.Context, writer *DbWriter) (int64, error) {
	var changed int64
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		launches := map[string][]launchRecord{}
		rows, err := tx.QueryContext(ctx, "SELECT payload FROM workflow_events WHERE type = 'builder-launched'")
		if err != nil {
			return err
		}
		for rows.Next() {
			var payload sql.NullString
			if err := rows.Scan(&payload); err != nil {
				_ = rows.Close()
				return err
			}
			if !payload.Valid {
				continue
			}
			var raw map[string]any
			if json.Unmarshal([]byte(payload.String), &raw) != nil {
				continue
			}
			worktree, _ := raw["worktree"].(string)
			runtimeModel, _ := raw["runtime_model"].(string)
			model, _ := raw["model"].(string)
			launchedAt, _ := raw["launched_at"].(string)
			if worktree == "" || runtimeModel == "" || model == "" || launchedAt == "" {
				continue
			}
			parsed, err := time.Parse(time.RFC3339Nano, launchedAt)
			if err != nil {
				continue
			}
			key := worktree + "\x00" + runtimeModel
			launches[key] = append(launches[key], launchRecord{
				worktree: worktree, runtimeModel: runtimeModel, model: model, seconds: parsed.Unix(),
			})
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		_ = rows.Close()
		for key := range launches {
			list := launches[key]
			sort.SliceStable(list, func(i, j int) bool { return list[i].seconds < list[j].seconds })
			launches[key] = list
		}
		type itemRow struct {
			itemID   string
			ts       int64
			cwd      string
			rawModel string
			model    sql.NullString
		}
		candidates := []itemRow{}
		rows, err = tx.QueryContext(ctx,
			`SELECT item_id, ts, cwd, raw_model, model FROM native_usage_items
			  WHERE harness = 'opencode' AND cwd IS NOT NULL AND raw_model LIKE '%/jaxflow-builder-%'`)
		if err != nil {
			return err
		}
		for rows.Next() {
			var row itemRow
			if err := rows.Scan(&row.itemID, &row.ts, &row.cwd, &row.rawModel, &row.model); err != nil {
				_ = rows.Close()
				return err
			}
			candidates = append(candidates, row)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		_ = rows.Close()
		for _, row := range candidates {
			list, ok := launches[row.cwd+"\x00"+row.rawModel]
			if !ok {
				continue
			}
			next := row.rawModel
			for _, launch := range list {
				if launch.seconds <= row.ts {
					next = launch.model
				} else {
					break
				}
			}
			if row.model.Valid && next == row.model.String {
				continue
			}
			if _, err := tx.ExecContext(ctx,
				"UPDATE native_usage_items SET model = ? WHERE harness = 'opencode' AND item_id = ?", next, row.itemID); err != nil {
				return err
			}
			changed++
		}
		return nil
	})
	return changed, err
}

// LookupWorkflowEventProjectBySession names the project with the most events
// for a harness session.
func LookupWorkflowEventProjectBySession(ctx context.Context, reader *DbReader, sessionID string) (*string, error) {
	var project *string
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var value string
		var count int64
		err := conn.QueryRowContext(ctx,
			`SELECT project, COUNT(*) AS n FROM workflow_events
			  WHERE harness_session = ? AND project <> ''
			  GROUP BY project ORDER BY n DESC, project ASC LIMIT 1`, sessionID).Scan(&value, &count)
		if err == sql.ErrNoRows {
			return nil
		}
		if err != nil {
			return err
		}
		project = &value
		return nil
	})
	return project, err
}

// ListUnresolvedUsageProjectGroups lists items whose project is still NULL.
func ListUnresolvedUsageProjectGroups(ctx context.Context, reader *DbReader) ([]UnresolvedGroup, error) {
	out := []UnresolvedGroup{}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			`SELECT harness, session_id, parent_id, cwd FROM native_usage_items
			  WHERE project IS NULL
			  GROUP BY harness, session_id, parent_id, cwd`)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var group UnresolvedGroup
			var parentID, cwd sql.NullString
			if err := rows.Scan(&group.Harness, &group.SessionID, &parentID, &cwd); err != nil {
				return err
			}
			group.ParentID = stringPtr(parentID)
			group.Cwd = stringPtr(cwd)
			out = append(out, group)
		}
		return rows.Err()
	})
	return out, err
}

type UnresolvedGroup struct {
	Harness   string
	SessionID string
	ParentID  *string
	Cwd       *string
}

// UpdateUsageProjectGroup sets the project for one unresolved group.
func UpdateUsageProjectGroup(ctx context.Context, writer *DbWriter, group UnresolvedGroup, project string) (int64, error) {
	var changed int64
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		result, err := tx.ExecContext(ctx,
			`UPDATE native_usage_items SET project = ?
			  WHERE harness = ? AND session_id = ? AND project IS NULL
			    AND cwd IS ? AND parent_id IS ?`,
			project, group.Harness, group.SessionID, nullableString(group.Cwd), nullableString(group.ParentID))
		if err != nil {
			return err
		}
		changed, err = result.RowsAffected()
		return err
	})
	return changed, err
}

// ResolveCodexModel backfills a Codex item from its persisted turn context.
func ResolveCodexModel(ctx context.Context, writer *DbWriter, item NativeUsageItem) (NativeUsageItem, error) {
	resolved := item
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		resolved, err = resolveCodexModelTx(ctx, tx, item)
		return err
	})
	return resolved, err
}
