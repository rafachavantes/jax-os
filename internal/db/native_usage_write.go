package db

import (
	"context"
	"database/sql"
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
