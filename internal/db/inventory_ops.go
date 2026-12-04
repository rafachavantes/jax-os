package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"strings"
)

// InventoryKind is the audit kind for inventory operations.
const InventoryKind = "inventory-action"

// ProvenanceCap bounds restoration provenance.
const ProvenanceCap = 32 * 1024

// UnresolvedStages are the stages that still need settlement.
var UnresolvedStages = []string{"pending", "unconfirmed", "activation-pending", "audit-pending", "conflict"}

// InventoryOperationView is the wire view of one operation row.
type InventoryOperationView struct {
	OperationID string  `json:"operationId"`
	ItemID      string  `json:"itemId"`
	Change      string  `json:"change"`
	OK          *bool   `json:"ok"`
	Outcome     *string `json:"outcome"`
	Error       *string `json:"error"`
	Stage       string  `json:"stage"`
	Effect      *string `json:"effect"`
	Executor    *string `json:"executor"`
}

// InventoryRevisionPair is the settings/sources revision pair.
type InventoryRevisionPair struct {
	Settings string            `json:"settings"`
	Sources  map[string]string `json:"sources"`
}

// PrepareInventoryOpInput carries the checked pre-effect facts.
type PrepareInventoryOpInput struct {
	ReservationID     string
	OperationID       string
	ItemID            string
	Change            string
	BeforeDigest      string
	CandidateDigest   *string
	Provenance        any
	SettingsExpected  *InventoryRevisionPair
	SettingsCandidate *InventoryRevisionPair
	Executor          *string
	Selector          *string
	Target            *string
}

type inventoryRawRow struct {
	id      int64
	ok      sql.NullInt64
	errMsg  sql.NullString
	payload string
}

func parseInventoryPayload(raw string) map[string]any {
	var value any
	if err := json.Unmarshal([]byte(raw), &value); err != nil {
		return map[string]any{}
	}
	obj, ok := value.(map[string]any)
	if !ok {
		return map[string]any{}
	}
	return obj
}

func inventoryView(row inventoryRawRow, operationID string) InventoryOperationView {
	payload := parseInventoryPayload(row.payload)
	view := InventoryOperationView{OperationID: operationID}
	if text, ok := payload["itemId"].(string); ok {
		view.ItemID = text
	}
	if text, ok := payload["change"].(string); ok {
		view.Change = text
	}
	if row.ok.Valid {
		value := row.ok.Int64 == 1
		view.OK = &value
	}
	if text, ok := payload["outcome"].(string); ok {
		view.Outcome = &text
	}
	if row.errMsg.Valid {
		value := row.errMsg.String
		view.Error = &value
	}
	if text, ok := payload["stage"].(string); ok && text != "" {
		view.Stage = text
	} else if row.ok.Valid {
		view.Stage = "settled"
	} else {
		view.Stage = "pending"
	}
	if text, ok := payload["effect"].(string); ok {
		view.Effect = &text
	}
	if text, ok := payload["executor"].(string); ok {
		view.Executor = &text
	}
	return view
}

func scanInventoryRow(scan func(dest ...any) error) (inventoryRawRow, error) {
	var row inventoryRawRow
	err := scan(&row.id, &row.ok, &row.errMsg, &row.payload)
	return row, err
}

func findInventoryRowBy(ctx context.Context, queryer interface {
	QueryRowContext(context.Context, string, ...any) *sql.Row
}, column, value string) (inventoryRawRow, bool, error) {
	row, err := scanInventoryRow(queryer.QueryRowContext(ctx,
		`SELECT id, ok, error, payload FROM mutations
		 WHERE kind = ? AND json_valid(payload) AND json_extract(payload, '$.`+column+`') = ?
		 ORDER BY id DESC LIMIT 1`, InventoryKind, value).Scan)
	if errors.Is(err, sql.ErrNoRows) {
		return inventoryRawRow{}, false, nil
	}
	if err != nil {
		return inventoryRawRow{}, false, err
	}
	return row, true, nil
}

// ReadInventoryOperation returns one operation view.
func ReadInventoryOperation(ctx context.Context, reader *DbReader, operationID string) (*InventoryOperationView, error) {
	var row inventoryRawRow
	found := false
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var err error
		row, found, err = findInventoryRowBy(ctx, conn, "operationId", operationID)
		return err
	})
	if err != nil || !found {
		return nil, err
	}
	view := inventoryView(row, operationID)
	return &view, nil
}

// ReadInventoryOperationPayload returns one operation payload.
func ReadInventoryOperationPayload(ctx context.Context, reader *DbReader, operationID string) (map[string]any, error) {
	var payload map[string]any
	found := false
	err := reader.query(ctx, func(conn *sql.Conn) error {
		row, ok, err := findInventoryRowBy(ctx, conn, "operationId", operationID)
		if err != nil || !ok {
			return err
		}
		found = true
		payload = parseInventoryPayload(row.payload)
		return nil
	})
	if err != nil || !found {
		return nil, err
	}
	return payload, nil
}

func boundedProvenance(provenance any) (any, error) {
	if provenance == nil {
		return nil, nil
	}
	encoded, err := json.Marshal(provenance)
	if err != nil || len(encoded) > ProvenanceCap {
		return nil, &MutationRejectedError{Message: "invalid provenance", Status: 200}
	}
	var out any
	if err := json.Unmarshal(encoded, &out); err != nil {
		return nil, &MutationRejectedError{Message: "invalid provenance", Status: 200}
	}
	return out, nil
}

func updateInventoryPayload(ctx context.Context, tx *Tx, id int64, payload map[string]any) error {
	encoded, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, "UPDATE mutations SET payload = ? WHERE id = ?", string(encoded), id)
	return err
}

// PrepareInventoryOperation verifies the reservation and attaches the checked
// facts in one transaction before any native effect.
func PrepareInventoryOperation(ctx context.Context, writer *DbWriter, input PrepareInventoryOpInput) error {
	bounded, err := boundedProvenance(input.Provenance)
	if err != nil {
		return err
	}
	return writer.WriteTx(ctx, func(tx *Tx) error {
		row, found, err := findInventoryRowBy(ctx, tx, "reservationId", input.ReservationID)
		if err != nil {
			return err
		}
		if !found {
			return &MutationRejectedError{Message: "inventory reservation missing", Status: 200}
		}
		payload := parseInventoryPayload(row.payload)
		if existing, ok := payload["operationId"].(string); ok && existing != input.OperationID {
			return &MutationRejectedError{Message: "inventory reservation mismatch", Status: 409}
		}
		if row.ok.Valid {
			return &MutationRejectedError{Message: "inventory operation already settled", Status: 409}
		}
		if prepared, _ := payload["prepared"].(bool); prepared {
			return &MutationRejectedError{Message: "inventory operation already prepared", Status: 409}
		}
		var duplicateID int64
		err = tx.QueryRowContext(ctx,
			`SELECT id FROM mutations WHERE kind = ? AND id <> ? AND json_valid(payload)
			 AND json_extract(payload, '$.operationId') = ? LIMIT 1`,
			InventoryKind, row.id, input.OperationID).Scan(&duplicateID)
		if err == nil {
			return &MutationRejectedError{Message: "inventory operation already exists", Status: 409}
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		placeholders := make([]string, len(UnresolvedStages))
		args := []any{InventoryKind, row.id, input.ItemID}
		for i, stage := range UnresolvedStages {
			placeholders[i] = "?"
			args = append(args, stage)
		}
		var otherID int64
		err = tx.QueryRowContext(ctx,
			`SELECT id FROM mutations WHERE kind = ? AND id <> ? AND json_valid(payload)
			 AND json_extract(payload, '$.itemId') = ?
			 AND (ok IS NULL OR COALESCE(json_extract(payload, '$.stage'), '') IN (`+strings.Join(placeholders, ", ")+`))
			 LIMIT 1`, args...).Scan(&otherID)
		if err == nil {
			return &MutationRejectedError{Message: "inventory operation already pending for item", Status: 409}
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		payload["prepared"] = true
		payload["itemId"] = input.ItemID
		payload["change"] = input.Change
		payload["expectedRevision"] = input.BeforeDigest
		payload["beforeDigest"] = input.BeforeDigest
		if input.CandidateDigest != nil {
			payload["candidateDigest"] = *input.CandidateDigest
		} else {
			payload["candidateDigest"] = nil
		}
		payload["provenance"] = bounded
		payload["settingsExpected"] = input.SettingsExpected
		payload["settingsCandidate"] = input.SettingsCandidate
		payload["executor"] = input.Executor
		payload["selector"] = input.Selector
		payload["target"] = input.Target
		return updateInventoryPayload(ctx, tx, row.id, payload)
	})
}

// RecordInventoryStage persists the post-effect stage/effect.
func RecordInventoryStage(ctx context.Context, writer *DbWriter, operationID, stage string, extra map[string]any) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		row, found, err := findInventoryRowBy(ctx, tx, "operationId", operationID)
		if err != nil || !found {
			return err
		}
		payload := parseInventoryPayload(row.payload)
		for key, value := range extra {
			payload[key] = value
		}
		payload["stage"] = stage
		return updateInventoryPayload(ctx, tx, row.id, payload)
	})
}

// AttachInventoryProvenance attaches bounded provenance after the effect.
func AttachInventoryProvenance(ctx context.Context, writer *DbWriter, operationID string, provenance any) error {
	bounded, err := boundedProvenance(provenance)
	if err != nil || bounded == nil {
		return err
	}
	return writer.WriteTx(ctx, func(tx *Tx) error {
		row, found, err := findInventoryRowBy(ctx, tx, "operationId", operationID)
		if err != nil || !found {
			return err
		}
		payload := parseInventoryPayload(row.payload)
		payload["provenance"] = bounded
		return updateInventoryPayload(ctx, tx, row.id, payload)
	})
}

// FinalizeInventoryOperation settles one operation after a confirmed readback.
func FinalizeInventoryOperation(ctx context.Context, writer *DbWriter, operationID string, ok bool, outcome string, errMsg *string, extra map[string]any) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		row, found, err := findInventoryRowBy(ctx, tx, "operationId", operationID)
		if err != nil {
			return err
		}
		if !found {
			return &MutationRejectedError{Message: "inventory operation unknown", Status: 404}
		}
		payload := parseInventoryPayload(row.payload)
		if settled, _ := payload["settled"].(bool); settled {
			return nil
		}
		for key, value := range extra {
			payload[key] = value
		}
		payload["ok"] = ok
		if errMsg != nil {
			payload["error"] = *errMsg
		} else {
			payload["error"] = nil
		}
		payload["outcome"] = outcome
		final := true
		if stage, ok := extra["stage"].(string); ok {
			for _, unresolved := range UnresolvedStages {
				if stage == unresolved {
					final = false
				}
			}
		}
		if final {
			payload["settled"] = true
		}
		encoded, marshalErr := json.Marshal(payload)
		if marshalErr != nil {
			return marshalErr
		}
		var errValue any
		if errMsg != nil {
			errValue = *errMsg
		}
		_, err = tx.ExecContext(ctx, "UPDATE mutations SET ok = ?, error = ?, payload = ? WHERE id = ?",
			boolToInt(ok), errValue, string(encoded), row.id)
		return err
	})
}

// FindRestorationProvenance returns the latest settled managed-disable
// provenance for an item.
func FindRestorationProvenance(ctx context.Context, reader *DbReader, itemID string) (any, error) {
	var provenance any
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var payload string
		err := conn.QueryRowContext(ctx,
			`SELECT payload FROM mutations WHERE kind = ? AND ok = 1 AND json_valid(payload)
			 AND json_extract(payload, '$.itemId') = ?
			 AND json_extract(payload, '$.change') = 'disable'
			 AND json_extract(payload, '$.provenance') IS NOT NULL
			 ORDER BY id DESC LIMIT 1`, InventoryKind, itemID).Scan(&payload)
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		provenance = parseInventoryPayload(payload)["provenance"]
		return nil
	})
	return provenance, err
}

// ListUnresolvedInventoryOperations returns every operation still relevant to
// a human.
func ListUnresolvedInventoryOperations(ctx context.Context, reader *DbReader) ([]InventoryOperationView, error) {
	out := []InventoryOperationView{}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		placeholders := make([]string, len(UnresolvedStages))
		args := []any{InventoryKind}
		for i, stage := range UnresolvedStages {
			placeholders[i] = "?"
			args = append(args, stage)
		}
		rows, err := conn.QueryContext(ctx,
			`SELECT id, ok, error, payload FROM mutations WHERE kind = ? AND json_valid(payload)
			 AND json_extract(payload, '$.operationId') IS NOT NULL
			 AND (ok IS NULL OR COALESCE(json_extract(payload, '$.stage'), '') IN (`+strings.Join(placeholders, ", ")+`))
			 ORDER BY id DESC`, args...)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			row, err := scanInventoryRow(rows.Scan)
			if err != nil {
				return err
			}
			payload := parseInventoryPayload(row.payload)
			operationID, _ := payload["operationId"].(string)
			out = append(out, inventoryView(row, operationID))
		}
		return rows.Err()
	})
	return out, err
}
