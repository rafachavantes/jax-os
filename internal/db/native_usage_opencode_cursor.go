package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"math/big"
	"regexp"
)

// OpenCodeTableCursor is one projection cursor; values are canonical decimals.
type OpenCodeTableCursor struct {
	After   *string `json:"after"`
	Ceiling *string `json:"ceiling"`
	Done    bool    `json:"done"`
}

// OpenCodeNativeCursor mirrors the public OpenCode cursor structure.
type OpenCodeNativeCursor struct {
	V  int                 `json:"v"`
	V1 OpenCodeTableCursor `json:"v1"`
	V2 OpenCodeTableCursor `json:"v2"`
}

// OpenCodeCursorState adds the private completion marker.
type OpenCodeCursorState struct {
	V        int                 `json:"v"`
	Complete bool                `json:"complete"`
	V1       OpenCodeTableCursor `json:"v1"`
	V2       OpenCodeTableCursor `json:"v2"`
}

var rowIDPattern = regexp.MustCompile(`^-?\d{1,20}$`)

// CanonicalRowID validates a canonical signed 64-bit decimal string.
func CanonicalRowID(value string) *string {
	if !rowIDPattern.MatchString(value) {
		return nil
	}
	numeric, ok := new(big.Int).SetString(value, 10)
	if !ok {
		return nil
	}
	if numeric.Cmp(big.NewInt(-9223372036854775808)) < 0 || numeric.Cmp(big.NewInt(9223372036854775807)) > 0 {
		return nil
	}
	if numeric.String() != value {
		return nil
	}
	return &value
}

func freshOpenCodeCursor() OpenCodeCursorState {
	return OpenCodeCursorState{V: 1}
}

func sanitizeCursor(raw any) *OpenCodeTableCursor {
	object, ok := raw.(map[string]any)
	if !ok {
		return nil
	}
	var after *string
	if value, exists := object["after"]; exists && value != nil {
		text, ok := value.(string)
		if !ok {
			return nil
		}
		after = CanonicalRowID(text)
		if after == nil {
			return nil
		}
	}
	var ceiling *string
	if value, exists := object["ceiling"]; exists && value != nil {
		text, ok := value.(string)
		if !ok {
			return nil
		}
		ceiling = CanonicalRowID(text)
		if ceiling == nil {
			return nil
		}
	}
	if after != nil && ceiling != nil {
		a, _ := new(big.Int).SetString(*after, 10)
		b, _ := new(big.Int).SetString(*ceiling, 10)
		if a.Cmp(b) > 0 {
			return nil
		}
	}
	done, _ := object["done"].(bool)
	return &OpenCodeTableCursor{After: after, Ceiling: ceiling, Done: done}
}

func parseCursorState(raw []byte) OpenCodeCursorState {
	out := freshOpenCodeCursor()
	var state map[string]any
	if json.Unmarshal(raw, &state) != nil {
		return out
	}
	if v, ok := state["v"].(float64); !ok || v != 1 {
		return out
	}
	out.Complete, _ = state["complete"].(bool)
	if parsed := sanitizeCursor(state["v1"]); parsed != nil {
		out.V1 = *parsed
	}
	if parsed := sanitizeCursor(state["v2"]); parsed != nil {
		out.V2 = *parsed
	}
	return out
}

// GetOpenCodeCursor reads the persisted OpenCode cursor, failing closed.
func GetOpenCodeCursor(ctx context.Context, reader *DbReader) (OpenCodeCursorState, error) {
	cursor := freshOpenCodeCursor()
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var progress sql.NullString
		err := conn.QueryRowContext(ctx,
			"SELECT COALESCE(progress, '') FROM native_usage_sources WHERE source = 'opencode'").Scan(&progress)
		if err == sql.ErrNoRows {
			return nil
		}
		if err != nil {
			return err
		}
		if !progress.Valid || progress.String == "" {
			return nil
		}
		cursor = parseCursorState([]byte(progress.String))
		return nil
	})
	return cursor, err
}

func setOpenCodeCursorTx(ctx context.Context, tx *Tx, state OpenCodeCursorState, now int64) error {
	encoded, err := json.Marshal(state)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx,
		`INSERT INTO native_usage_sources (source, state, last_refresh, warnings, files_done, files_total, progress, updated_at)
		 VALUES ('opencode', 'indexing', NULL, '[]', 0, 0, ?, ?)
		 ON CONFLICT (source) DO UPDATE SET progress = excluded.progress, updated_at = excluded.updated_at`,
		string(encoded), now)
	return err
}

// PersistOpenCodeBatch stores one bounded page of rows and its cursor atomically.
func PersistOpenCodeBatch(ctx context.Context, writer *DbWriter, items []NativeUsageItem, state OpenCodeCursorState, now int64) (FileBatchResult, error) {
	result := FileBatchResult{}
	cutoffDay := dayOf(now - 90*86400)
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		for _, item := range items {
			if item.Day < cutoffDay {
				result.Rejected++
				continue
			}
			status, itemDay, err := upsertNativeUsageItemTx(ctx, tx, item)
			if err != nil {
				return err
			}
			result.MinDay = earlierDay(result.MinDay, itemDay)
			if status == "inserted" {
				result.Inserted++
			} else {
				result.Updated++
			}
		}
		return setOpenCodeCursorTx(ctx, tx, state, now)
	})
	return result, err
}
