package db

import (
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	mutationCursorRawCap = 1024
	mutationCursorTsCap  = 256
)

type MutationEntry map[string]any

type MutationRow struct {
	ID      int64   `json:"id"`
	Ts      string  `json:"ts"`
	Kind    string  `json:"kind"`
	OK      *bool   `json:"ok"`
	Error   *string `json:"error"`
	Payload any     `json:"payload"`
}

type MutationCursor struct {
	Ts string
	ID int64
}

type MutationQuery struct {
	Kind   string
	From   string
	To     string
	Limit  int
	Cursor *MutationCursor
}

type MutationPage struct {
	Rows       []MutationRow `json:"rows"`
	Kinds      []string      `json:"kinds"`
	Total      int           `json:"total"`
	NextCursor *string       `json:"nextCursor"`
}

// FormatTS renders UTC RFC3339 with millisecond precision, matching JS
// Date.prototype.toISOString().
func FormatTS(t time.Time) string {
	return t.UTC().Format("2006-01-02T15:04:05.000Z")
}

func EncodeMutationCursor(ts string, id int64) string {
	payload, _ := json.Marshal([]any{ts, id})
	return base64.RawURLEncoding.EncodeToString(payload)
}

func DecodeMutationCursor(raw string) (*MutationCursor, bool) {
	if len(raw) > mutationCursorRawCap {
		return nil, false
	}
	decoded, err := base64.RawURLEncoding.DecodeString(raw)
	if err != nil || len(decoded) == 0 {
		return nil, false
	}
	if base64.RawURLEncoding.EncodeToString(decoded) != raw {
		return nil, false
	}
	var parsed []any
	if err := json.Unmarshal(decoded, &parsed); err != nil || len(parsed) != 2 {
		return nil, false
	}
	ts, ok := parsed[0].(string)
	if !ok || ts == "" || len(ts) > mutationCursorTsCap {
		return nil, false
	}
	if hasControlChars(ts) {
		return nil, false
	}
	num, ok := parsed[1].(float64)
	if !ok || math.Trunc(num) != num || num <= 0 || num > 1<<53-1 {
		return nil, false
	}
	return &MutationCursor{Ts: ts, ID: int64(num)}, true
}

func hasControlChars(s string) bool {
	for _, r := range s {
		if r <= 0x1f || r == 0x7f {
			return true
		}
	}
	return false
}

type extractedMutation struct {
	Ts      string
	Kind    string
	OK      *int64
	Error   *string
	Payload string
}

func extractMutation(entry MutationEntry, now time.Time) (extractedMutation, error) {
	ts, _ := entry["ts"].(string)
	if ts == "" {
		ts = FormatTS(now)
	}
	kind, _ := entry["kind"].(string)
	if kind == "" {
		kind = "unknown"
	}
	var ok *int64
	if b, isBool := entry["ok"].(bool); isBool {
		v := int64(0)
		if b {
			v = 1
		}
		ok = &v
	}
	var errMsg *string
	if s, isString := entry["error"].(string); isString {
		errMsg = &s
	}
	payload, err := json.Marshal(entry)
	if err != nil {
		return extractedMutation{}, err
	}
	return extractedMutation{Ts: ts, Kind: kind, OK: ok, Error: errMsg, Payload: string(payload)}, nil
}

func insertMutationTx(ctx context.Context, tx *Tx, entry MutationEntry, now time.Time) (int64, error) {
	m, err := extractMutation(entry, now)
	if err != nil {
		return 0, err
	}
	result, err := tx.ExecContext(ctx,
		"INSERT INTO mutations (ts, kind, ok, error, payload) VALUES (?, ?, ?, ?, ?)",
		m.Ts, m.Kind, m.OK, m.Error, m.Payload)
	if err != nil {
		return 0, err
	}
	return result.LastInsertId()
}

// InsertMutation runs the audit insert in its own BEGIN IMMEDIATE transaction.
func InsertMutation(ctx context.Context, writer *DbWriter, entry MutationEntry, now time.Time) (int64, error) {
	var id int64
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		id, err = insertMutationTx(ctx, tx, entry, now)
		return err
	})
	return id, err
}

func finishMutationTx(ctx context.Context, tx *Tx, id int64, ok bool, errMsg *string, outcome string, details map[string]any) error {
	var payload string
	err := tx.QueryRowContext(ctx, "SELECT payload FROM mutations WHERE id = ?", id).Scan(&payload)
	if errors.Is(err, sql.ErrNoRows) {
		return ErrNotFound
	}
	if err != nil {
		return err
	}
	base := map[string]any{}
	if parsed := safeParse(payload); parsed != nil {
		if obj, isObj := parsed.(map[string]any); isObj {
			base = obj
		}
	}
	for k, v := range details {
		base[k] = v
	}
	base["ok"] = ok
	base["error"] = nil
	if errMsg != nil {
		base["error"] = *errMsg
	}
	base["outcome"] = outcome
	merged, err := json.Marshal(base)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, "UPDATE mutations SET ok = ?, error = ?, payload = ? WHERE id = ?",
		boolToInt(ok), errMsg, string(merged), id)
	return err
}

// FinishMutation finalizes an existing audit row in its own transaction.
func FinishMutation(ctx context.Context, writer *DbWriter, id int64, ok bool, errMsg *string, outcome string, details map[string]any) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		return finishMutationTx(ctx, tx, id, ok, errMsg, outcome, details)
	})
}

func boolToInt(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func safeParse(raw string) any {
	var v any
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		return raw
	}
	return v
}

type rawMutationRow struct {
	id      int64
	ts      string
	kind    string
	ok      sql.NullInt64
	errMsg  sql.NullString
	payload string
}

func (r rawMutationRow) mapped() MutationRow {
	var ok *bool
	if r.ok.Valid {
		v := r.ok.Int64 == 1
		ok = &v
	}
	var errMsg *string
	if r.errMsg.Valid {
		v := r.errMsg.String
		errMsg = &v
	}
	return MutationRow{ID: r.id, Ts: r.ts, Kind: r.kind, OK: ok, Error: errMsg, Payload: safeParse(r.payload)}
}

func QueryMutations(ctx context.Context, reader *DbReader, q MutationQuery) (MutationPage, error) {
	filter := make([]string, 0, 3)
	filterArgs := make([]any, 0, 3)
	if q.Kind != "" {
		filter = append(filter, "kind = ?")
		filterArgs = append(filterArgs, q.Kind)
	}
	if q.From != "" {
		filter = append(filter, "ts >= ?")
		filterArgs = append(filterArgs, q.From)
	}
	if q.To != "" {
		filter = append(filter, "ts <= ?")
		filterArgs = append(filterArgs, q.To)
	}
	page := append([]string{}, filter...)
	pageArgs := append([]any{}, filterArgs...)
	if q.Cursor != nil {
		page = append(page, "(ts < ? OR (ts = ? AND id < ?))")
		pageArgs = append(pageArgs, q.Cursor.Ts, q.Cursor.Ts, q.Cursor.ID)
	}
	pageWhere := ""
	if len(page) > 0 {
		pageWhere = " WHERE " + strings.Join(page, " AND ")
	}
	filterWhere := ""
	if len(filter) > 0 {
		filterWhere = " WHERE " + strings.Join(filter, " AND ")
	}

	pageOut := MutationPage{Rows: []MutationRow{}, Kinds: []string{}}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			"SELECT id, ts, kind, ok, error, payload FROM mutations"+pageWhere+" ORDER BY ts DESC, id DESC LIMIT ?",
			append(pageArgs, q.Limit+1)...)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		raw := make([]rawMutationRow, 0, q.Limit+1)
		for rows.Next() {
			var r rawMutationRow
			if err := rows.Scan(&r.id, &r.ts, &r.kind, &r.ok, &r.errMsg, &r.payload); err != nil {
				return err
			}
			raw = append(raw, r)
		}
		if err := rows.Err(); err != nil {
			return err
		}
		hasMore := len(raw) > q.Limit
		if hasMore {
			raw = raw[:q.Limit]
		}
		for _, r := range raw {
			pageOut.Rows = append(pageOut.Rows, r.mapped())
		}
		if hasMore && len(raw) > 0 {
			last := raw[len(raw)-1]
			cursor := EncodeMutationCursor(last.ts, last.id)
			pageOut.NextCursor = &cursor
		}
		if err := conn.QueryRowContext(ctx, "SELECT COUNT(*) FROM mutations"+filterWhere, filterArgs...).Scan(&pageOut.Total); err != nil {
			return err
		}
		kindRows, err := conn.QueryContext(ctx, "SELECT DISTINCT kind FROM mutations ORDER BY kind")
		if err != nil {
			return err
		}
		defer func() { _ = kindRows.Close() }()
		for kindRows.Next() {
			var k string
			if err := kindRows.Scan(&k); err != nil {
				return err
			}
			pageOut.Kinds = append(pageOut.Kinds, k)
		}
		return kindRows.Err()
	})
	return pageOut, err
}

// MutationRejectedError signals a deliberate refusal (effect not applied).
type MutationRejectedError struct {
	Message string
	Status  int
}

func (e *MutationRejectedError) Error() string { return e.Message }

type RunMutationOutcome[T any] struct {
	OK     bool                     `json:"ok"`
	Value  T                        `json:"value,omitempty"`
	Code   core.MutationFailureCode `json:"code,omitempty"`
	Effect core.MutationEffect      `json:"effect,omitempty"`
	Audit  core.MutationAuditState  `json:"audit,omitempty"`
	Error  string                   `json:"error,omitempty"`
	Status int                      `json:"status,omitempty"`
}

// RunMutation mirrors src/server/mutations.ts: insert pending audit row,
// run the effect outside any transaction, then finalize the audit row.
func RunMutation[T any](
	ctx context.Context,
	writer *DbWriter,
	entry MutationEntry,
	effect func() (T, error),
	details func(T) map[string]any,
	failureDetails func() map[string]any,
	now time.Time,
) RunMutationOutcome[T] {
	pending := make(MutationEntry, len(entry)+1)
	for k, v := range entry {
		pending[k] = v
	}
	delete(pending, "ok")
	delete(pending, "error")
	pending["outcome"] = "pending"

	id, err := InsertMutation(ctx, writer, pending, now)
	if err != nil {
		return RunMutationOutcome[T]{
			Code:   core.MutationFailureAuditUnavailable,
			Effect: core.MutationEffectNotApplied,
			Audit:  core.MutationAuditUnavailable,
			Error:  "audit unavailable; action not performed",
		}
	}

	value, effectErr := effect()
	if effectErr != nil {
		var rejected *MutationRejectedError
		isRejected := errors.As(effectErr, &rejected)
		errorMsg := "action outcome unconfirmed; check current state before retrying"
		certainty := core.MutationEffectUnconfirmed
		outcome := "abandoned"
		status := 0
		if isRejected {
			errorMsg = rejected.Message
			certainty = core.MutationEffectNotApplied
			outcome = "failed"
			status = rejected.Status
		}
		var detailsMap map[string]any
		if failureDetails != nil {
			detailsMap = failureDetails()
		}
		if finishErr := FinishMutation(ctx, writer, id, false, &errorMsg, outcome, detailsMap); finishErr != nil {
			msg := "action outcome unconfirmed; audit recording failed"
			if isRejected {
				msg = "action rejected; audit recording failed"
			}
			return RunMutationOutcome[T]{
				Value:  value,
				Code:   core.MutationFailureAuditFinalizationFail,
				Effect: certainty,
				Audit:  core.MutationAuditPending,
				Error:  msg,
				Status: status,
			}
		}
		code := core.MutationFailureUnconfirmed
		if isRejected {
			code = core.MutationFailureRejected
		}
		return RunMutationOutcome[T]{
			Value:  value,
			Code:   code,
			Effect: certainty,
			Audit:  core.MutationAuditRecorded,
			Error:  errorMsg,
			Status: status,
		}
	}

	var detailsMap map[string]any
	if details != nil {
		detailsMap = details(value)
	}
	if finishErr := FinishMutation(ctx, writer, id, true, nil, "done", detailsMap); finishErr != nil {
		return RunMutationOutcome[T]{
			Value:  value,
			Code:   core.MutationFailureAuditFinalizationFail,
			Effect: core.MutationEffectApplied,
			Audit:  core.MutationAuditPending,
			Error:  "action applied but audit recording failed; check current state before retrying",
		}
	}
	return RunMutationOutcome[T]{OK: true, Value: value}
}
