package db

import (
	"database/sql"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func openMemory(t *testing.T) *DbHandle {
	t.Helper()
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatalf("OpenInMemory: %v", err)
	}
	t.Cleanup(func() { _ = h.Close() })
	return h
}

func TestInsertMutation(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	id, err := InsertMutation(testCtx(), h.Writer(), MutationEntry{
		"kind": "take-control", "ok": true, "error": "boom", "foo": "bar",
	}, now)
	if err != nil {
		t.Fatal(err)
	}
	if id <= 0 {
		t.Fatalf("id = %d", id)
	}
	var ts, kind, payload string
	var ok sql.NullInt64
	var errMsg sql.NullString
	err = h.Writer().probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(),
			"SELECT ts, kind, ok, error, payload FROM mutations WHERE id = ?", id).
			Scan(&ts, &kind, &ok, &errMsg, &payload)
	})
	if err != nil {
		t.Fatal(err)
	}
	if ts != "2026-12-03T10:00:00.000Z" || kind != "take-control" || !ok.Valid || ok.Int64 != 1 || errMsg.String != "boom" {
		t.Fatalf("row = %q %q %+v %+v", ts, kind, ok, errMsg)
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["foo"] != "bar" || parsed["kind"] != "take-control" {
		t.Fatalf("payload = %s", payload)
	}

	id, err = InsertMutation(testCtx(), h.Writer(), MutationEntry{"foo": 1}, now.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	var defaults struct {
		ts, kind string
		ok       sql.NullInt64
		errMsg   sql.NullString
	}
	err = h.Writer().probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(),
			"SELECT ts, kind, ok, error FROM mutations WHERE id = ?", id).
			Scan(&defaults.ts, &defaults.kind, &defaults.ok, &defaults.errMsg)
	})
	if err != nil {
		t.Fatal(err)
	}
	if defaults.ts != "2026-12-03T10:00:01.000Z" || defaults.kind != "unknown" || defaults.ok.Valid || defaults.errMsg.Valid {
		t.Fatalf("defaults = %+v", defaults)
	}
}

func TestFinishMutation(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	id, err := InsertMutation(testCtx(), h.Writer(), MutationEntry{"kind": "k", "a": 1}, now)
	if err != nil {
		t.Fatal(err)
	}
	if err := FinishMutation(testCtx(), h.Writer(), id, true, nil, "done", map[string]any{"cleanup": true}); err != nil {
		t.Fatal(err)
	}
	var payload string
	err = h.Writer().probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(), "SELECT payload FROM mutations WHERE id = ?", id).Scan(&payload)
	})
	if err != nil {
		t.Fatal(err)
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["ok"] != true || parsed["outcome"] != "done" || parsed["cleanup"] != true || parsed["error"] != nil {
		t.Fatalf("payload = %s", payload)
	}
	if err := FinishMutation(testCtx(), h.Writer(), 9999, true, nil, "done", nil); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing id err = %v", err)
	}
}

func TestMutationCursor(t *testing.T) {
	encoded := EncodeMutationCursor("2026-12-03T10:00:00.000Z", 42)
	cursor, ok := DecodeMutationCursor(encoded)
	if !ok || cursor.Ts != "2026-12-03T10:00:00.000Z" || cursor.ID != 42 {
		t.Fatalf("round-trip = %+v,%v", cursor, ok)
	}
	bad := []string{
		encoded + "=",
		strings.Repeat("a", 1025),
		EncodeMutationCursor("", 1),
		EncodeMutationCursor(strings.Repeat("x", 257), 1),
		EncodeMutationCursor("bad\nvalue", 1),
		EncodeMutationCursor("ok", 0),
		EncodeMutationCursor("ok", -1),
	}
	for _, raw := range bad {
		if c, ok := DecodeMutationCursor(raw); ok {
			t.Fatalf("accepted invalid cursor %q -> %+v", raw, c)
		}
	}
}

func TestQueryMutations(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	for _, entry := range []MutationEntry{
		{"ts": "2026-12-03T09:00:00.000Z", "kind": "a"},
		{"ts": "2026-12-03T10:00:00.000Z", "kind": "b"},
		{"ts": "2026-12-03T11:00:00.000Z", "kind": "a"},
	} {
		if _, err := InsertMutation(testCtx(), h.Writer(), entry, now); err != nil {
			t.Fatal(err)
		}
	}
	execWrite(t, h.Writer(), "INSERT INTO mutations (ts, kind, ok, error, payload) VALUES ('2026-12-03T08:00:00.000Z','corrupt',NULL,NULL,'not-json')")

	first, err := QueryMutations(testCtx(), h.Reader(), MutationQuery{Limit: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(first.Rows) != 2 || first.Rows[0].Ts != "2026-12-03T11:00:00.000Z" || first.Rows[1].Ts != "2026-12-03T10:00:00.000Z" {
		t.Fatalf("first page = %+v", first.Rows)
	}
	if first.NextCursor == nil || first.Total != 4 {
		t.Fatalf("page meta = %+v", first)
	}
	cursor, ok := DecodeMutationCursor(*first.NextCursor)
	if !ok {
		t.Fatal("next cursor invalid")
	}
	second, err := QueryMutations(testCtx(), h.Reader(), MutationQuery{Limit: 2, Cursor: cursor})
	if err != nil {
		t.Fatal(err)
	}
	if len(second.Rows) != 2 || second.Rows[0].Kind != "a" || second.Rows[1].Kind != "corrupt" {
		t.Fatalf("second page = %+v", second.Rows)
	}
	if second.Rows[1].Payload != "not-json" {
		t.Fatalf("corrupt payload = %#v", second.Rows[1].Payload)
	}
	if strings.Join(second.Kinds, ",") != "a,b,corrupt" {
		t.Fatalf("kinds = %v", second.Kinds)
	}

	filtered, err := QueryMutations(testCtx(), h.Reader(), MutationQuery{Kind: "a", From: "2026-12-03T09:00:00.000Z", To: "2026-12-03T11:00:00.000Z", Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if filtered.Total != 2 || len(filtered.Rows) != 2 {
		t.Fatalf("filtered = %+v", filtered)
	}
}

func TestRunMutationHappyPath(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "effect"},
		func() (string, error) { return "value", nil },
		func(v string) map[string]any { return map[string]any{"echo": v} },
		nil, now)
	if !out.OK || out.Value != "value" {
		t.Fatalf("outcome = %+v", out)
	}
	payload := scanWriterOne[string](t, h.Writer(), "SELECT payload FROM mutations WHERE kind = 'effect'")
	var parsed map[string]any
	if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["ok"] != true || parsed["outcome"] != "done" || parsed["echo"] != "value" {
		t.Fatalf("payload = %s", payload)
	}
}

func TestRunMutationRejected(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "rejected"},
		func() (string, error) { return "", &MutationRejectedError{Message: "nope", Status: 409} },
		nil,
		func() map[string]any { return map[string]any{"tail": "child-log"} },
		now)
	if out.Code != core.MutationFailureRejected || out.Effect != core.MutationEffectNotApplied ||
		out.Audit != core.MutationAuditRecorded || out.Status != 409 || out.Error != "nope" {
		t.Fatalf("outcome = %+v", out)
	}
	payload := scanWriterOne[string](t, h.Writer(), "SELECT payload FROM mutations WHERE kind = 'rejected'")
	var parsed map[string]any
	if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["outcome"] != "failed" || parsed["ok"] != false || parsed["tail"] != "child-log" {
		t.Fatalf("payload = %s", payload)
	}
}

func TestRunMutationUnexpectedError(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "unexpected"},
		func() (string, error) { return "", errors.New("boom") },
		nil,
		func() map[string]any { return map[string]any{"tail": "x"} },
		now)
	if out.Code != core.MutationFailureUnconfirmed || out.Effect != core.MutationEffectUnconfirmed ||
		out.Audit != core.MutationAuditRecorded {
		t.Fatalf("outcome = %+v", out)
	}
	payload := scanWriterOne[string](t, h.Writer(), "SELECT payload FROM mutations WHERE kind = 'unexpected'")
	var parsed map[string]any
	if err := json.Unmarshal([]byte(payload), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["outcome"] != "abandoned" || parsed["tail"] != "x" {
		t.Fatalf("payload = %s", payload)
	}
}

func TestRunMutationAuditUnavailable(t *testing.T) {
	h := openMemory(t)
	execWrite(t, h.Writer(), "ALTER TABLE mutations RENAME TO mutations_gone")
	calls := 0
	out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "x"},
		func() (string, error) { calls++; return "v", nil }, nil, nil, time.Now())
	if calls != 0 {
		t.Fatalf("effect ran %d times", calls)
	}
	if out.Code != core.MutationFailureAuditUnavailable || out.Effect != core.MutationEffectNotApplied ||
		out.Audit != core.MutationAuditUnavailable {
		t.Fatalf("outcome = %+v", out)
	}
}

func TestRunMutationFinalizationFailures(t *testing.T) {
	renameMutations := func(h *DbHandle) {
		execWrite(t, h.Writer(), "ALTER TABLE mutations RENAME TO mutations_gone")
	}

	t.Run("success path", func(t *testing.T) {
		h := openMemory(t)
		out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "x"},
			func() (string, error) { renameMutations(h); return "kept", nil }, nil, nil, time.Now())
		if out.Code != core.MutationFailureAuditFinalizationFail || out.Effect != core.MutationEffectApplied ||
			out.Audit != core.MutationAuditPending || out.Value != "kept" {
			t.Fatalf("outcome = %+v", out)
		}
	})

	t.Run("rejected path", func(t *testing.T) {
		h := openMemory(t)
		out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "x"},
			func() (string, error) {
				renameMutations(h)
				return "", &MutationRejectedError{Message: "no", Status: 422}
			}, nil, nil, time.Now())
		if out.Code != core.MutationFailureAuditFinalizationFail || out.Effect != core.MutationEffectNotApplied ||
			out.Audit != core.MutationAuditPending || out.Status != 422 {
			t.Fatalf("outcome = %+v", out)
		}
	})

	t.Run("unexpected path", func(t *testing.T) {
		h := openMemory(t)
		out := RunMutation(testCtx(), h.Writer(), MutationEntry{"kind": "x"},
			func() (string, error) { renameMutations(h); return "", errors.New("boom") },
			nil, nil, time.Now())
		if out.Code != core.MutationFailureAuditFinalizationFail || out.Effect != core.MutationEffectUnconfirmed ||
			out.Audit != core.MutationAuditPending {
			t.Fatalf("outcome = %+v", out)
		}
	})
}
