package db

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func testCtx() context.Context { return context.Background() }

func openTestHandle(t *testing.T) *DbHandle {
	t.Helper()
	h, err := OpenFile(testCtx(), filepath.Join(t.TempDir(), "jaxos.db"))
	if err != nil {
		t.Fatalf("OpenFile: %v", err)
	}
	t.Cleanup(func() { _ = h.Close() })
	return h
}

func scanReaderOne[T any](t *testing.T, r *DbReader, query string, args ...any) T {
	t.Helper()
	var v T
	err := r.query(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(), query, args...).Scan(&v)
	})
	if err != nil {
		t.Fatalf("%s: %v", query, err)
	}
	return v
}

func scanWriterOne[T any](t *testing.T, w *DbWriter, query string, args ...any) T {
	t.Helper()
	var v T
	err := w.probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(), query, args...).Scan(&v)
	})
	if err != nil {
		t.Fatalf("%s: %v", query, err)
	}
	return v
}

func readerStrings(t *testing.T, r *DbReader, query string, args ...any) []string {
	t.Helper()
	var out []string
	err := r.query(testCtx(), func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(testCtx(), query, args...)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var s string
			if err := rows.Scan(&s); err != nil {
				return err
			}
			out = append(out, s)
		}
		return rows.Err()
	})
	if err != nil {
		t.Fatalf("%s: %v", query, err)
	}
	return out
}

func execWrite(t *testing.T, w *DbWriter, stmts ...string) {
	t.Helper()
	err := w.WriteTx(testCtx(), func(tx *Tx) error {
		for _, stmt := range stmts {
			if _, err := tx.ExecContext(testCtx(), stmt); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed: %v", err)
	}
}

func rawWriter(t *testing.T, path string) *DbWriter {
	t.Helper()
	db, err := sql.Open("sqlite", fileDSN(path, "_pragma=busy_timeout(5000)"))
	if err != nil {
		t.Fatal(err)
	}
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)
	t.Cleanup(func() { _ = db.Close() })
	return &DbWriter{db: db}
}

func openV19Writer(t *testing.T) *DbWriter {
	t.Helper()
	w := rawWriter(t, filepath.Join(t.TempDir(), "jaxos.db"))
	if err := migrateUpTo(testCtx(), w, 19); err != nil {
		t.Fatalf("migrateUpTo(19): %v", err)
	}
	return w
}

func readWriterRollupState(t *testing.T, w *DbWriter) rollupState {
	t.Helper()
	var state rollupState
	if err := w.probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(),
			"SELECT full_refresh_day, frozen_through_day, dirty_from_day FROM native_usage_rollup_state WHERE id = 1").
			Scan(&state.fullRefreshDay, &state.frozenThroughDay, &state.dirtyFromDay)
	}); err != nil {
		t.Fatal(err)
	}
	return state
}

func TestMigrationFreshToV20(t *testing.T) {
	h := openTestHandle(t)
	ctx := testCtx()

	version, err := h.Reader().SchemaVersion(ctx)
	if err != nil || version != SchemaVersion {
		t.Fatalf("version = %d, err = %v", version, err)
	}
	if mode := scanReaderOne[string](t, h.Reader(), "PRAGMA journal_mode"); mode != "wal" {
		t.Fatalf("journal_mode = %q", mode)
	}
	if fk := scanReaderOne[int](t, h.Reader(), "PRAGMA foreign_keys"); fk != 0 {
		t.Fatalf("foreign_keys = %d", fk)
	}

	wantTables := []string{
		"cockpit_prefs", "metrics", "metrics_hourly", "missions", "mutations",
		"native_usage_contexts", "native_usage_days", "native_usage_dirs",
		"native_usage_discovery", "native_usage_files", "native_usage_items",
		"native_usage_rollup_state", "native_usage_session_days",
		"native_usage_session_facts", "native_usage_sources", "project_prefs",
		"rule_docs", "workflow_afk", "workflow_answer_claims", "workflow_events",
		"workflow_run_state", "workflow_session_state", "workflow_sessions",
	}
	gotTables := readerStrings(t, h.Reader(), "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
	sort.Strings(gotTables)
	if strings.Join(gotTables, ",") != strings.Join(wantTables, ",") {
		t.Fatalf("tables mismatch:\n got %v\nwant %v", gotTables, wantTables)
	}

	// pane_key is a VIRTUAL generated column (hidden=2).
	foundVirtual := false
	err = h.Reader().query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, "PRAGMA table_xinfo(workflow_events)")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var cid, notNull, pk, hidden int
			var name, typ string
			var dflt sql.NullString
			if err := rows.Scan(&cid, &name, &typ, &notNull, &dflt, &pk, &hidden); err != nil {
				return err
			}
			if name == "pane_key" && hidden == 2 {
				foundVirtual = true
			}
		}
		return rows.Err()
	})
	if err != nil {
		t.Fatal(err)
	}
	if !foundVirtual {
		t.Fatal("pane_key must be a virtual generated column")
	}

	execWrite(t, h.Writer(),
		"INSERT INTO workflow_events (ts, project, type, source, emitter, delivery, pane, tmux_incarnation) VALUES ('t','p','question','deterministic','jaxos','local','1','abc')",
		"INSERT INTO workflow_events (ts, project, type, source, emitter, delivery, pane, tmux_incarnation) VALUES ('t','p','question','deterministic','jaxos','local','2',NULL)")
	if got := scanReaderOne[string](t, h.Reader(), "SELECT pane_key FROM workflow_events WHERE pane = '1'"); got != "1:abc" {
		t.Fatalf("pane_key = %q", got)
	}
	var nullKey sql.NullString
	err = h.Reader().query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, "SELECT pane_key FROM workflow_events WHERE pane = '2'").Scan(&nullKey)
	})
	if err != nil || nullKey.Valid {
		t.Fatalf("null incarnation pane_key = %+v, err = %v", nullKey, err)
	}

	for _, table := range []string{"native_usage_days", "native_usage_session_days"} {
		sqlText := scanReaderOne[string](t, h.Reader(), "SELECT sql FROM sqlite_master WHERE name = ?", table)
		if !strings.Contains(strings.ToUpper(sqlText), "WITHOUT ROWID") {
			t.Fatalf("%s must be WITHOUT ROWID", table)
		}
	}

	execWrite(t, h.Writer(),
		"INSERT INTO native_usage_items (harness, item_id, session_id, provenance, agent, ts, updated_ts, day, all_input, all_output) VALUES ('agy','item','sess','prov','agent',0,0,'2026-12-03',1,2)")
}

func TestMigrationV3ToV4DataMigration(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	w := rawWriter(t, path)
	ctx := testCtx()
	if err := migrateUpTo(ctx, w, 3); err != nil {
		t.Fatalf("migrateUpTo(3): %v", err)
	}
	execWrite(t, w,
		"INSERT INTO workflow_answer_claims (tool_use_id, question_event_id, claimed_at, status, mutation_id) VALUES ('a',1,'2026-01-01T00:00:00.000Z','claimed',1)",
		"INSERT INTO workflow_answer_claims (tool_use_id, question_event_id, claimed_at, status, mutation_id) VALUES ('b',1,'2026-01-02T00:00:00.000Z','claimed',2)",
		`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery) VALUES ('t',NULL,'p','lead','question','deterministic','claude-pretool','{"tool_use_id":"tu-answered"}','pending')`,
		`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery) VALUES ('t',NULL,'p','lead','question','deterministic','claude-pretool','{"tool_use_id":"tu-resolved"}','pending')`,
		`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery) VALUES ('t',NULL,'p','lead','question-resolved','deterministic','claude-posttool','{"tool_use_id":"tu-resolved"}','local')`,
		`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery) VALUES ('t',NULL,'p','lead','question','deterministic','claude-pretool','{"tool_use_id":"tu-unanswered"}','pending')`)

	if err := Migrate(ctx, w); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	if got := scanWriterOne[int](t, w, "SELECT COUNT(*) FROM workflow_answer_claims WHERE source_event_id = 1"); got != 1 {
		t.Fatalf("claims count = %d", got)
	}
	if got := scanWriterOne[string](t, w, "SELECT tool_use_id FROM workflow_answer_claims WHERE source_event_id = 1"); got != "b" {
		t.Fatalf("latest claim = %q", got)
	}
	if got := scanWriterOne[string](t, w, "SELECT delivery FROM workflow_events WHERE id = 4"); got != "local" {
		t.Fatalf("unanswered delivery = %q", got)
	}
	if got := scanWriterOne[string](t, w, "SELECT delivery FROM workflow_events WHERE id = 2"); got != "pending" {
		t.Fatalf("resolved delivery = %q", got)
	}
	if got := scanWriterOne[int](t, w, "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-question-expired' AND json_extract(payload, '$.question_event_id') = 4"); got != 1 {
		t.Fatalf("expired mutation count = %d", got)
	}
	if got := scanWriterOne[int](t, w, "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-question-expired'"); got != 1 {
		t.Fatalf("total expired mutations = %d", got)
	}
}

func TestMigrationV15ToV16DataMigration(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	w := rawWriter(t, path)
	ctx := testCtx()
	if err := migrateUpTo(ctx, w, 15); err != nil {
		t.Fatalf("migrateUpTo(15): %v", err)
	}
	execWrite(t, w,
		"INSERT INTO native_usage_items (harness, item_id, session_id, provenance, agent, ts, updated_ts, day, all_input, all_output) VALUES ('opencode','item','sess','prov','old',0,0,'2026-12-03',1,1)",
		`INSERT INTO native_usage_sources (source, state, progress, updated_at) VALUES ('opencode','complete','{"complete":true}',0)`)

	if err := Migrate(ctx, w); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	if got := scanWriterOne[string](t, w, "SELECT agent FROM native_usage_items WHERE harness = 'opencode'"); got != "OpenCode" {
		t.Fatalf("agent = %q", got)
	}
	progress := scanWriterOne[string](t, w, "SELECT progress FROM native_usage_sources WHERE source = 'opencode'")
	if !strings.Contains(progress, `"v":1`) || !strings.Contains(progress, `"v2"`) {
		t.Fatalf("progress = %q", progress)
	}
}

func TestMigrationV18ToV19Rebuild(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	w := rawWriter(t, path)
	ctx := testCtx()
	if err := migrateUpTo(ctx, w, 18); err != nil {
		t.Fatalf("migrateUpTo(18): %v", err)
	}
	execWrite(t, w,
		"INSERT INTO native_usage_items (harness, item_id, session_id, provenance, agent, ts, updated_ts, day, all_input, all_output, project, cwd, raw_model) VALUES ('claude','item','sess','prov','agent',0,0,'2026-12-03',1,1,'proj','/tmp','raw')")

	if err := Migrate(ctx, w); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	if got := scanWriterOne[string](t, w, "SELECT item_id FROM native_usage_items WHERE harness = 'claude'"); got != "item" {
		t.Fatalf("preserved row item_id = %q", got)
	}
	indexes := make(map[string]bool)
	err := w.probeRead(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='native_usage_items'")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var name string
			if err := rows.Scan(&name); err != nil {
				return err
			}
			indexes[name] = true
		}
		return rows.Err()
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"native_usage_items_day", "native_usage_items_session", "native_usage_items_model",
		"native_usage_items_agent", "native_usage_items_context_ref", "native_usage_items_project",
	} {
		if !indexes[want] {
			t.Fatalf("missing index %s (have %v)", want, indexes)
		}
	}
	execWrite(t, w,
		"INSERT INTO native_usage_items (harness, item_id, session_id, provenance, agent, ts, updated_ts, day, all_input, all_output) VALUES ('agy','item2','sess','prov','agent',0,0,'2026-12-03',1,1)")
}

func TestMigrationV19ToV20SeedAndPreserve(t *testing.T) {
	w := openV19Writer(t)
	ctx := testCtx()
	execWrite(t, w,
		"INSERT INTO native_usage_rollup_state (id, full_refresh_day, frozen_through_day) VALUES (1, '2026-11-18', '2026-08-20')",
		`INSERT INTO native_usage_days (day, project, agent, model, cost_currency, cost_present, items, all_input, all_output, identity_conflict)
		 VALUES ('2026-08-01', 'p', 'Claude Code', 'm', '', 1, 1, 10, 5, 0)`,
		`INSERT INTO native_usage_session_days (day, harness, session_id, child_id, is_child, canonical, project, agent, model, v1_gap_items)
		 VALUES ('2026-08-01', 'claude', 's1', '', 0, 1, 'p', 'Claude Code', 'm', 0)`,
		`INSERT INTO native_usage_items (harness, item_id, session_id, provenance, agent, ts, updated_ts, day, all_input, all_output)
		 VALUES ('claude', 'old-item', 's1', 'prov', 'agent', 0, 0, '2026-08-01', 10, 5)`,
		`INSERT INTO native_usage_session_facts (harness, session_id, projection, time_updated)
		 VALUES ('opencode', 'ses-1', 'v2', 1)`)

	if err := Migrate(ctx, w); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	if got := scanWriterOne[int](t, w, "PRAGMA user_version"); got != SchemaVersion {
		t.Fatalf("user_version = %d want %d", got, SchemaVersion)
	}
	wantState := rollupState{frozenThroughDay: validString("2026-08-20")}
	if got := readWriterRollupState(t, w); got != wantState {
		t.Fatalf("state = %+v want %+v", got, wantState)
	}
	if got := scanWriterOne[string](t, w, "SELECT item_id FROM native_usage_items WHERE harness = 'claude'"); got != "old-item" {
		t.Fatalf("preserved item = %q", got)
	}
	if got := scanWriterOne[int](t, w, "SELECT all_input FROM native_usage_days WHERE day = '2026-08-01'"); got != 10 {
		t.Fatalf("preserved day all_input = %d", got)
	}
	if got := scanWriterOne[int](t, w, "SELECT canonical FROM native_usage_session_days WHERE day = '2026-08-01'"); got != 1 {
		t.Fatalf("preserved session day canonical = %d", got)
	}
	if got := scanWriterOne[int](t, w, "SELECT COUNT(*) FROM native_usage_session_facts WHERE session_id = 'ses-1'"); got != 1 {
		t.Fatalf("preserved session facts = %d", got)
	}
	const indexName = "idx_native_usage_items_opencode_v2_session_item"
	if got := scanWriterOne[string](t, w,
		`SELECT group_concat(name, ',') FROM (SELECT name FROM pragma_index_info(?) ORDER BY seqno)`, indexName); got != "session_id,item_id" {
		t.Fatalf("index columns = %q", got)
	}
	if got := scanWriterOne[int](t, w,
		"SELECT partial FROM pragma_index_list('native_usage_items') WHERE name = ?", indexName); got != 1 {
		t.Fatalf("index partial = %d", got)
	}

	t.Run("seeds missing state row", func(t *testing.T) {
		w := openV19Writer(t)
		if err := Migrate(ctx, w); err != nil {
			t.Fatalf("Migrate: %v", err)
		}
		if got := readWriterRollupState(t, w); got != (rollupState{}) {
			t.Fatalf("seeded state = %+v", got)
		}
	})
}

func TestOpenFileRefusesFutureSchema(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	h, err := OpenFile(testCtx(), path)
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := sql.Open("sqlite", fileDSN(path, ""))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := raw.ExecContext(testCtx(), fmt.Sprintf("PRAGMA user_version = %d", SchemaVersion+1)); err != nil {
		t.Fatal(err)
	}
	if err := raw.Close(); err != nil {
		t.Fatal(err)
	}
	_, err = OpenFile(testCtx(), path)
	if !errors.Is(err, ErrUnsupportedSchemaVersion) {
		t.Fatalf("err = %v", err)
	}
}

func TestMigrationsEmbeddedCount(t *testing.T) {
	if len(migrations) != SchemaVersion {
		t.Fatalf("migrations = %d", len(migrations))
	}
	for i, m := range migrations {
		if strings.TrimSpace(m) == "" {
			t.Fatalf("migration %d empty", i+1)
		}
	}
	_ = fmt.Sprintf("%d", len(migrations))
}
