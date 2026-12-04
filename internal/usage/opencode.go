package usage

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/db"
)

const (
	openCodeMaxRows      = 256
	openCodeTableBytes   = 122880
	openCodeMaxSingleRow = 16384
	openCodeMaxRowBytes  = 1048576
	openCodeMaxID        = 256
	openCodeMinRowID     = "-9223372036854775808"
	openCodeMaxRowID     = "9223372036854775807"
)

type openCodeResult struct {
	items       int64
	warnings    []string
	state       string
	lastRefresh int64
	progress    *db.SourceProgress
	minDay      string
}

func openCodeFailure(warning, state string) openCodeResult {
	return openCodeResult{warnings: []string{warning}, state: state}
}

func openCodePage(ctx context.Context, conn *sql.Conn, table, projection string, cursor db.OpenCodeTableCursor) ([]map[string]any, db.OpenCodeTableCursor, error) {
	next := cursor
	if next.Done {
		return nil, next, nil
	}
	if next.Ceiling == nil {
		var ceiling sql.NullString
		if err := conn.QueryRowContext(ctx, "SELECT CAST(MAX(rowid) AS TEXT) AS c FROM "+table).Scan(&ceiling); err != nil {
			return nil, next, err
		}
		if !ceiling.Valid {
			next.Done = true
			return nil, next, nil
		}
		canonical := db.CanonicalRowID(ceiling.String)
		if canonical == nil {
			next.Done = true
			return nil, next, nil
		}
		next.Ceiling = canonical
	}
	metaSQL := `SELECT CAST(m.rowid AS TEXT) AS rid, m.id AS id, m.session_id AS session_id,
	                   'assistant' AS type, m.time_created AS time_created, m.time_updated AS time_updated,
	                   typeof(m.data) AS dtype, length(CAST(m.data AS BLOB)) AS dlen, s.parent_id AS parent_id
	              FROM message m LEFT JOIN session s ON s.id = m.session_id`
	if projection == "v2" {
		metaSQL = `SELECT CAST(m.rowid AS TEXT) AS rid, m.id AS id, m.session_id AS session_id,
		                  m.type AS type, m.time_created AS time_created, m.time_updated AS time_updated,
		                  typeof(m.data) AS dtype, length(CAST(m.data AS BLOB)) AS dlen, s.parent_id AS parent_id
		             FROM session_message m LEFT JOIN session s ON s.id = m.session_id`
	}
	args := []any{openCodeMinRowID, *next.Ceiling}
	operator := ">="
	if next.After != nil {
		args = []any{*next.After, *next.Ceiling}
		operator = ">"
	}
	query := metaSQL + " WHERE m.rowid " + operator + " CAST(? AS INTEGER) AND m.rowid <= CAST(? AS INTEGER) ORDER BY m.rowid LIMIT 256"
	rows, err := conn.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, next, err
	}
	type rawPageRow struct {
		rid        string
		meta       openCodeMeta
		dataType   sql.NullString
		dataLength sql.NullInt64
	}
	raw := []rawPageRow{}
	for rows.Next() {
		var row rawPageRow
		if err := rows.Scan(&row.rid, &row.meta.id, &row.meta.sessionID, &row.meta.eventType,
			&row.meta.timeCreated, &row.meta.timeUpdated, &row.dataType, &row.dataLength,
			&row.meta.parentID); err != nil {
			_ = rows.Close()
			return nil, next, err
		}
		raw = append(raw, row)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, next, err
	}
	_ = rows.Close()
	if len(raw) == 0 {
		next.Done = true
		return nil, next, nil
	}

	projected := []map[string]any{}
	tableBytes := int64(0)
	previous := next.After
	for _, row := range raw {
		advance := func() {
			value := row.rid
			previous = &value
			next.After = &value
		}
		if projection == "v2" && (!row.meta.eventType.Valid || row.meta.eventType.String != "assistant") {
			advance()
			continue
		}
		if !row.dataType.Valid || row.dataType.String != "text" {
			advance()
			continue
		}
		if !row.dataLength.Valid || row.dataLength.Int64 > openCodeMaxRowBytes {
			advance()
			continue
		}
		if !row.meta.id.Valid || !row.meta.sessionID.Valid ||
			!idOK(row.meta.id.String) || !idOK(row.meta.sessionID.String) {
			advance()
			continue
		}
		var dataRaw string
		if err := conn.QueryRowContext(ctx,
			"SELECT data FROM "+table+" WHERE rowid = CAST(? AS INTEGER)", row.rid).Scan(&dataRaw); err != nil {
			return nil, next, err
		}
		var dataValue any
		if json.Unmarshal([]byte(dataRaw), &dataValue) != nil {
			advance()
			continue
		}
		data, ok := obj(dataValue)
		if !ok {
			advance()
			continue
		}
		if projection == "v1" && data["role"] != "assistant" {
			advance()
			continue
		}
		rowValue, skip := projectOpenCode(projection, row.meta, data)
		if skip != "" {
			advance()
			continue
		}
		encoded, err := json.Marshal(rowValue)
		if err != nil {
			return nil, next, err
		}
		size := int64(len(encoded))
		if size > openCodeMaxSingleRow {
			advance()
			continue
		}
		if tableBytes+size > openCodeTableBytes {
			next.After = previous
			next.Done = false
			return projected, next, nil
		}
		projected = append(projected, rowValue)
		tableBytes += size
		advance()
	}
	if next.After == nil {
		next.Done = true
	} else if compareRowIDs(*next.After, *next.Ceiling) >= 0 {
		next.Done = true
	} else if len(raw) < openCodeMaxRows {
		next.Done = true
	}
	return projected, next, nil
}

func openCodeSchemaOK(ctx context.Context, conn *sql.Conn) bool {
	tables := map[string]bool{}
	rows, err := conn.QueryContext(ctx, "SELECT name FROM sqlite_master WHERE type='table'")
	if err != nil {
		return false
	}
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			_ = rows.Close()
			return false
		}
		tables[name] = true
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return false
	}
	_ = rows.Close()
	for _, required := range []string{"message", "migration", "session", "session_message"} {
		if !tables[required] {
			return false
		}
	}
	need := map[string][]string{
		"session":         {"id", "parent_id"},
		"message":         {"id", "session_id", "time_created", "time_updated", "data"},
		"session_message": {"id", "session_id", "type", "time_created", "time_updated", "data"},
	}
	for table, required := range need {
		columns := map[string]bool{}
		columnRows, err := conn.QueryContext(ctx, "PRAGMA table_info("+table+")")
		if err != nil {
			return false
		}
		for columnRows.Next() {
			var cid int
			var name, columnType string
			var notNull, primaryKey int
			var defaultValue sql.NullString
			if err := columnRows.Scan(&cid, &name, &columnType, &notNull, &defaultValue, &primaryKey); err != nil {
				_ = columnRows.Close()
				return false
			}
			columns[name] = true
		}
		if err := columnRows.Err(); err != nil {
			_ = columnRows.Close()
			return false
		}
		_ = columnRows.Close()
		for _, name := range required {
			if !columns[name] {
				return false
			}
		}
	}
	return true
}

func (c *Collector) openCodeSourcePass(ctx context.Context) openCodeResult {
	roots, configWarnings := c.rootsConfig()
	if len(configWarnings) > 0 {
		return openCodeResult{warnings: append([]string{}, configWarnings...), state: "unavailable"}
	}
	dbPath := roots.OpenCodeDB
	if dbPath == "" || strings.ContainsRune(dbPath, 0) || len(dbPath) > 4096 {
		return openCodeFailure("db-invalid", "unavailable")
	}
	info, err := os.Stat(dbPath)
	if err != nil || !info.Mode().IsRegular() {
		return openCodeFailure("db-missing", "unavailable")
	}
	realRoot, err := filepath.EvalSymlinks(roots.OpenCodeDataRoot)
	if err != nil {
		return openCodeFailure("db-invalid", "unavailable")
	}
	realDB, err := filepath.EvalSymlinks(dbPath)
	if err != nil || !insideRoot(realRoot, realDB) {
		return openCodeFailure("db-invalid", "unavailable")
	}
	dsn := (&url.URL{Scheme: "file", Path: realDB, RawQuery: "mode=ro&_pragma=busy_timeout(2000)"}).String()
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		return openCodeFailure("open-failed", "unavailable")
	}
	defer func() { _ = conn.Close() }()
	conn.SetMaxOpenConns(1)

	ctxConn, cancel := context.WithCancel(ctx)
	defer cancel()
	sqlConn, err := conn.Conn(ctxConn)
	if err != nil {
		return openCodeFailure("open-failed", "unavailable")
	}
	defer func() { _ = sqlConn.Close() }()
	if !openCodeSchemaOK(ctxConn, sqlConn) {
		return openCodeFailure("schema-fail-closed", "incompatible")
	}
	cursor, err := db.GetOpenCodeCursor(ctx, c.opts.DB.Reader())
	if err != nil {
		return openCodeFailure("query-failed", "unavailable")
	}
	v1Rows, v1Next, err := openCodePage(ctxConn, sqlConn, "message", "v1", cursor.V1)
	if err != nil {
		return openCodeFailure("query-failed", "unavailable")
	}
	v2Rows, v2Next, err := openCodePage(ctxConn, sqlConn, "session_message", "v2", cursor.V2)
	if err != nil {
		return openCodeFailure("query-failed", "unavailable")
	}
	warnings := newWarningBag()
	items := []db.NativeUsageItem{}
	for _, rows := range [][]map[string]any{v1Rows, v2Rows} {
		for _, row := range rows {
			item, skip := ParseOpenCodeRow(row, c.now().Unix())
			if skip != "" {
				switch skip {
				case "id-too-long", "overlength":
					warnings.add("overlength")
				case "unsupported", "malformed":
					warnings.add("unsupported")
				default:
					warnings.add(skip)
				}
				continue
			}
			items = append(items, *item)
		}
	}
	next := db.OpenCodeCursorState{V: 1, Complete: cursor.Complete, V1: v1Next, V2: v2Next}
	complete := next.V1.Done && next.V2.Done
	persisted := next
	if complete {
		persisted = db.OpenCodeCursorState{V: 1, Complete: true}
	}
	batchResult, err := db.PersistOpenCodeBatch(ctx, c.opts.DB.Writer(), items, persisted, c.now().Unix())
	if err != nil {
		return openCodeFailure("pass-failed", "unavailable")
	}
	state := "indexing"
	if complete || cursor.Complete {
		state = "available"
	}
	return openCodeResult{
		items: int64(len(items)), warnings: warnings.values(), state: state,
		lastRefresh: c.now().Unix(), minDay: batchResult.MinDay,
	}
}
