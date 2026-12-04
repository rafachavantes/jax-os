package usage

import (
	"context"
	"database/sql"
	"encoding/json"
	"math"
	"math/big"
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

type openCodeMeta struct {
	id          sql.NullString
	sessionID   sql.NullString
	parentID    sql.NullString
	eventType   sql.NullString
	timeCreated sql.NullInt64
	timeUpdated sql.NullInt64
}

// ParseOpenCodeRow normalizes one bounded OpenCode projection row.
func ParseOpenCodeRow(raw map[string]any, nowSec int64) (*db.NativeUsageItem, string) {
	projection, _ := raw["projection"].(string)
	if projection != "v1" && projection != "v2" {
		return nil, "unsupported"
	}
	if value, ok := raw["session_id"].(string); ok && unicodeLength(value) > openCodeMaxID {
		return nil, "id-too-long"
	}
	if value, ok := raw["message_id"].(string); ok && unicodeLength(value) > openCodeMaxID {
		return nil, "id-too-long"
	}
	sessionID, ok := ValidID(raw["session_id"])
	if !ok {
		return nil, "bad-identity"
	}
	messageID, ok := ValidID(raw["message_id"])
	if !ok {
		return nil, "bad-identity"
	}
	if !validIDOrNull(raw["parent_session_id"]) {
		return nil, "bad-identity"
	}
	ts := ParseTimestamp(raw["created"], nowSec)
	if ts == nil {
		return nil, "bad-timestamp"
	}
	updated := ParseTimestamp(raw["updated"], nowSec)

	input := jsonCount(raw["input"])
	output := jsonCount(raw["output"])
	if input == nil || output == nil {
		return nil, "bad-counter"
	}
	reasoning := int64(0)
	if value, present := raw["reasoning"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		reasoning = *parsed
	}
	cacheRead := int64(0)
	if value, present := raw["cache_read"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		cacheRead = *parsed
	}
	cacheWrite := int64(0)
	if value, present := raw["cache_write"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		cacheWrite = *parsed
	}
	allInput, ok := safeAdd(*input, cacheRead)
	if !ok {
		return nil, "bad-counter"
	}
	if allInput, ok = safeAdd(allInput, cacheWrite); !ok {
		return nil, "bad-counter"
	}
	allOutput, ok := safeAdd(*output, reasoning)
	if !ok {
		return nil, "bad-counter"
	}

	var parentID *string
	if value, ok := raw["parent_session_id"].(string); ok && value != "" {
		parentID = &value
	}
	var cost *db.UsageCost
	if value, ok := raw["cost"].(float64); ok && !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0 {
		cost = &db.UsageCost{Amount: value, Provenance: "source-reported"}
	}
	modelID, _ := raw["model_id"].(string)
	providerID, _ := raw["provider_id"].(string)
	var model *string
	if modelID != "" {
		value := modelID
		if providerID != "" {
			value = providerID + "/" + modelID
		}
		model = &value
	}
	cwd := ValidCwd(raw["cwd"])
	updatedTs := *ts
	if updated != nil && *updated > updatedTs {
		updatedTs = *updated
	}
	var childID *string
	if parentID != nil {
		childID = &sessionID
	}
	return &db.NativeUsageItem{
		Harness: "opencode", ItemID: sessionID + "|" + messageID + "|" + projection,
		SessionID: sessionID, ChildID: childID, ParentID: parentID, IsChild: parentID != nil,
		Provenance: projection, Agent: "OpenCode", Model: model, RawModel: model, Cwd: cwd,
		Ts: *ts, UpdatedTs: updatedTs, Day: db.UtcDay(*ts),
		AllInput: allInput, AllOutput: allOutput,
		Details: db.NativeItemDetails{
			Input: input, Output: output, CacheRead: &cacheRead, CacheWrite: &cacheWrite, Reasoning: &reasoning,
		},
		Cost: cost, Projection: &projection,
	}, ""
}

type openCodeResult struct {
	items       int64
	warnings    []string
	state       string
	lastRefresh int64
	progress    *db.SourceProgress
}

func openCodeFailure(warning, state string) openCodeResult {
	return openCodeResult{warnings: []string{warning}, state: state}
}

func idOK(value string) bool {
	return value != "" && unicodeLength(value) <= openCodeMaxID
}

func safeCountValue(value any) *int64 {
	number, ok := value.(float64)
	if !ok || math.IsNaN(number) || math.IsInf(number, 0) {
		return nil
	}
	if number < 0 || number > float64(db.MaxSafeInt) || math.Trunc(number) != number {
		return nil
	}
	result := int64(number)
	return &result
}

func projectionObject(value any) map[string]any {
	object, _ := value.(map[string]any)
	if object == nil {
		return map[string]any{}
	}
	return object
}

func projectOpenCode(projection string, meta openCodeMeta, data map[string]any) (map[string]any, string) {
	if !meta.id.Valid || !meta.sessionID.Valid || !idOK(meta.id.String) || !idOK(meta.sessionID.String) {
		return nil, "overlength"
	}
	tokens, ok := obj(data["tokens"])
	if !ok {
		return nil, "unsupported"
	}
	pathObject, _ := obj(data["path"])
	cwd := ""
	if value, ok := pathObject["cwd"].(string); ok {
		cwd = value
	}
	var modelID, providerID, agent string
	var created *int64
	var cost *float64
	if value, ok := data["agent"].(string); ok {
		agent = value
	}
	if value, ok := data["cost"].(float64); ok && !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0 {
		cost = &value
	}
	var input, output, reasoning, cacheRead, cacheWrite *int64
	if projection == "v2" {
		model := projectionObject(data["model"])
		timing := projectionObject(data["time"])
		if value, ok := model["id"].(string); ok {
			modelID = value
		}
		if value, ok := model["providerID"].(string); ok {
			providerID = value
		}
		if value, ok := timing["created"].(float64); ok {
			created = safeCountValue(value)
		} else if meta.timeCreated.Valid {
			value := meta.timeCreated.Int64
			created = &value
		}
		cache := projectionObject(tokens["cache"])
		input = safeCountValue(tokens["input"])
		output = safeCountValue(tokens["output"])
		reasoning = int64PointerDefault(tokens, "reasoning")
		cacheRead = int64PointerDefault(cache, "read")
		cacheWrite = int64PointerDefault(cache, "write")
	} else {
		if data["role"] != "assistant" {
			return nil, ""
		}
		if value, ok := data["modelID"].(string); ok {
			modelID = value
		}
		if value, ok := data["providerID"].(string); ok {
			providerID = value
		}
		if value, ok := data["created"].(float64); ok {
			created = safeCountValue(value)
		} else if meta.timeCreated.Valid {
			value := meta.timeCreated.Int64
			created = &value
		}
		input = safeCountValue(tokens["input"])
		output = safeCountValue(tokens["output"])
		reasoning = int64PointerDefault(tokens, "reasoning")
		cacheRead = int64PointerDefault(tokens, "read")
		cacheWrite = int64PointerDefault(tokens, "write")
	}
	if input == nil || output == nil || reasoning == nil || cacheRead == nil || cacheWrite == nil {
		return nil, "unsupported"
	}
	if created == nil || *created <= 0 {
		return nil, "unsupported"
	}
	updated := *created
	if meta.timeUpdated.Valid {
		updated = meta.timeUpdated.Int64
	}
	row := map[string]any{
		"projection":        projection,
		"session_id":        meta.sessionID.String,
		"message_id":        meta.id.String,
		"parent_session_id": nullableValue(meta.parentID),
		"model_id":          nil,
		"provider_id":       nil,
		"agent":             nil,
		"cwd":               nil,
		"created":           *created,
		"updated":           updated,
		"cost":              nil,
		"input":             *input,
		"output":            *output,
		"reasoning":         *reasoning,
		"cache_read":        *cacheRead,
		"cache_write":       *cacheWrite,
	}
	if modelID != "" {
		row["model_id"] = modelID
	}
	if providerID != "" {
		row["provider_id"] = providerID
	}
	if agent != "" {
		row["agent"] = agent
	}
	if cwd != "" {
		row["cwd"] = cwd
	}
	if cost != nil {
		row["cost"] = *cost
	}
	return row, ""
}

func nullableValue(value sql.NullString) any {
	if !value.Valid {
		return nil
	}
	return value.String
}

func int64PointerDefault(object map[string]any, key string) *int64 {
	value, present := object[key]
	if !present {
		zero := int64(0)
		return &zero
	}
	return safeCountValue(value)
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
			if skip == "overlength" || skip == "unsupported" {
				// Counted as a warning by the caller; the cursor still advances.
			}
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

func compareRowIDs(a, b string) int {
	ai, _ := new(big.Int).SetString(a, 10)
	bi, _ := new(big.Int).SetString(b, 10)
	if ai == nil || bi == nil {
		return 0
	}
	return ai.Cmp(bi)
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
	if _, err := db.PersistOpenCodeBatch(ctx, c.opts.DB.Writer(), items, persisted, c.now().Unix()); err != nil {
		return openCodeFailure("pass-failed", "unavailable")
	}
	state := "indexing"
	if complete || cursor.Complete {
		state = "available"
	}
	return openCodeResult{
		items: int64(len(items)), warnings: warnings.values(), state: state,
		lastRefresh: c.now().Unix(),
	}
}
