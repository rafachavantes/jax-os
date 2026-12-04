package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"math/big"
	"regexp"
)

// NativeDiscoveryState mirrors one native_usage_discovery row.
type NativeDiscoveryState struct {
	Source       string
	Cycle        int64
	State        string
	CurrentDir   *string
	VisitSeq     int64
	LastComplete *int64
}

// IngestionCandidate is one file selected for this pass.
type IngestionCandidate struct {
	Identity string
	Child    bool
	Mtime    *int64
}

// FileBatch is one atomic checkpoint + item/context commit.
type FileBatch struct {
	Checkpoint    NativeFileCheckpoint
	ExpectedPrior *NativeFileCheckpoint
	Items         []NativeUsageItem
	Contexts      []NativeContext
	Now           int64
}

type FileBatchResult struct {
	Inserted           int64
	Updated            int64
	Rejected           int64
	CheckpointAdvanced bool
	MinDay             string
}

func earlierDay(a, b string) string {
	if a == "" {
		return b
	}
	if b == "" || a <= b {
		return a
	}
	return b
}

func readDiscoveryTx(ctx context.Context, tx *Tx, source string) (*NativeDiscoveryState, error) {
	var state NativeDiscoveryState
	var currentDir sql.NullString
	var lastComplete sql.NullInt64
	err := tx.QueryRowContext(ctx,
		"SELECT source, cycle, state, current_dir, visit_seq, last_complete FROM native_usage_discovery WHERE source = ?",
		source).Scan(&state.Source, &state.Cycle, &state.State, &currentDir, &state.VisitSeq, &lastComplete)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	state.CurrentDir = stringPtr(currentDir)
	state.LastComplete = int64Ptr(lastComplete)
	return &state, nil
}

func upsertPendingDirTx(ctx context.Context, tx *Tx, source, path string, child bool, cycle int64) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_dirs (source, path, child, state, cycle) VALUES (?, ?, ?, 'pending', ?)
		 ON CONFLICT (source, path) DO UPDATE SET
		   child = excluded.child, state = 'pending', cycle = excluded.cycle`,
		source, path, boolInt(child), cycle)
	return err
}

// EnsureDiscoveryCycle starts or recycles the durable discovery cycle.
func EnsureDiscoveryCycle(ctx context.Context, writer *DbWriter, source string, now, cadenceSeconds int64) (NativeDiscoveryState, error) {
	var state NativeDiscoveryState
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		existing, err := readDiscoveryTx(ctx, tx, source)
		if err != nil {
			return err
		}
		if existing == nil {
			if _, err := tx.ExecContext(ctx,
				`INSERT INTO native_usage_discovery (source, cycle, state, current_dir, visit_seq, last_complete, updated_at)
				 VALUES (?, 1, 'active', NULL, 0, NULL, ?)`, source, now); err != nil {
				return err
			}
			if err := upsertPendingDirTx(ctx, tx, source, ".", false, 1); err != nil {
				return err
			}
			existing, err = readDiscoveryTx(ctx, tx, source)
			if err != nil {
				return err
			}
		} else if existing.State == "complete" && now-derefInt64Ptr(existing.LastComplete) >= cadenceSeconds {
			cycle := existing.Cycle + 1
			if _, err := tx.ExecContext(ctx,
				"DELETE FROM native_usage_dirs WHERE source = ? AND last_warning IS NULL", source); err != nil {
				return err
			}
			if err := upsertPendingDirTx(ctx, tx, source, ".", false, cycle); err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx,
				"UPDATE native_usage_discovery SET cycle = ?, state = 'active', current_dir = NULL, updated_at = ? WHERE source = ?",
				cycle, now, source); err != nil {
				return err
			}
			existing, err = readDiscoveryTx(ctx, tx, source)
			if err != nil {
				return err
			}
		}
		state = *existing
		return nil
	})
	return state, err
}

func derefInt64Ptr(value *int64) int64 {
	if value == nil {
		return 0
	}
	return *value
}

// AddPendingDir queues one root-relative directory.
func AddPendingDir(ctx context.Context, writer *DbWriter, source, path string, child bool, cycle, now int64) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		if err := upsertPendingDirTx(ctx, tx, source, path, child, cycle); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, "UPDATE native_usage_discovery SET updated_at = ? WHERE source = ?", now, source)
		return err
	})
}

// NextPendingDir returns the next queued directory path.
func NextPendingDir(ctx context.Context, reader *DbReader, source string) (*string, error) {
	order := "ASC"
	if source == "codex" {
		order = "DESC"
	}
	var path *string
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var value string
		err := conn.QueryRowContext(ctx,
			"SELECT path FROM native_usage_dirs WHERE source = ? AND state = 'pending' ORDER BY path "+order+" LIMIT 1",
			source).Scan(&value)
		if err == sql.ErrNoRows {
			return nil
		}
		if err != nil {
			return err
		}
		path = &value
		return nil
	})
	return path, err
}

// SetDiscoveryCurrentDir records the directory currently being enumerated.
func SetDiscoveryCurrentDir(ctx context.Context, writer *DbWriter, source string, currentDir *string, now int64) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx,
			"UPDATE native_usage_discovery SET current_dir = ?, updated_at = ? WHERE source = ?",
			nullableString(currentDir), now, source)
		return err
	})
}

// MarkDirDone completes one directory, optionally retaining a warning fact.
func MarkDirDone(ctx context.Context, writer *DbWriter, source, path string, now int64, warning *string) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		if _, err := tx.ExecContext(ctx,
			"UPDATE native_usage_dirs SET state = 'done', last_warning = ? WHERE source = ? AND path = ?",
			nullableString(warning), source, path); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx,
			"UPDATE native_usage_discovery SET current_dir = NULL, updated_at = ? WHERE source = ?", now, source)
		return err
	})
}

// HasPendingDirs reports whether a source still has queued directories.
func HasPendingDirs(ctx context.Context, reader *DbReader, source string) (bool, error) {
	found := false
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var one int
		err := conn.QueryRowContext(ctx,
			"SELECT 1 FROM native_usage_dirs WHERE source = ? AND state = 'pending' LIMIT 1", source).Scan(&one)
		if err == sql.ErrNoRows {
			return nil
		}
		if err != nil {
			return err
		}
		found = true
		return nil
	})
	return found, err
}

// FinishDiscoveryCycle marks the current enumeration complete.
func FinishDiscoveryCycle(ctx context.Context, writer *DbWriter, source string, now int64, completeEnumeration bool) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		state, err := readDiscoveryTx(ctx, tx, source)
		if err != nil {
			return err
		}
		if state != nil && completeEnumeration {
			var one int
			err := tx.QueryRowContext(ctx,
				"SELECT 1 FROM native_usage_dirs WHERE source = ? AND cycle = ? AND last_warning IS NOT NULL LIMIT 1",
				source, state.Cycle).Scan(&one)
			if err == sql.ErrNoRows {
				if _, err := tx.ExecContext(ctx,
					"DELETE FROM native_usage_dirs WHERE source = ? AND cycle < ?", source, state.Cycle); err != nil {
					return err
				}
				if _, err := tx.ExecContext(ctx,
					"DELETE FROM native_usage_files WHERE source = ? AND last_warning = 'missing-file'", source); err != nil {
					return err
				}
			} else if err != nil {
				return err
			}
		}
		_, err = tx.ExecContext(ctx,
			`UPDATE native_usage_discovery SET state = 'complete', last_complete = ?, current_dir = NULL, updated_at = ?
			  WHERE source = ?`, now, now, source)
		return err
	})
}

// RegisterNativeFile records a discovered supported file at offset zero.
func RegisterNativeFile(ctx context.Context, writer *DbWriter, source, identity string, child bool, now int64) (bool, error) {
	inserted := false
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		result, err := tx.ExecContext(ctx,
			`INSERT OR IGNORE INTO native_usage_files
			   (source, identity, child, generation, offset, discarding, done, failed_until, visit_ord, updated_at)
			 VALUES (?, ?, ?, '', 0, 0, 0, 0, 0, ?)`,
			source, identity, boolInt(child), now)
		if err != nil {
			return err
		}
		changed, err := result.RowsAffected()
		if err != nil {
			return err
		}
		if changed == 0 {
			_, err = tx.ExecContext(ctx,
				`UPDATE native_usage_files SET child = ?, updated_at = ?,
				   failed_until = CASE WHEN last_warning = 'missing-file' THEN 0 ELSE failed_until END,
				   last_warning = CASE WHEN last_warning = 'missing-file' THEN NULL ELSE last_warning END
				 WHERE source = ? AND identity = ?`,
				boolInt(child), now, source, identity)
			return err
		}
		inserted = true
		return nil
	})
	return inserted, err
}

// SelectIngestionCandidates selects up to max hottest-plus-fairest files and
// advances the fair-rotation cursor.
func SelectIngestionCandidates(ctx context.Context, writer *DbWriter, source string, now int64, max int) ([]IngestionCandidate, error) {
	out := []IngestionCandidate{}
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		hotLimit := max
		if hotLimit > 2 {
			hotLimit = 2
		}
		hot := []string{}
		rows, err := tx.QueryContext(ctx,
			`SELECT identity FROM native_usage_files
			  WHERE source = ? AND failed_until <= ?
			  ORDER BY mtime DESC, identity ASC LIMIT ?`, source, now, hotLimit)
		if err != nil {
			return err
		}
		for rows.Next() {
			var identity string
			if err := rows.Scan(&identity); err != nil {
				_ = rows.Close()
				return err
			}
			hot = append(hot, identity)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		_ = rows.Close()

		hotSet := map[string]struct{}{}
		for _, identity := range hot {
			hotSet[identity] = struct{}{}
		}
		fairSQL := `SELECT identity FROM native_usage_files
		             WHERE source = ? AND failed_until <= ?`
		fairArgs := []any{source, now}
		if len(hotSet) > 0 {
			fairSQL += " AND identity NOT IN (?" + repeatPlaceholder(len(hotSet)-1) + ")"
			for _, identity := range hot {
				fairArgs = append(fairArgs, identity)
			}
		}
		fairSQL += " ORDER BY visit_ord ASC, identity ASC LIMIT ?"
		fairArgs = append(fairArgs, max)
		fair := []string{}
		rows, err = tx.QueryContext(ctx, fairSQL, fairArgs...)
		if err != nil {
			return err
		}
		for rows.Next() {
			var identity string
			if err := rows.Scan(&identity); err != nil {
				_ = rows.Close()
				return err
			}
			fair = append(fair, identity)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return err
		}
		_ = rows.Close()

		chosen := append([]string{}, hot...)
		chosenSet := map[string]struct{}{}
		for _, identity := range chosen {
			chosenSet[identity] = struct{}{}
		}
		for _, identity := range fair {
			if len(chosen) >= max {
				break
			}
			if _, ok := chosenSet[identity]; ok {
				continue
			}
			chosen = append(chosen, identity)
			chosenSet[identity] = struct{}{}
		}
		state, err := readDiscoveryTx(ctx, tx, source)
		if err != nil {
			return err
		}
		seq := int64(0)
		if state != nil {
			seq = state.VisitSeq
		}
		for _, identity := range chosen {
			seq++
			if _, err := tx.ExecContext(ctx,
				"UPDATE native_usage_files SET visit_ord = ? WHERE source = ? AND identity = ?",
				seq, source, identity); err != nil {
				return err
			}
		}
		if state != nil {
			if _, err := tx.ExecContext(ctx,
				"UPDATE native_usage_discovery SET visit_seq = ?, updated_at = ? WHERE source = ?",
				seq, now, source); err != nil {
				return err
			}
		}
		for _, identity := range chosen {
			var child int64
			var mtime sql.NullInt64
			if err := tx.QueryRowContext(ctx,
				"SELECT child, mtime FROM native_usage_files WHERE source = ? AND identity = ?",
				source, identity).Scan(&child, &mtime); err != nil {
				return err
			}
			out = append(out, IngestionCandidate{Identity: identity, Child: child == 1, Mtime: int64Ptr(mtime)})
		}
		return nil
	})
	return out, err
}

func repeatPlaceholder(count int) string {
	if count <= 0 {
		return ""
	}
	out := ""
	for i := 0; i < count; i++ {
		out += ", ?"
	}
	return out
}

// ApplyFileBatch commits contexts, items and the consumed offset atomically.
func ApplyFileBatch(ctx context.Context, writer *DbWriter, batch FileBatch) (FileBatchResult, error) {
	result := FileBatchResult{}
	cutoffDay := dayOf(batch.Now - 90*86400)
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		existing, err := getFileCheckpointTx(ctx, tx, batch.Checkpoint.Source, batch.Checkpoint.Identity)
		if err != nil {
			return err
		}
		prior := batch.ExpectedPrior
		if prior == nil {
			if existing != nil {
				return ErrCheckpointConflict
			}
		} else if existing == nil || existing.Generation != prior.Generation || existing.Offset != prior.Offset {
			return ErrCheckpointConflict
		}
		for _, nativeContext := range batch.Contexts {
			if _, err := insertNativeContextTx(ctx, tx, nativeContext, batch.Now); err != nil {
				return err
			}
			var minDay sql.NullString
			if err := tx.QueryRowContext(ctx,
				`SELECT MIN(day) FROM native_usage_items
				  WHERE harness = 'codex' AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
				nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID).Scan(&minDay); err != nil {
				return err
			}
			if minDay.Valid {
				result.MinDay = earlierDay(result.MinDay, minDay.String)
			}
		}
		for _, item := range batch.Items {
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
		if err := writeFileCheckpointTx(ctx, tx, batch.Checkpoint, batch.Now); err != nil {
			return err
		}
		result.CheckpointAdvanced = true
		return nil
	})
	return result, err
}

func getFileCheckpointTx(ctx context.Context, tx *Tx, source, identity string) (*NativeFileCheckpoint, error) {
	var row NativeFileCheckpoint
	var child, discarding, done int64
	var dev, ino sql.NullString
	var size, mtime, processedAt sql.NullInt64
	var warning sql.NullString
	err := tx.QueryRowContext(ctx,
		`SELECT source, identity, child, generation, dev, ino, size, mtime, offset, discarding, done,
		        processed_at, last_warning
		   FROM native_usage_files WHERE source = ? AND identity = ?`, source, identity).Scan(
		&row.Source, &row.Identity, &child, &row.Generation, &dev, &ino, &size, &mtime,
		&row.Offset, &discarding, &done, &processedAt, &warning)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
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
	return &row, nil
}

// GetPersistentWarnings returns the retained failure facts for a source.
func GetPersistentWarnings(ctx context.Context, reader *DbReader, source string) ([]string, error) {
	out := []string{}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			`SELECT last_warning AS warning FROM native_usage_files
			  WHERE source = ? AND last_warning IS NOT NULL
			 UNION
			 SELECT last_warning AS warning FROM native_usage_dirs
			  WHERE source = ? AND last_warning IS NOT NULL`, source, source)
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var warning string
			if err := rows.Scan(&warning); err != nil {
				return err
			}
			out = append(out, warning)
		}
		return rows.Err()
	})
	return out, err
}

// RegistryCounts summarizes the file registry for a source.
type RegistryCounts struct {
	Total   int64
	Done    int64
	Pending int64
}

func GetRegistryCounts(ctx context.Context, reader *DbReader, source string, now int64) (RegistryCounts, error) {
	var counts RegistryCounts
	err := reader.query(ctx, func(conn *sql.Conn) error {
		err := conn.QueryRowContext(ctx,
			`SELECT COUNT(*) AS total,
			        COALESCE(SUM(CASE WHEN done = 1 THEN 1 ELSE 0 END), 0) AS done,
			        COALESCE(SUM(CASE WHEN done = 0 AND failed_until <= ? THEN 1 ELSE 0 END), 0) AS pending
			   FROM native_usage_files WHERE source = ?`, now, source).Scan(&counts.Total, &counts.Done, &counts.Pending)
		return err
	})
	return counts, err
}

// CountSourceFiles counts every registered file for a source.
func CountSourceFiles(ctx context.Context, reader *DbReader, source string) (int64, error) {
	var count int64
	err := reader.query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx,
			"SELECT COUNT(*) AS n FROM native_usage_files WHERE source = ?", source).Scan(&count)
	})
	return count, err
}

// OpenCodeTableCursor is one projection cursor; values are canonical decimals.
type OpenCodeTableCursor struct {
	After   *string `json:"after"`
	Ceiling *string `json:"ceiling"`
	Done    bool    `json:"done"`
}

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

// GetDiscoveryState reads one persisted discovery row.
func GetDiscoveryState(ctx context.Context, reader *DbReader, source string) (*NativeDiscoveryState, error) {
	var state *NativeDiscoveryState
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var currentDir sql.NullString
		var lastComplete sql.NullInt64
		var row NativeDiscoveryState
		err := conn.QueryRowContext(ctx,
			"SELECT source, cycle, state, current_dir, visit_seq, last_complete FROM native_usage_discovery WHERE source = ?",
			source).Scan(&row.Source, &row.Cycle, &row.State, &currentDir, &row.VisitSeq, &lastComplete)
		if err == sql.ErrNoRows {
			return nil
		}
		if err != nil {
			return err
		}
		row.CurrentDir = stringPtr(currentDir)
		row.LastComplete = int64Ptr(lastComplete)
		state = &row
		return nil
	})
	return state, err
}
