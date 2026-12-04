package db

import (
	"context"
	"database/sql"
)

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

// FileBatchResult summarizes one atomic item/context ingestion batch.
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

// GetRegistryCounts summarizes registered, completed, and pending files for a source.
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
