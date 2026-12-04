package db

import (
	"context"
	"database/sql"
	"encoding/json"
)

func resolveCodexModelTx(ctx context.Context, tx *Tx, item NativeUsageItem) (NativeUsageItem, error) {
	if item.Harness != "codex" || item.Model != nil ||
		item.FileIdentity == nil || item.TurnID == nil || item.RootTurnID == nil {
		return item, nil
	}
	var model sql.NullString
	var conflict int64
	var cwd sql.NullString
	err := tx.QueryRowContext(ctx,
		"SELECT model, conflict, cwd FROM native_usage_contexts WHERE file_identity = ? AND turn_id = ? AND root_turn_id = ?",
		*item.FileIdentity, *item.TurnID, *item.RootTurnID).Scan(&model, &conflict, &cwd)
	if err == sql.ErrNoRows {
		return item, nil
	}
	if err != nil {
		return item, err
	}
	if item.Cwd == nil && cwd.Valid {
		value := cwd.String
		item.Cwd = &value
	}
	if conflict == 1 {
		item.ModelConflict = true
		return item, nil
	}
	if model.Valid {
		value := model.String
		item.Model = &value
	}
	return item, nil
}

// ResolveCodexModel backfills a Codex item from its persisted turn context.
func ResolveCodexModel(ctx context.Context, writer *DbWriter, item NativeUsageItem) (NativeUsageItem, error) {
	resolved := item
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		resolved, err = resolveCodexModelTx(ctx, tx, item)
		return err
	})
	return resolved, err
}

func insertNativeContextTx(ctx context.Context, tx *Tx, nativeContext NativeContext, now int64) (string, error) {
	var existingModel sql.NullString
	var existingConflict int64
	err := tx.QueryRowContext(ctx,
		"SELECT model, conflict FROM native_usage_contexts WHERE file_identity = ? AND turn_id = ? AND root_turn_id = ?",
		nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID).Scan(&existingModel, &existingConflict)
	exists := err == nil
	if err != nil && err != sql.ErrNoRows {
		return "", err
	}
	if exists && (existingConflict == 1 || !existingModel.Valid || existingModel.String != nativeContext.Model) {
		if _, err := tx.ExecContext(ctx,
			"UPDATE native_usage_contexts SET model = NULL, conflict = 1 WHERE file_identity = ? AND turn_id = ? AND root_turn_id = ?",
			nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID); err != nil {
			return "", err
		}
		if _, err := tx.ExecContext(ctx,
			`UPDATE native_usage_items SET model = NULL, model_conflict = 1
			  WHERE harness = 'codex' AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
			nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID); err != nil {
			return "", err
		}
		return "conflict", nil
	}
	if _, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_contexts (file_identity, turn_id, root_turn_id, model, conflict, created_at, cwd)
		 VALUES (?, ?, ?, ?, 0, ?, ?)
		 ON CONFLICT (file_identity, turn_id, root_turn_id) DO UPDATE SET
		   model = excluded.model,
		   cwd = COALESCE(excluded.cwd, native_usage_contexts.cwd)`,
		nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID, nativeContext.Model, now,
		nullableString(nativeContext.Cwd)); err != nil {
		return "", err
	}
	if _, err := tx.ExecContext(ctx,
		`UPDATE native_usage_items SET model = ?
		  WHERE harness = 'codex' AND model IS NULL AND model_conflict = 0
		    AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
		nativeContext.Model, nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID); err != nil {
		return "", err
	}
	if nativeContext.Cwd != nil {
		if _, err := tx.ExecContext(ctx,
			`UPDATE native_usage_items SET cwd = ?
			  WHERE harness = 'codex' AND cwd IS NULL
			    AND file_identity = ? AND turn_id = ? AND root_turn_id = ?`,
			*nativeContext.Cwd, nativeContext.FileIdentity, nativeContext.TurnID, nativeContext.RootTurnID); err != nil {
			return "", err
		}
	}
	return "inserted", nil
}

// InsertNativeContext records a Codex turn context and backfills matching items.
func InsertNativeContext(ctx context.Context, writer *DbWriter, nativeContext NativeContext, now int64) (string, error) {
	status := ""
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var err error
		status, err = insertNativeContextTx(ctx, tx, nativeContext, now)
		return err
	})
	return status, err
}

// GetFileCheckpoint returns one registered file checkpoint.
func GetFileCheckpoint(ctx context.Context, reader *DbReader, source, identity string) (*NativeFileCheckpoint, error) {
	var checkpoint *NativeFileCheckpoint
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var row NativeFileCheckpoint
		var child, discarding, done int64
		var dev, ino sql.NullString
		var size, mtime, processedAt sql.NullInt64
		var warning sql.NullString
		err := conn.QueryRowContext(ctx,
			`SELECT source, identity, child, generation, dev, ino, size, mtime, offset, discarding, done,
			        processed_at, last_warning
			   FROM native_usage_files WHERE source = ? AND identity = ?`, source, identity).Scan(
			&row.Source, &row.Identity, &child, &row.Generation, &dev, &ino, &size, &mtime,
			&row.Offset, &discarding, &done, &processedAt, &warning)
		if err == sql.ErrNoRows {
			checkpoint = nil
			return nil
		}
		if err != nil {
			return err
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
		checkpoint = &row
		return nil
	})
	return checkpoint, err
}

func writeFileCheckpointTx(ctx context.Context, tx *Tx, checkpoint NativeFileCheckpoint, now int64) error {
	_, err := tx.ExecContext(ctx,
		`INSERT INTO native_usage_files
		   (source, identity, child, generation, dev, ino, size, mtime, offset, discarding, done, processed_at, last_warning, updated_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT (source, identity) DO UPDATE SET
		   child = excluded.child,
		   generation = excluded.generation, dev = excluded.dev, ino = excluded.ino,
		   size = excluded.size, mtime = excluded.mtime, offset = excluded.offset,
		   discarding = excluded.discarding, done = excluded.done,
		   processed_at = excluded.processed_at, updated_at = excluded.updated_at,
		   failed_until = 0, last_warning = excluded.last_warning`,
		checkpoint.Source, checkpoint.Identity, boolInt(checkpoint.Child), checkpoint.Generation,
		checkpoint.Dev, checkpoint.Ino, checkpoint.Size, checkpoint.Mtime, checkpoint.Offset,
		boolInt(checkpoint.Discarding), boolInt(checkpoint.Done), checkpoint.ProcessedAt,
		nullableString(checkpoint.Warning), now)
	return err
}

// MarkFileCurrent records a confirmed healthy file state.
func MarkFileCurrent(ctx context.Context, writer *DbWriter, source, identity string, size, mtime, now int64, warning *string) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx,
			`UPDATE native_usage_files SET size = ?, mtime = ?, failed_until = 0, last_warning = ?, updated_at = ?
			  WHERE source = ? AND identity = ?`, size, mtime, nullableString(warning), now, source, identity)
		return err
	})
}

// MarkFileFailed stores a retryable failure fact.
func MarkFileFailed(ctx context.Context, writer *DbWriter, source, identity string, retryAt, now int64, warning string) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		_, err := tx.ExecContext(ctx,
			"UPDATE native_usage_files SET failed_until = ?, last_warning = ?, updated_at = ? WHERE source = ? AND identity = ?",
			retryAt, warning, now, source, identity)
		return err
	})
}

// SetNativeSourceStatus records one source coverage row.
func SetNativeSourceStatus(ctx context.Context, writer *DbWriter, status SourceCoverage, now int64) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		return setNativeSourceStatusTx(ctx, tx, status, now)
	})
}

func setNativeSourceStatusTx(ctx context.Context, tx *Tx, status SourceCoverage, now int64) error {
	warnings := status.Warnings
	if warnings == nil {
		warnings = []string{}
	}
	encoded, err := json.Marshal(warnings)
	if err != nil {
		return err
	}
	var filesDone, filesTotal int64
	if status.Progress != nil {
		filesDone = status.Progress.FilesDone
		filesTotal = status.Progress.FilesTotal
	}
	_, err = tx.ExecContext(ctx,
		`INSERT INTO native_usage_sources
		   (source, state, last_refresh, warnings, files_done, files_total, updated_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT (source) DO UPDATE SET
		   state = excluded.state, last_refresh = excluded.last_refresh,
		   warnings = excluded.warnings, files_done = excluded.files_done,
		   files_total = excluded.files_total, updated_at = excluded.updated_at`,
		status.Source, status.State, nullableInt64(status.LastRefresh), string(encoded), filesDone, filesTotal, now)
	return err
}
