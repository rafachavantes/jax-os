package db

import (
	"context"
	"database/sql"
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
