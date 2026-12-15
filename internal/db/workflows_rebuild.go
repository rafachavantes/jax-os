package db

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	sqliteDriver "modernc.org/sqlite"
)

var (
	ErrRebuildDatabaseMissing = errors.New("rebuild refused: database missing")
	ErrRebuildSchema          = errors.New("rebuild refused: schema version unsupported")
	ErrRebuildExclusive       = errors.New("rebuild refused: exclusive lock unavailable")
	ErrRebuildBusy            = errors.New("rebuild refused: database busy")
	ErrRebuildFailed          = errors.New("rebuild failed")
)

type RebuildWorkflowCounts struct {
	Runs     int
	Sessions int
}

func mapRebuildError(err error) error {
	if err == nil {
		return nil
	}
	for _, known := range []error{
		ErrRebuildDatabaseMissing, ErrRebuildSchema, ErrRebuildExclusive, ErrRebuildBusy, ErrRebuildFailed,
	} {
		if errors.Is(err, known) {
			return known
		}
	}
	var sqliteErr *sqliteDriver.Error
	if errors.As(err, &sqliteErr) {
		code := sqliteErr.Code() & 0xff
		if code == 5 || code == 6 {
			return ErrRebuildBusy
		}
	}
	return ErrRebuildFailed
}

// RebuildWorkflowState replaces only derived workflow projections in one
// exclusive transaction against an existing schema-21 database.
func RebuildWorkflowState(ctx context.Context, dbPath string, now time.Time) (RebuildWorkflowCounts, error) {
	if dbPath == "" {
		return RebuildWorkflowCounts{}, ErrRebuildDatabaseMissing
	}
	abs, err := filepath.Abs(dbPath)
	if err != nil {
		return RebuildWorkflowCounts{}, ErrRebuildFailed
	}
	info, err := os.Stat(abs)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return RebuildWorkflowCounts{}, ErrRebuildDatabaseMissing
		}
		return RebuildWorkflowCounts{}, ErrRebuildFailed
	}
	if !info.Mode().IsRegular() {
		return RebuildWorkflowCounts{}, ErrRebuildDatabaseMissing
	}
	writer, err := openWriter(fileDSN(abs, "mode=rw&_pragma=busy_timeout(0)&_pragma=locking_mode(EXCLUSIVE)"))
	if err != nil {
		return RebuildWorkflowCounts{}, mapRebuildError(err)
	}
	defer func() { _ = writer.db.Close() }()

	var counts RebuildWorkflowCounts
	err = writer.WriteTx(ctx, func(tx *Tx) error {
		var lockingMode string
		if err := tx.QueryRowContext(ctx, "PRAGMA locking_mode").Scan(&lockingMode); err != nil {
			return err
		}
		if !strings.EqualFold(lockingMode, "exclusive") {
			return ErrRebuildExclusive
		}
		var version int
		if err := tx.QueryRowContext(ctx, "PRAGMA user_version").Scan(&version); err != nil {
			return err
		}
		if version != SchemaVersion {
			return ErrRebuildSchema
		}
		rebuilt, err := rebuildWorkflowStateTx(ctx, tx)
		if err != nil {
			return err
		}
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"kind": "workflow-rebuild", "ok": true, "runs": rebuilt.Runs, "sessions": rebuilt.Sessions,
		}, now); err != nil {
			return err
		}
		counts = rebuilt
		return nil
	})
	if err != nil {
		return RebuildWorkflowCounts{}, mapRebuildError(err)
	}
	return counts, nil
}
