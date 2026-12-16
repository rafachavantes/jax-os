package db

import (
	"context"
	"database/sql"
	"encoding/json"
)

// hubSnapshot runs the hub's batched reads on one SQLite read snapshot.
// Each statement records the query once and closes its rows before another
// statement starts.
type hubSnapshot struct {
	ctx     context.Context
	tx      *sql.Tx
	onQuery func(string)
}

func withHubSnapshot(ctx context.Context, reader *DbReader, fn func(*hubSnapshot) error) error {
	onQuery := reader.onQuery
	return reader.snapshot(ctx, func(tx *sql.Tx) error {
		return fn(&hubSnapshot{ctx: ctx, tx: tx, onQuery: onQuery})
	})
}

func (s *hubSnapshot) queryRows(query string, args []any, scan func(*sql.Rows) error) error {
	if s.onQuery != nil {
		s.onQuery(query)
	}
	rows, err := s.tx.QueryContext(s.ctx, query, args...)
	if err != nil {
		return err
	}
	scanErr := scan(rows)
	rowsErr := rows.Err()
	closeErr := rows.Close()
	if scanErr != nil {
		return scanErr
	}
	if rowsErr != nil {
		return rowsErr
	}
	return closeErr
}

func hubJSONList[T any](values []T) (string, error) {
	encoded, err := json.Marshal(values)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

func hubJSONRecords(records []map[string]any) (string, error) {
	encoded, err := json.Marshal(records)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}
