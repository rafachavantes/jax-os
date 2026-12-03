package db

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
)

func TestConcurrentWritersAndReaders(t *testing.T) {
	h := openTestHandle(t)
	ctx := testCtx()
	const writers = 4
	const readers = 4
	const iterations = 50

	var wg sync.WaitGroup
	errCh := make(chan error, writers+readers)
	for i := 0; i < writers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < iterations; j++ {
				err := h.Writer().WriteTx(ctx, func(tx *Tx) error {
					var count int
					if err := tx.QueryRowContext(ctx, "SELECT COUNT(*) FROM mutations").Scan(&count); err != nil {
						return err
					}
					_, err := tx.ExecContext(ctx,
						"INSERT INTO mutations (ts, kind, ok, error, payload) VALUES (?, ?, ?, ?, ?)",
						"2026-12-03T00:00:00.000Z", "concurrency-test", 1, nil, "{}")
					return err
				})
				if err != nil {
					errCh <- err
					return
				}
			}
		}()
	}
	for i := 0; i < readers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < iterations; j++ {
				err := h.Reader().query(ctx, func(conn *sql.Conn) error {
					var count int
					return conn.QueryRowContext(ctx, "SELECT COUNT(*) FROM mutations").Scan(&count)
				})
				if err != nil {
					errCh <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent op: %v", err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != writers*iterations {
		t.Fatalf("mutation count = %d, want %d", got, writers*iterations)
	}
}

func seedSchema(t *testing.T, path string, upTo int) {
	t.Helper()
	db, err := sql.Open("sqlite", fileDSN(path, "_pragma=busy_timeout(5000)"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()
	for i := 0; i < upTo; i++ {
		if _, err := db.ExecContext(testCtx(), migrations[i]); err != nil {
			t.Fatalf("seed migration %d: %v", i+1, err)
		}
	}
	if _, err := db.ExecContext(testCtx(), fmt.Sprintf("PRAGMA user_version = %d", upTo)); err != nil {
		t.Fatal(err)
	}
}

func TestConcurrentOpenMigrationRace(t *testing.T) {
	for _, tc := range []struct {
		name string
		seed int
	}{
		{"fresh", 0},
		{"partially migrated v3", 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "jaxos.db")
			if tc.seed > 0 {
				seedSchema(t, path, tc.seed)
			}
			const openers = 2
			handles := make([]*DbHandle, openers)
			errs := make([]error, openers)
			var wg sync.WaitGroup
			for i := 0; i < openers; i++ {
				wg.Add(1)
				go func(i int) {
					defer wg.Done()
					handles[i], errs[i] = OpenFile(testCtx(), path)
				}(i)
			}
			wg.Wait()
			defer func() {
				for _, h := range handles {
					if h != nil {
						_ = h.Close()
					}
				}
			}()
			for i, err := range errs {
				if err != nil {
					t.Fatalf("opener %d: %v", i, err)
				}
			}
			for i, h := range handles {
				if h == nil {
					t.Fatalf("opener %d nil handle", i)
				}
				v, err := h.Reader().SchemaVersion(testCtx())
				if err != nil || v != SchemaVersion {
					t.Fatalf("opener %d version=%d err=%v", i, v, err)
				}
			}
		})
	}
}

func TestWriteTxRollback(t *testing.T) {
	insert := func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			"INSERT INTO mutations (ts, kind, ok, error, payload) VALUES (?, ?, ?, ?, ?)",
			"2026-12-03T00:00:00.000Z", "rollback-test", 1, nil, "{}")
		return err
	}

	t.Run("error return", func(t *testing.T) {
		h := openTestHandle(t)
		err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			if err := insert(tx); err != nil {
				return err
			}
			return errors.New("boom")
		})
		if err == nil {
			t.Fatal("expected error")
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 0 {
			t.Fatalf("row not rolled back: %d", got)
		}
		if err := h.Writer().WriteTx(testCtx(), insert); err != nil {
			t.Fatalf("subsequent write: %v", err)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 1 {
			t.Fatalf("subsequent write count = %d", got)
		}
	})

	t.Run("panic", func(t *testing.T) {
		h := openTestHandle(t)
		func() {
			defer func() {
				if recover() == nil {
					t.Fatal("expected panic")
				}
			}()
			_ = h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
				if err := insert(tx); err != nil {
					return err
				}
				panic("kaboom")
			})
		}()
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 0 {
			t.Fatalf("row not rolled back: %d", got)
		}
		if err := h.Writer().WriteTx(testCtx(), insert); err != nil {
			t.Fatalf("subsequent write: %v", err)
		}
	})

	t.Run("cancelled context", func(t *testing.T) {
		h := openTestHandle(t)
		ctx, cancel := context.WithCancel(testCtx())
		err := h.Writer().WriteTx(ctx, func(tx *Tx) error {
			if err := insert(tx); err != nil {
				return err
			}
			cancel()
			return ctx.Err()
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v", err)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 0 {
			t.Fatalf("row not rolled back: %d", got)
		}
		if err := h.Writer().WriteTx(testCtx(), insert); err != nil {
			t.Fatalf("subsequent write on same writer: %v", err)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 1 {
			t.Fatalf("subsequent write count = %d", got)
		}
	})
}
