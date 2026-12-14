package db

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sync"
	"time"

	sqliteDriver "modernc.org/sqlite"

	"github.com/rafachavantes/jax-os/internal/core"
)

// Tx is the opaque transaction handle passed to WriteTx callbacks. It never
// exposes the underlying *sql.DB or BeginTx, preventing deferred transactions
// and mutex re-entrancy.
type Tx struct {
	conn *sql.Conn
}

func (t *Tx) ExecContext(ctx context.Context, query string, args ...any) (sql.Result, error) {
	return t.conn.ExecContext(ctx, query, args...)
}

func (t *Tx) QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error) {
	return t.conn.QueryContext(ctx, query, args...)
}

func (t *Tx) QueryRowContext(ctx context.Context, query string, args ...any) *sql.Row {
	return t.conn.QueryRowContext(ctx, query, args...)
}

// DbWriter serializes every write through one connection and an explicit
// BEGIN IMMEDIATE transaction.
type DbWriter struct {
	mu                   sync.Mutex
	db                   *sql.DB
	BeforeBeginImmediate func()
	TraceWrite           func(context.Context, string)
}

func (w *DbWriter) WriteTx(ctx context.Context, fn func(*Tx) error) error {
	if w.TraceWrite != nil {
		w.TraceWrite(ctx, "before-lock")
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.TraceWrite != nil {
		w.TraceWrite(ctx, "after-lock")
	}

	conn, err := w.db.Conn(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = conn.Close() }()

	if w.BeforeBeginImmediate != nil {
		w.BeforeBeginImmediate()
	}
	if w.TraceWrite != nil {
		w.TraceWrite(ctx, "before-begin")
	}
	if _, err := conn.ExecContext(context.Background(), "BEGIN IMMEDIATE"); err != nil {
		return err
	}
	committed := false
	defer func() {
		if !committed {
			// Rollback must survive a cancelled caller context.
			_, _ = conn.ExecContext(context.Background(), "ROLLBACK")
			if w.TraceWrite != nil {
				w.TraceWrite(ctx, "rolled-back")
			}
		}
	}()

	if err := fn(&Tx{conn: conn}); err != nil {
		return err
	}
	if _, err := conn.ExecContext(context.Background(), "COMMIT"); err != nil {
		return err
	}
	committed = true
	if w.TraceWrite != nil {
		w.TraceWrite(ctx, "committed")
	}
	return nil
}

func (w *DbWriter) probeRead(ctx context.Context, fn func(*sql.Conn) error) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	conn, err := w.db.Conn(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = conn.Close() }()
	return fn(conn)
}

// DbReader is opaque: a readonly WAL pool for file-backed DBs, or the
// writer's single connection for OpenInMemory.
type DbReader struct {
	pool    *sql.DB
	writer  *DbWriter
	onQuery func(string)
}

func (r *DbReader) query(ctx context.Context, fn func(*sql.Conn) error) error {
	if r.pool == nil {
		r.writer.mu.Lock()
		defer r.writer.mu.Unlock()
		conn, err := r.writer.db.Conn(ctx)
		if err != nil {
			return err
		}
		defer func() { _ = conn.Close() }()
		return fn(conn)
	}
	conn, err := r.pool.Conn(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = conn.Close() }()
	return fn(conn)
}

func (r *DbReader) SchemaVersion(ctx context.Context) (int, error) {
	var version int
	err := r.query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, "PRAGMA user_version").Scan(&version)
	})
	return version, err
}

// DbHandle couples the single writer with its reader pool.
type DbHandle struct {
	writer *DbWriter
	reader *DbReader
	path   string
}

func (h *DbHandle) Writer() *DbWriter { return h.writer }
func (h *DbHandle) Reader() *DbReader { return h.reader }

// Path returns the absolute SQLite file path, or "" for in-memory handles.
func (h *DbHandle) Path() string {
	if h == nil {
		return ""
	}
	return h.path
}

func (h *DbHandle) Close() error {
	var first error
	if h.reader != nil && h.reader.pool != nil {
		if err := h.reader.pool.Close(); err != nil {
			first = err
		}
	}
	if h.writer != nil && h.writer.db != nil {
		if err := h.writer.db.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

func fileDSN(path, rawQuery string) string {
	return (&url.URL{Scheme: "file", Path: path, RawQuery: rawQuery}).String()
}

// enableWAL switches a file DB to WAL. A concurrent journal-mode switch can
// return SQLITE_BUSY without invoking SQLite's busy handler, so retry briefly.
func enableWAL(ctx context.Context, db *sql.DB) error {
	deadline := time.Now().Add(5 * time.Second)
	for {
		_, err := db.ExecContext(ctx, "PRAGMA journal_mode = WAL")
		if err == nil {
			return nil
		}
		var sqliteErr *sqliteDriver.Error
		if !errors.As(err, &sqliteErr) || sqliteErr.Code()&0xff != 5 || time.Now().After(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(25 * time.Millisecond):
		}
	}
}

func openWriter(dsn string) (*DbWriter, error) {
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, err
	}
	conn.SetMaxOpenConns(1)
	conn.SetMaxIdleConns(1)
	return &DbWriter{db: conn}, nil
}

// OpenFile opens (and migrates) a file-backed database, then opens the
// readonly reader pool.
func OpenFile(ctx context.Context, path string) (*DbHandle, error) {
	return OpenFileWithBusyTimeout(ctx, path, 5*time.Second)
}

// OpenFileWithBusyTimeout is OpenFile with an explicit SQLite busy timeout on
// both the writer and the readonly reader pool.
func OpenFileWithBusyTimeout(ctx context.Context, path string, timeout time.Duration) (*DbHandle, error) {
	ms := max(timeout.Milliseconds(), 0)
	busyPragma := fmt.Sprintf("_pragma=busy_timeout(%d)", ms)
	absPath, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	writer, err := openWriter(fileDSN(absPath, busyPragma))
	if err != nil {
		return nil, err
	}
	if err := enableWAL(ctx, writer.db); err != nil {
		_ = writer.db.Close()
		return nil, err
	}
	if err := Migrate(ctx, writer); err != nil {
		_ = writer.db.Close()
		return nil, err
	}
	pool, err := sql.Open("sqlite", fileDSN(absPath, "mode=ro&"+busyPragma))
	if err != nil {
		_ = writer.db.Close()
		return nil, err
	}
	pool.SetMaxOpenConns(4)
	pool.SetMaxIdleConns(4)
	return &DbHandle{writer: writer, reader: &DbReader{pool: pool}, path: absPath}, nil
}

// OpenInMemory opens a private in-memory database; reads serialize on the
// same single connection as writes.
func OpenInMemory(ctx context.Context) (*DbHandle, error) {
	writer, err := openWriter(":memory:")
	if err != nil {
		return nil, err
	}
	if err := Migrate(ctx, writer); err != nil {
		_ = writer.db.Close()
		return nil, err
	}
	return &DbHandle{writer: writer, reader: &DbReader{writer: writer}}, nil
}

// OpenHome opens $JAXOS_HOME/jaxos.db and runs the Wave 1 coexistence-safe
// startup hooks. AbandonInjectingAnswers is intentionally NOT called while
// Next.js still owns live answer delivery.
func OpenHome(ctx context.Context, jaxosHome, userHome, templatesDir string) (*DbHandle, error) {
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		return nil, err
	}
	h, err := OpenFile(ctx, filepath.Join(jaxosHome, "jaxos.db"))
	if err != nil {
		return nil, err
	}
	if err := ImportMutationsLog(ctx, h.Writer(), filepath.Join(jaxosHome, "mutations.log")); err != nil {
		_ = h.Close()
		return nil, err
	}
	starterFn := func() (core.RuleDocs, error) {
		if templatesDir != "" {
			return ReadStarterRuleDocsFromDir(templatesDir)
		}
		return ReadEmbeddedStarterRuleDocs()
	}
	readSources := func() (SeedSources, error) {
		starter, err := starterFn()
		if err != nil {
			return SeedSources{}, err
		}
		claudeRaw, codexRaw, err := ReadLegacyRuleFiles(userHome, os.Getenv("CLAUDE_CONFIG_DIR"), os.Getenv("CODEX_HOME"))
		if err != nil {
			return SeedSources{}, err
		}
		return SeedSources{Starter: starter, ClaudeRaw: claudeRaw, CodexRaw: codexRaw}, nil
	}
	if err := SeedRuleDocsIfNeeded(ctx, h.Writer(), readSources, starterFn); err != nil {
		_ = h.Close()
		return nil, err
	}
	return h, nil
}
