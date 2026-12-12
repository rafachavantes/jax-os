package db

import (
	"context"
	"path/filepath"
	"testing"
)

func TestDbHandlePath(t *testing.T) {
	ctx := context.Background()
	mem, err := OpenInMemory(ctx)
	if err != nil {
		t.Fatalf("OpenInMemory: %v", err)
	}
	defer func() { _ = mem.Close() }()
	if got := mem.Path(); got != "" {
		t.Fatalf("in-memory Path() = %q, want empty", got)
	}

	dbPath := filepath.Join(t.TempDir(), "jaxos.db")
	fileDB, err := OpenFile(ctx, dbPath)
	if err != nil {
		t.Fatalf("OpenFile: %v", err)
	}
	defer func() { _ = fileDB.Close() }()
	absWant, err := filepath.Abs(dbPath)
	if err != nil {
		t.Fatalf("Abs: %v", err)
	}
	if got := fileDB.Path(); got != absWant {
		t.Fatalf("file Path() = %q, want %q", got, absWant)
	}
}
