package workflow

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestWriteCallbackFileAt(t *testing.T) {
	dir := t.TempDir()
	fd, err := OpenDirNoFollow(dir)
	if err != nil {
		t.Fatalf("OpenDirNoFollow: %v", err)
	}
	defer func() { _ = unix.Close(fd) }()

	for _, name := range []string{"", ".", "..", "../outside", "a/b", "a\\b", "a\x00b"} {
		// An invalid descriptor exposes a lookup before name validation as EBADF.
		if err := WriteCallbackFileAt(-1, name, nil, 0); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("name %q with invalid descriptor returned %v", name, err)
		}
		if err := WriteCallbackFileAt(fd, name, nil, 0); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("name %q returned %v", name, err)
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 0 {
		t.Fatalf("directory after invalid names = %v, %v", entries, err)
	}
	if err := WriteCallbackFileAt(fd, "safe.line", []byte("payload\n"), 0); err != nil {
		t.Fatalf("safe write after invalid inputs: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "safe.line"))
	if err != nil || string(raw) != "payload\n" {
		t.Fatalf("safe write = %q, %v", raw, err)
	}
	info, err := os.Stat(filepath.Join(dir, "safe.line"))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("mode = %o, want 0600", info.Mode().Perm())
	}
}
