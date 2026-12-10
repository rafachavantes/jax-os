package workflow

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestOpenDirNoFollowAndEnsureDirNoFollow(t *testing.T) {
	root := t.TempDir()
	realDir := filepath.Join(root, "a", "b")
	if err := os.MkdirAll(realDir, 0o700); err != nil {
		t.Fatal(err)
	}

	fd, err := OpenDirNoFollow(realDir)
	if err != nil {
		t.Fatalf("OpenDirNoFollow(realDir): %v", err)
	}
	_ = unix.Close(fd)

	if _, err := OpenDirNoFollow("relative/path"); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("OpenDirNoFollow(relative) err = %v, want ErrUnsafePath", err)
	}

	outside := t.TempDir()
	linkAnc := filepath.Join(root, "link-anc")
	if err := os.Symlink(outside, linkAnc); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenDirNoFollow(filepath.Join(linkAnc, "child")); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("OpenDirNoFollow through symlink ancestor err = %v, want ErrUnsafePath", err)
	}
	if _, err := EnsureDirNoFollow(filepath.Join(linkAnc, "newchild"), 0o700); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("EnsureDirNoFollow through symlink ancestor err = %v, want ErrUnsafePath", err)
	}
	if _, statErr := os.Stat(filepath.Join(outside, "newchild")); !os.IsNotExist(statErr) {
		t.Fatalf("EnsureDirNoFollow created dir through symlink: %v", statErr)
	}

	createdPath := filepath.Join(root, "fresh", "nested", "dir")
	createdFD, err := EnsureDirNoFollow(createdPath, 0o700)
	if err != nil {
		t.Fatalf("EnsureDirNoFollow(fresh): %v", err)
	}
	_ = unix.Close(createdFD)
	info, err := os.Lstat(createdPath)
	if err != nil || !info.IsDir() {
		t.Fatalf("created dir stat = %v, %v", info, err)
	}

	filePath := filepath.Join(root, "regular-file")
	if err := os.WriteFile(filePath, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := EnsureDirNoFollow(filepath.Join(filePath, "child"), 0o700); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("EnsureDirNoFollow through file err = %v, want ErrUnsafePath", err)
	}
}
