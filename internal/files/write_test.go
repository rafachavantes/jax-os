package files

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestWriteFileAtAtomicSuccess(t *testing.T) {
	base := t.TempDir()
	target := filepath.Join(base, "notes.txt")
	if err := os.WriteFile(target, []byte("old"), 0o640); err != nil {
		t.Fatal(err)
	}
	got, err := WriteFileAt(base, "notes.txt", []byte("new content"), sha256Hex([]byte("old")))
	if err != nil {
		t.Fatal(err)
	}
	if got != sha256Hex([]byte("new content")) {
		t.Fatalf("hash = %q", got)
	}
	data, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "new content" {
		t.Fatalf("content = %q", data)
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o640 {
		t.Fatalf("mode = %o", info.Mode().Perm())
	}
	entries, err := os.ReadDir(base)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("temp file leaked: %v", entries)
	}
}

func TestWriteFileAtContainedNormalization(t *testing.T) {
	base := t.TempDir()
	mustMkdir(t, filepath.Join(base, "project", "sub"))
	target := filepath.Join(base, "project", "README.md")
	mustWrite(t, target, "old")
	if _, err := WriteFileAt(base, "project/sub/../README.md", []byte("new"), sha256Hex([]byte("old"))); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(target)
	if err != nil || string(data) != "new" {
		t.Fatalf("content = %q, %v", data, err)
	}
}

func TestWriteFileAtRefusals(t *testing.T) {
	base := t.TempDir()
	mustWrite(t, filepath.Join(base, "README.md"), "old")

	if _, err := WriteFileAt(base, "", []byte("x"), "hash"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("empty rel err = %v", err)
	}
	if _, err := WriteFileAt(base, "README.md/", []byte("x"), "hash"); !errors.Is(err, syscall.ENOTDIR) {
		t.Fatalf("trailing slash err = %v", err)
	}
	if _, err := WriteFileAt(base, ".", []byte("x"), "hash"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("dot rel err = %v", err)
	}
	if _, err := WriteFileAt(base, "README.md", []byte("x"), sha256Hex([]byte("wrong"))); !errors.Is(err, ErrChangedOnDisk) {
		t.Fatalf("changed on disk err = %v", err)
	}
	data, _ := os.ReadFile(filepath.Join(base, "README.md"))
	if string(data) != "old" {
		t.Fatalf("file was modified on refusal: %q", data)
	}
	if _, err := WriteFileAt(base, "README.md", bytes.Repeat([]byte("a"), ReadCap+1), "hash"); err == nil {
		t.Fatal("oversize content must be rejected")
	}
	if _, err := WriteFileAt(base, "missing.txt", []byte("x"), "hash"); err == nil {
		t.Fatal("missing file must error")
	}
}

func TestWriteFileAtRefusesInRootSymlink(t *testing.T) {
	base := t.TempDir()
	realPath := filepath.Join(base, "real.txt")
	mustWrite(t, realPath, "real")
	linkPath := filepath.Join(base, "link.txt")
	if err := os.Symlink(realPath, linkPath); err != nil {
		t.Fatal(err)
	}
	mustMkdir(t, filepath.Join(base, "project", "sub"))
	if err := os.Symlink(realPath, filepath.Join(base, "project", "link.txt")); err != nil {
		t.Fatal(err)
	}

	if _, err := WriteFileAt(base, "link.txt", []byte("hijack"), sha256Hex([]byte("real"))); !errors.Is(err, ErrSymlinkSource) {
		t.Fatalf("err = %v", err)
	}
	if _, err := WriteFileAt(base, "project/sub/../link.txt", []byte("hijack"), sha256Hex([]byte("real"))); !errors.Is(err, ErrSymlinkSource) {
		t.Fatalf("normalized err = %v", err)
	}
	data, _ := os.ReadFile(realPath)
	if string(data) != "real" {
		t.Fatalf("real file was modified: %q", data)
	}
	if info, err := os.Lstat(linkPath); err != nil || info.Mode()&os.ModeSymlink == 0 {
		t.Fatal("symlink was replaced")
	}
}

func TestCreateEntryAt(t *testing.T) {
	base := t.TempDir()
	if err := CreateEntryAt(base, "", "dir", "folder"); err != nil {
		t.Fatal(err)
	}
	if err := CreateEntryAt(base, "", "file.txt", "file"); err != nil {
		t.Fatal(err)
	}
	if err := CreateEntryAt(base, "", "file.txt", "file"); !errors.Is(err, syscall.EEXIST) {
		t.Fatalf("collision err = %v", err)
	}
	if err := CreateEntryAt(base, "", "dir", "folder"); !errors.Is(err, syscall.EEXIST) {
		t.Fatalf("folder collision err = %v", err)
	}
	if err := os.Symlink(filepath.Join(base, "file.txt"), filepath.Join(base, "link")); err != nil {
		t.Fatal(err)
	}
	if err := CreateEntryAt(base, "", "link", "file"); !errors.Is(err, syscall.EEXIST) {
		t.Fatalf("symlink collision err = %v", err)
	}
	if err := CreateEntryAt(base, "", "..", "file"); !errors.Is(err, ErrBadName) {
		t.Fatalf("bad name err = %v", err)
	}
}

func TestUploadFileAt(t *testing.T) {
	base := t.TempDir()
	mustMkdir(t, filepath.Join(base, "sub"))
	if err := UploadFileAt(base, "sub", "up.txt", []byte("payload")); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(base, "sub", "up.txt"))
	if err != nil || string(data) != "payload" {
		t.Fatalf("content = %q, %v", data, err)
	}
	if err := UploadFileAt(base, "sub", "up.txt", []byte("again")); !errors.Is(err, syscall.EEXIST) {
		t.Fatalf("collision err = %v", err)
	}
	if err := UploadFileAt(base, "sub", "../up.txt", []byte("x")); !errors.Is(err, ErrBadName) {
		t.Fatalf("bad name err = %v", err)
	}
}

func TestRenameEntryAt(t *testing.T) {
	base := t.TempDir()
	mustMkdir(t, filepath.Join(base, "sub"))
	mustWrite(t, filepath.Join(base, "a.txt"), "a")

	if err := RenameEntryAt(base, "a.txt", "sub/a.txt"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(base, "sub", "a.txt")); err != nil {
		t.Fatal(err)
	}

	mustWrite(t, filepath.Join(base, "a.txt"), "second")
	if err := RenameEntryAt(base, "sub/../a.txt", "b.txt"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(base, "b.txt")); err != nil {
		t.Fatal(err)
	}

	mustWrite(t, filepath.Join(base, "c.txt"), "c")
	if err := RenameEntryAt(base, "b.txt", "c.txt"); !errors.Is(err, ErrDestExists) {
		t.Fatalf("existing dest err = %v", err)
	}
	if err := os.Symlink(filepath.Join(base, "sub"), filepath.Join(base, "link")); err != nil {
		t.Fatal(err)
	}
	if err := RenameEntryAt(base, "b.txt", "link"); !errors.Is(err, ErrDestExists) {
		t.Fatalf("symlink dest err = %v", err)
	}
	if err := RenameEntryAt(base, "", "x.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("root rename err = %v", err)
	}
	if err := RenameEntryAt(base, "b.txt", "sub/.."); !errors.Is(err, ErrBadName) {
		t.Fatalf("bad name err = %v", err)
	}
}
