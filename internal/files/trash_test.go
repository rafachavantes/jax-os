package files

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestCompactTimestamp(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	if got := CompactTimestamp(now); got != "20261203T100000Z" {
		t.Fatalf("got %q", got)
	}
	offset := time.FixedZone("BRT", -3*60*60)
	if got := CompactTimestamp(time.Date(2026, 12, 3, 7, 0, 0, 0, offset)); got != "20261203T100000Z" {
		t.Fatalf("offset got %q", got)
	}
}

func TestParseTrashRel(t *testing.T) {
	ts, rel, ok := ParseTrashRel(".jax-trash/20261203T100000Z/project/a.txt")
	if !ok || ts != "20261203T100000Z" || rel != "project/a.txt" {
		t.Fatalf("got %q %q %v", ts, rel, ok)
	}
	ts, rel, ok = ParseTrashRel(".jax-trash/20261203T100000Z-12/project/a.txt")
	if !ok || ts != "20261203T100000Z-12" || rel != "project/a.txt" {
		t.Fatalf("collision got %q %q %v", ts, rel, ok)
	}
	for _, invalid := range []string{
		".jax-trash/20261203T100000Z",
		".jax-trash/20261203T100000Z/",
		"other/20261203T100000Z/a.txt",
		".jax-trash/notatimestamp/a.txt",
		".jax-trash/20261203T100000Z-0/a.txt",
		".jax-trash/20261203T100000Z/../a.txt",
		".jax-trash/20261203T100000Z/a/../b",
	} {
		if _, _, ok := ParseTrashRel(invalid); ok {
			t.Fatalf("%q should be invalid", invalid)
		}
	}
}

func TestTrashEntryCollisions(t *testing.T) {
	base := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mustWrite(t, filepath.Join(base, "a.txt"), "one")
	first, err := TrashEntryAt(base, "a.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	if first.TrashRel != ".jax-trash/20261203T100000Z/a.txt" {
		t.Fatalf("first = %q", first.TrashRel)
	}
	if _, err := os.Stat(filepath.Join(base, first.TrashRel)); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(base, "a.txt"), "two")
	second, err := TrashEntryAt(base, "a.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	if second.TrashRel != ".jax-trash/20261203T100000Z-1/a.txt" {
		t.Fatalf("second = %q", second.TrashRel)
	}
	mustWrite(t, filepath.Join(base, "a.txt"), "three")
	third, err := TrashEntryAt(base, "a.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	if third.TrashRel != ".jax-trash/20261203T100000Z-2/a.txt" {
		t.Fatalf("third = %q", third.TrashRel)
	}
}

func TestTrashEntryOutwardSymlinkTrapCannotEscape(t *testing.T) {
	base := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mustMkdir(t, filepath.Join(base, "project", "cache"))
	mustWrite(t, filepath.Join(base, "project", "cache", "file.txt"), "first")
	first, err := TrashEntryAt(base, "project/cache/file.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	trashedDir := filepath.Join(base, TrashDir, "20261203T100000Z", "project", "cache")
	if err := os.RemoveAll(trashedDir); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(t.TempDir(), "outside")
	mustMkdir(t, outside)
	if err := os.Symlink(outside, trashedDir); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(base, "project", "cache", "file.txt"), "second")
	second, err := TrashEntryAt(base, "project/cache/file.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	if second.TrashRel != ".jax-trash/20261203T100000Z-1/project/cache/file.txt" {
		t.Fatalf("second = %q (first %q)", second.TrashRel, first.TrashRel)
	}
	if _, err := os.Stat(filepath.Join(base, second.TrashRel)); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(outside, "file.txt")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("escaped into outside dir: %v", err)
	}
}

func TestTrashEntryRefusals(t *testing.T) {
	base := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	outside := filepath.Join(t.TempDir(), "outside")
	mustMkdir(t, outside)
	if err := os.Symlink(outside, filepath.Join(base, TrashDir)); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(base, "a.txt"), "x")
	if _, err := TrashEntryAt(base, "a.txt", now); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("trash symlink err = %v", err)
	}

	base2 := t.TempDir()
	mustWrite(t, filepath.Join(base2, "real.txt"), "x")
	if err := os.Symlink(filepath.Join(base2, "real.txt"), filepath.Join(base2, "link.txt")); err != nil {
		t.Fatal(err)
	}
	if _, err := TrashEntryAt(base2, "link.txt", now); !errors.Is(err, ErrSymlinkSource) {
		t.Fatalf("source symlink err = %v", err)
	}
	if _, err := TrashEntryAt(base2, ".", now); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("dot err = %v", err)
	}
	if _, err := TrashEntryAt(base2, "missing.txt", now); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("missing err = %v", err)
	}
}

func TestRestoreTrashEntry(t *testing.T) {
	base := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mustWrite(t, filepath.Join(base, "a.txt"), "content")
	trashed, err := TrashEntryAt(base, "a.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	restored, err := RestoreTrashEntryAt(base, trashed.TrashRel)
	if err != nil {
		t.Fatal(err)
	}
	if restored.RestoredRel != "a.txt" {
		t.Fatalf("restored = %q", restored.RestoredRel)
	}
	data, err := os.ReadFile(filepath.Join(base, "a.txt"))
	if err != nil || string(data) != "content" {
		t.Fatalf("content = %q, %v", data, err)
	}

	mustWrite(t, filepath.Join(base, "b.txt"), "b")
	trashedB, err := TrashEntryAt(base, "b.txt", now)
	if err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(base, "b.txt"), "occupied")
	if _, err := RestoreTrashEntryAt(base, trashedB.TrashRel); !errors.Is(err, ErrDestExists) {
		t.Fatalf("occupied dest err = %v", err)
	}
	if _, err := RestoreTrashEntryAt(base, ".jax-trash/20261203T100000Z/nope.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("missing err = %v", err)
	}
	if _, err := RestoreTrashEntryAt(base, "a/b"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("invalid err = %v", err)
	}
}

func TestRestoreRefusesTrashSymlinks(t *testing.T) {
	base := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mustMkdir(t, filepath.Join(base, "live"))
	mustWrite(t, filepath.Join(base, "live", "target.txt"), "live")
	mustMkdir(t, filepath.Join(base, "d"))
	mustWrite(t, filepath.Join(base, "d", "file.txt"), "trashed")
	trashed, err := TrashEntryAt(base, "d", now)
	if err != nil {
		t.Fatal(err)
	}
	trashedDir := filepath.Join(base, TrashDir, "20261203T100000Z", "d")
	if err := os.RemoveAll(trashedDir); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(base, "live"), trashedDir); err != nil {
		t.Fatal(err)
	}
	if _, err := RestoreTrashEntryAt(base, trashed.TrashRel+"/target.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("intermediate symlink err = %v", err)
	}
	if _, err := os.Stat(filepath.Join(base, "live", "target.txt")); err != nil {
		t.Fatal("live file must stay untouched")
	}

	base2 := t.TempDir()
	mustMkdir(t, filepath.Join(base2, "e"))
	mustWrite(t, filepath.Join(base2, "e", "real.txt"), "x")
	trashedE, err := TrashEntryAt(base2, "e", now)
	if err != nil {
		t.Fatal(err)
	}
	trashedEDir := filepath.Join(base2, TrashDir, "20261203T100000Z", "e")
	mustWrite(t, filepath.Join(base2, "live.txt"), "live")
	if err := os.Symlink(filepath.Join(base2, "live.txt"), filepath.Join(trashedEDir, "link.txt")); err != nil {
		t.Fatal(err)
	}
	if _, err := RestoreTrashEntryAt(base2, trashedE.TrashRel+"/link.txt"); !errors.Is(err, ErrSymlinkSource) {
		t.Fatalf("leaf symlink err = %v", err)
	}
}

func TestSweepTrashAt(t *testing.T) {
	base := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	kept := CompactTimestamp(now.Add(-TrashTTL))
	expired := CompactTimestamp(now.Add(-TrashTTL - time.Second))
	mustMkdir(t, filepath.Join(base, TrashDir, kept))
	mustWrite(t, filepath.Join(base, TrashDir, kept, "child"), "keep")
	mustMkdir(t, filepath.Join(base, TrashDir, expired))
	mustWrite(t, filepath.Join(base, TrashDir, expired, "child"), "drop")

	got, err := SweepTrashAt(base, now)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].TrashRel != TrashDir+"/"+expired+"/child" {
		t.Fatalf("got %+v", got)
	}
	if got[0].AbsPath != filepath.Join(base, TrashDir, expired, "child") {
		t.Fatalf("abs = %q", got[0].AbsPath)
	}

	if err := RemoveExpiredTrashEntryAt(got[0].AbsPath); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(got[0].AbsPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("entry still exists")
	}
	if _, err := os.Stat(filepath.Join(base, TrashDir, kept, "child")); err != nil {
		t.Fatal("non-expired entry was removed")
	}

	empty, err := SweepTrashAt(t.TempDir(), now)
	if err != nil || len(empty) != 0 {
		t.Fatalf("missing trash = %+v, %v", empty, err)
	}
}
