package files

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"testing"
)

func TestParseGitStatusPorcelain(t *testing.T) {
	raw := " M modified.txt\n" +
		"?? new.txt\n" +
		"A  added.txt\n" +
		" D deleted.txt\n" +
		"R  old.txt -> renamed.txt\n" +
		"?? dir/\n" +
		" M project/src/main.ts\n" +
		"?? x\n" +
		" M x/other.ts\n"
	got := ParseGitStatusPorcelain(raw)
	want := map[string]GitStatus{
		"modified.txt": GitModified,
		"new.txt":      GitUntracked,
		"added.txt":    GitAdded,
		"deleted.txt":  GitDeleted,
		"renamed.txt":  GitModified,
		"dir":          GitUntracked,
		"project":      GitModified,
		"x":            GitModified,
	}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for name, status := range want {
		if got[name] != status {
			t.Fatalf("%s = %q, want %q (all: %v)", name, got[name], status, got)
		}
	}
	if _, ok := got["old.txt"]; ok {
		t.Fatal("rename source must not be keyed")
	}
}

func TestListDirAt(t *testing.T) {
	root := t.TempDir()
	mustMkdir(t, filepath.Join(root, "src"))
	mustMkdir(t, filepath.Join(root, "node_modules"))
	mustWrite(t, filepath.Join(root, "b.txt"), "bb")
	mustWrite(t, filepath.Join(root, "A.txt"), "a")
	mustWrite(t, filepath.Join(root, "a.txt"), "a")
	if err := os.Symlink(filepath.Join(root, "src"), filepath.Join(root, "linkdir")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(root, "missing"), filepath.Join(root, "dangling")); err != nil {
		t.Fatal(err)
	}

	listing, err := ListDirAt(context.Background(), root, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(listing.Dirs) != 1 || listing.Dirs[0].Name != "src" || !listing.Dirs[0].IsDir {
		t.Fatalf("dirs = %+v", listing.Dirs)
	}
	var names []string
	for _, file := range listing.Files {
		names = append(names, file.Name)
		if file.IsDir {
			t.Fatalf("%s must not be a dir entry", file.Name)
		}
	}
	sorted := append([]string{}, names...)
	sort.Strings(sorted)
	if len(names) != len(sorted) {
		t.Fatalf("names = %v", names)
	}
	if names[0] != "A.txt" || names[1] != "a.txt" || names[2] != "b.txt" || names[3] != "dangling" || names[4] != "linkdir" {
		t.Fatalf("byte-order sort mismatch: %v", names)
	}
	if listing.Files[4].Size == nil || *listing.Files[4].Size != int64(len(filepath.Join(root, "src"))) {
		t.Fatalf("symlink size = %v", listing.Files[4].Size)
	}
	if listing.Files[3].Size == nil {
		t.Fatal("dangling symlink must carry a size")
	}
	for _, entry := range append(listing.Dirs, listing.Files...) {
		if len(entry.Mtime) != 24 || entry.Mtime[23] != 'Z' {
			t.Fatalf("mtime = %q", entry.Mtime)
		}
	}

	empty := t.TempDir()
	emptyListing, err := ListDirAt(context.Background(), empty, "")
	if err != nil {
		t.Fatal(err)
	}
	if emptyListing.Dirs == nil || emptyListing.Files == nil {
		t.Fatal("empty listings must be non-nil slices")
	}
}

func TestGitStatusForDir(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git unavailable")
	}
	repo := t.TempDir()
	if out, err := exec.Command("git", "-C", repo, "init", "-q").CombinedOutput(); err != nil {
		t.Fatalf("git init: %v %s", err, out)
	}
	mustWrite(t, filepath.Join(repo, "a.txt"), "x")
	got := GitStatusForDir(context.Background(), repo)
	if got["a.txt"] != GitUntracked {
		t.Fatalf("status = %v", got)
	}
	if nonRepo := GitStatusForDir(context.Background(), t.TempDir()); nonRepo != nil {
		t.Fatalf("non-repo = %v", nonRepo)
	}
}
