package files

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// GitStatus is the per-entry tint computed from git porcelain output.
type GitStatus string

const (
	GitAdded     GitStatus = "added"
	GitModified  GitStatus = "modified"
	GitDeleted   GitStatus = "deleted"
	GitUntracked GitStatus = "untracked"
)

// DirEntry is one row of a directory listing.
type DirEntry struct {
	Name      string     `json:"name"`
	IsDir     bool       `json:"isDir"`
	Mtime     string     `json:"mtime"`
	Size      *int64     `json:"size,omitempty"`
	GitStatus *GitStatus `json:"gitStatus"`
}

// TreeListing is the tree route payload; both slices are always non-nil.
type TreeListing struct {
	Dirs  []DirEntry `json:"dirs"`
	Files []DirEntry `json:"files"`
}

var gitPriority = map[GitStatus]int{
	GitModified:  3,
	GitAdded:     2,
	GitDeleted:   1,
	GitUntracked: 0,
}

func classifyGitStatus(code string) GitStatus {
	if code == "??" {
		return GitUntracked
	}
	if strings.Contains(code, "A") {
		return GitAdded
	}
	if strings.Contains(code, "D") {
		return GitDeleted
	}
	return GitModified
}

// ParseGitStatusPorcelain maps `git status --porcelain=v1` output onto the
// immediate child name (first path segment), keeping the highest-priority
// status per segment.
func ParseGitStatusPorcelain(raw string) map[string]GitStatus {
	result := make(map[string]GitStatus)
	for _, line := range strings.Split(raw, "\n") {
		if len(line) < 4 {
			continue
		}
		code := line[:2]
		rest := line[3:]
		if strings.ContainsAny(code, "RC") {
			if arrow := strings.Index(rest, " -> "); arrow >= 0 {
				rest = rest[arrow+4:]
			}
		}
		path := strings.TrimSuffix(rest, "/")
		segment := strings.SplitN(path, "/", 2)[0]
		if segment == "" {
			continue
		}
		status := classifyGitStatus(code)
		existing, seen := result[segment]
		if !seen || gitPriority[status] > gitPriority[existing] {
			result[segment] = status
		}
	}
	return result
}

// cappedBuffer aborts the command once more than cap bytes have been written.
type cappedBuffer struct {
	buf bytes.Buffer
	cap int
}

func (b *cappedBuffer) Write(p []byte) (int, error) {
	if b.buf.Len()+len(p) > b.cap {
		return 0, errors.New("output cap exceeded")
	}
	return b.buf.Write(p)
}

// GitStatusForDir runs git status in absDir with a 3s timeout and a 1 MiB
// output cap; every failure degrades to nil.
func GitStatusForDir(ctx context.Context, absDir string) map[string]GitStatus {
	runCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "git", "status", "--porcelain=v1", "--untracked-files=normal", ".")
	cmd.Dir = absDir
	out := &cappedBuffer{cap: 1024 * 1024}
	cmd.Stdout = out
	if err := cmd.Run(); err != nil {
		return nil
	}
	return ParseGitStatusPorcelain(out.buf.String())
}

// ListDirAt resolves and lists a directory, tinting entries with git status.
// Symlinks (even symlinks to directories) always land in Files.
func ListDirAt(ctx context.Context, base, rel string) (TreeListing, error) {
	absDir, err := ResolveWithin(base, rel)
	if err != nil {
		return TreeListing{}, err
	}
	gitMap := GitStatusForDir(ctx, absDir)
	entries, err := os.ReadDir(absDir)
	if err != nil {
		return TreeListing{}, err
	}
	listing := TreeListing{Dirs: []DirEntry{}, Files: []DirEntry{}}
	for _, entry := range entries {
		abs := filepath.Join(absDir, entry.Name())
		info, err := os.Lstat(abs)
		if err != nil {
			continue
		}
		status := gitMap[entry.Name()]
		item := DirEntry{Name: entry.Name(), Mtime: core.FormatTS(info.ModTime())}
		if status != "" {
			item.GitStatus = &status
		}
		if info.Mode()&os.ModeSymlink != 0 {
			size := info.Size()
			item.IsDir = false
			item.Size = &size
			listing.Files = append(listing.Files, item)
			continue
		}
		if info.IsDir() {
			if _, excluded := Excludes[entry.Name()]; excluded {
				continue
			}
			item.IsDir = true
			listing.Dirs = append(listing.Dirs, item)
			continue
		}
		size := info.Size()
		item.IsDir = false
		item.Size = &size
		listing.Files = append(listing.Files, item)
	}
	byName := func(a, b DirEntry) bool { return strings.Compare(a.Name, b.Name) < 0 }
	sort.SliceStable(listing.Dirs, func(i, j int) bool { return byName(listing.Dirs[i], listing.Dirs[j]) })
	sort.SliceStable(listing.Files, func(i, j int) bool { return byName(listing.Files[i], listing.Files[j]) })
	return listing, nil
}
