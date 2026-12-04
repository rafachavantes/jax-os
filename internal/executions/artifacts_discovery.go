package executions

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/host"
)

type discoveredRoot struct {
	Abs string
	Rel string
}

type rootCacheEntry struct {
	At    time.Time
	Roots map[string][]discoveredRoot
}

var (
	rootCacheMu sync.Mutex
	rootCache   = make(map[string]rootCacheEntry)
)

const rootCacheTTL = 10 * time.Second

type scanLimits struct {
	MaxEntries    int
	MaxCandidates int
	MaxDepth      int
}

var defaultScanLimits = scanLimits{MaxEntries: 10_000, MaxCandidates: 512, MaxDepth: 2}

type dirEntry struct {
	Name           string
	IsDirectory    bool
	IsSymbolicLink bool
}

func listEntries(dir string, budget BudgetLike, limits scanLimits, entries *int) ([]dirEntry, error) {
	handle, err := os.Open(dir)
	if err != nil {
		return nil, err
	}
	defer func() { _ = handle.Close() }()
	out := make([]dirEntry, 0)
	for {
		names, err := handle.Readdirnames(256)
		for _, name := range names {
			if budget.Expired() {
				return nil, &BudgetError{Reason: "deadline"}
			}
			*entries++
			if *entries > limits.MaxEntries {
				return nil, &BudgetError{Reason: "deadline"}
			}
			info, err := os.Lstat(filepath.Join(dir, name))
			if err != nil {
				continue
			}
			out = append(out, dirEntry{Name: name, IsDirectory: info.IsDir(), IsSymbolicLink: info.Mode()&os.ModeSymlink != 0})
		}
		if errors.Is(err, io.EOF) {
			return out, nil
		}
		if err != nil {
			return nil, err
		}
	}
}

func entryPresentStatus(path string) (bool, bool) {
	_, err := os.Lstat(path)
	if err == nil {
		return true, true
	}
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, unix.ENOTDIR) {
		return false, true
	}
	return false, false
}

func statusMDValue(projectDir, raw string) bool {
	_, ok := host.ParseStatusMd(raw)
	return ok
}

func discoverRoots(root string, budget BudgetLike, limits scanLimits, deps ArtifactDeps) (map[string][]discoveredRoot, bool) {
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	fsTimeout := deps.FsTimeout
	if fsTimeout <= 0 {
		fsTimeout = 250 * time.Millisecond
	}
	rootCanonical, err := canonicalize(root)
	if err != nil {
		return nil, false
	}
	rootCacheMu.Lock()
	cached, ok := rootCache[rootCanonical]
	rootCacheMu.Unlock()
	if ok && time.Since(cached.At) < rootCacheTTL {
		return cached.Roots, true
	}
	entries := 0
	deadline := time.Now().Add(fsTimeout * 4)
	type depthOneEntry struct{ abs, rel, dir string }
	depthOne := make([]depthOneEntry, 0)
	candidates := make([]depthOneEntry, 0)
	rootEntries, err := listEntries(root, budget, limits, &entries)
	if err != nil {
		return nil, false
	}
	for _, entry := range rootEntries {
		if budget.Expired() || time.Now().After(deadline) {
			return nil, false
		}
		if !entry.IsDirectory || entry.IsSymbolicLink {
			continue
		}
		abs := filepath.Join(root, entry.Name)
		if host.IsLinkedWorktree(abs) {
			continue
		}
		item := depthOneEntry{abs: abs, rel: entry.Name, dir: entry.Name}
		depthOne = append(depthOne, item)
		candidates = append(candidates, item)
	}
	for _, parent := range depthOne {
		if budget.Expired() || time.Now().After(deadline) {
			return nil, false
		}
		children, err := listEntries(parent.abs, budget, limits, &entries)
		if err != nil {
			return nil, false
		}
		for _, entry := range children {
			if budget.Expired() {
				return nil, false
			}
			if !entry.IsDirectory || entry.IsSymbolicLink {
				continue
			}
			abs := filepath.Join(parent.abs, entry.Name)
			if host.IsLinkedWorktree(abs) {
				continue
			}
			if len(candidates) >= limits.MaxCandidates {
				return nil, false
			}
			candidates = append(candidates, depthOneEntry{abs: abs, rel: parent.rel + "/" + entry.Name, dir: entry.Name})
		}
	}
	if len(candidates) > limits.MaxCandidates {
		return nil, false
	}
	type evaluated struct {
		candidate depthOneEntry
		owner     bool
		uncertain bool
	}
	results := make([]evaluated, 0, len(candidates))
	for _, candidate := range candidates {
		if budget.Expired() {
			return nil, false
		}
		gitPresent, gitKnown := entryPresentStatus(filepath.Join(candidate.abs, ".git"))
		owner := gitPresent
		uncertain := !gitKnown
		if !owner && !uncertain {
			statusPresent, statusKnown := entryPresentStatus(filepath.Join(candidate.abs, ".jax-os", "status.md"))
			if !statusKnown {
				uncertain = true
			} else if statusPresent {
				candCanonical, err := canonicalize(candidate.abs)
				if err != nil || !containedPath(rootCanonical, candCanonical) {
					uncertain = true
				} else {
					data, _, err := readBoundedFileInside(filepath.Join(candidate.abs, ".jax-os", "status.md"), candCanonical, 256*1024, canonicalize)
					if err != nil {
						uncertain = true
					} else {
						owner = statusMDValue(candidate.dir, string(data))
					}
				}
			}
		}
		results = append(results, evaluated{candidate: candidate, owner: owner, uncertain: uncertain})
	}
	type info struct {
		owned     []discoveredRoot
		uncertain bool
	}
	byDir := make(map[string]info)
	for _, result := range results {
		current := byDir[result.candidate.dir]
		if result.uncertain {
			current.uncertain = true
		} else if result.owner {
			current.owned = append(current.owned, discoveredRoot{Abs: result.candidate.abs, Rel: result.candidate.rel})
		}
		byDir[result.candidate.dir] = current
	}
	roots := make(map[string][]discoveredRoot)
	for dir, value := range byDir {
		if value.uncertain || len(value.owned) == 0 || !projectLabelRe.MatchString(dir) {
			continue
		}
		roots[dir] = value.owned
	}
	rootCacheMu.Lock()
	rootCache[rootCanonical] = rootCacheEntry{At: time.Now(), Roots: roots}
	rootCacheMu.Unlock()
	return roots, true
}
