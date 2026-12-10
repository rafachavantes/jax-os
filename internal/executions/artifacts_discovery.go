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
	At        time.Time
	Roots     map[string][]discoveredRoot
	Uncertain map[string]bool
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

var discoveryDepthTwoExcludes = map[string]bool{
	"node_modules": true,
	".git":         true,
	".next":        true,
	"dist":         true,
	"build":        true,
	".jax-trash":   true,
	".local":       true,
	".jax-os":      true,
}

type dirEntry struct {
	Name           string
	IsDirectory    bool
	IsSymbolicLink bool
}

func listEntries(dir string, budget BudgetLike, fsTimeout time.Duration, limits scanLimits, entries *int) ([]dirEntry, error) {
	if err := budget.Check(); err != nil {
		return nil, err
	}
	baseCount := *entries
	out, err := runBudgeted(budget, fsTimeout, func() ([]dirEntry, error) {
		handle, err := os.Open(dir)
		if err != nil {
			return nil, err
		}
		defer func() { _ = handle.Close() }()
		collected := make([]dirEntry, 0)
		count := baseCount
		for {
			names, err := handle.Readdirnames(256)
			for _, name := range names {
				if budget.Expired() {
					return nil, &BudgetError{Reason: "deadline"}
				}
				count++
				if count > limits.MaxEntries {
					return nil, &BudgetError{Reason: "deadline"}
				}
				info, lstatErr := os.Lstat(filepath.Join(dir, name))
				if lstatErr != nil {
					continue
				}
				collected = append(collected, dirEntry{Name: name, IsDirectory: info.IsDir(), IsSymbolicLink: info.Mode()&os.ModeSymlink != 0})
			}
			if errors.Is(err, io.EOF) {
				return collected, nil
			}
			if err != nil {
				return nil, err
			}
		}
	})
	if err != nil {
		return nil, err
	}
	*entries = baseCount + len(out)
	return out, nil
}

func entryPresentStatus(path string, budget BudgetLike, fsTimeout time.Duration) (bool, bool, error) {
	type statusResult struct {
		present bool
		known   bool
	}
	res, err := runBudgeted(budget, fsTimeout, func() (statusResult, error) {
		_, lstatErr := os.Lstat(path)
		if lstatErr == nil {
			return statusResult{present: true, known: true}, nil
		}
		if errors.Is(lstatErr, os.ErrNotExist) || errors.Is(lstatErr, unix.ENOTDIR) {
			return statusResult{present: false, known: true}, nil
		}
		return statusResult{present: false, known: false}, nil
	})
	if err != nil {
		return false, false, err
	}
	return res.present, res.known, nil
}

func statusMDValue(projectDir, raw string) bool {
	_, ok := host.ParseStatusMd(raw)
	return ok
}

func discoverRoots(root string, budget BudgetLike, limits scanLimits, deps ArtifactDeps) (map[string][]discoveredRoot, bool) {
	roots, _, ok := discoverRootsWithUncertainty(root, budget, limits, deps)
	return roots, ok
}

func discoverRootsWithUncertainty(root string, budget BudgetLike, limits scanLimits, deps ArtifactDeps) (map[string][]discoveredRoot, map[string]bool, bool) {
	now := deps.Now
	if now == nil {
		now = time.Now
	}
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	fsTimeout := deps.FsTimeout
	if fsTimeout <= 0 {
		fsTimeout = 250 * time.Millisecond
	}
	rootCanonical, err := runBudgeted(budget, fsTimeout, func() (string, error) {
		return canonicalize(root)
	})
	if err != nil {
		return nil, nil, false
	}
	rootCacheMu.Lock()
	cached, ok := rootCache[rootCanonical]
	rootCacheMu.Unlock()
	if ok && now().Sub(cached.At) < rootCacheTTL {
		return cached.Roots, cached.Uncertain, true
	}
	entries := 0
	type depthOneEntry struct{ abs, rel, dir string }
	depthOne := make([]depthOneEntry, 0)
	candidates := make([]depthOneEntry, 0)
	rootEntries, err := listEntries(root, budget, fsTimeout, limits, &entries)
	if err != nil {
		return nil, nil, false
	}
	for _, entry := range rootEntries {
		if budget.Expired() {
			return nil, nil, false
		}
		if !entry.IsDirectory || entry.IsSymbolicLink {
			continue
		}
		abs := filepath.Join(root, entry.Name)
		linked, err := runBudgeted(budget, fsTimeout, func() (bool, error) {
			return host.IsLinkedWorktree(abs), nil
		})
		if err != nil {
			return nil, nil, false
		}
		if linked {
			continue
		}
		item := depthOneEntry{abs: abs, rel: entry.Name, dir: entry.Name}
		depthOne = append(depthOne, item)
		candidates = append(candidates, item)
	}
	for _, parent := range depthOne {
		if budget.Expired() {
			return nil, nil, false
		}
		children, err := listEntries(parent.abs, budget, fsTimeout, limits, &entries)
		if err != nil {
			return nil, nil, false
		}
		for _, entry := range children {
			if budget.Expired() {
				return nil, nil, false
			}
			if !entry.IsDirectory || entry.IsSymbolicLink || discoveryDepthTwoExcludes[entry.Name] {
				continue
			}
			abs := filepath.Join(parent.abs, entry.Name)
			linked, err := runBudgeted(budget, fsTimeout, func() (bool, error) {
				return host.IsLinkedWorktree(abs), nil
			})
			if err != nil {
				return nil, nil, false
			}
			if linked {
				continue
			}
			candidates = append(candidates, depthOneEntry{abs: abs, rel: parent.rel + "/" + entry.Name, dir: entry.Name})
		}
	}
	type evaluated struct {
		candidate depthOneEntry
		owner     bool
		uncertain bool
	}
	results := make([]evaluated, 0, len(candidates))
	discoveredCount := 0
	for _, candidate := range candidates {
		if budget.Expired() {
			return nil, nil, false
		}
		gitPresent, gitKnown, err := entryPresentStatus(filepath.Join(candidate.abs, ".git"), budget, fsTimeout)
		if err != nil {
			return nil, nil, false
		}
		owner := gitPresent
		uncertain := !gitKnown
		if !owner && !uncertain {
			statusPresent, statusKnown, err := entryPresentStatus(filepath.Join(candidate.abs, ".jax-os", "status.md"), budget, fsTimeout)
			if err != nil {
				return nil, nil, false
			}
			if !statusKnown {
				uncertain = true
			} else if statusPresent {
				candCanonical, err := runBudgeted(budget, fsTimeout, func() (string, error) {
					return canonicalize(candidate.abs)
				})
				if IsBudgetError(err) {
					return nil, nil, false
				}
				if err != nil || !containedPath(rootCanonical, candCanonical) {
					uncertain = true
				} else {
					data, err := runBudgeted(budget, fsTimeout, func() ([]byte, error) {
						raw, _, readErr := readBoundedFileInside(filepath.Join(candidate.abs, ".jax-os", "status.md"), candCanonical, 256*1024, canonicalize)
						return raw, readErr
					})
					if IsBudgetError(err) {
						return nil, nil, false
					}
					if err != nil {
						uncertain = true
					} else {
						owner = statusMDValue(candidate.dir, string(data))
					}
				}
			}
		}
		if owner || uncertain {
			discoveredCount++
			if discoveredCount > limits.MaxCandidates {
				return nil, nil, false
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
	uncertain := make(map[string]bool)
	for dir, value := range byDir {
		if !projectLabelRe.MatchString(dir) {
			continue
		}
		if value.uncertain {
			uncertain[dir] = true
			continue
		}
		if len(value.owned) == 0 {
			continue
		}
		roots[dir] = value.owned
	}
	rootCacheMu.Lock()
	rootCache[rootCanonical] = rootCacheEntry{At: now(), Roots: roots, Uncertain: uncertain}
	rootCacheMu.Unlock()
	return roots, uncertain, true
}
