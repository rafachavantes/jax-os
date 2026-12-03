package files

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	SearchCap      = 200
	SearchMaxDepth = 12
	SearchVisitCap = 20000
	SearchTimeMS   = 5000

	IndexPathsCap = 20000
	IndexVisitCap = 50000
	IndexTimeMS   = 2000
	IndexTTL      = 30 * time.Second
)

var ErrSearchUnavailable = errors.New("file search unavailable")

// SearchHit is one quick-open/search/index result.
type SearchHit struct {
	Root Root   `json:"root"`
	Rel  string `json:"rel"`
	Name string `json:"name"`
}

// IndexHit is the index flavor of a search hit.
type IndexHit = SearchHit

// SearchResult is the name-search result.
type SearchResult struct {
	Hits      []SearchHit
	Truncated bool
}

// IndexResult is the quick-open index result.
type IndexResult struct {
	Data           []IndexHit
	Truncated      bool
	TruncatedRoots []string
	BuiltAt        string
}

// SliceCaps is one fairness slice budget.
type SliceCaps struct {
	PathsCap int
	VisitCap int
	TimeMs   int
}

// SlicePlan splits one root's budget between its loose files and subdirectories.
type SlicePlan struct {
	RootBucket SliceCaps
	Subdirs    map[string]SliceCaps
}

func maxOne(value int) int {
	if value < 1 {
		return 1
	}
	return value
}

// SplitTotalCaps divides a total budget by count, giving the remainder to the
// first share and clamping every share to at least 1.
func SplitTotalCaps(total SliceCaps, count int) []SliceCaps {
	if count <= 0 {
		return nil
	}
	base := SliceCaps{PathsCap: total.PathsCap / count, VisitCap: total.VisitCap / count, TimeMs: total.TimeMs / count}
	remainder := SliceCaps{
		PathsCap: total.PathsCap - base.PathsCap*count,
		VisitCap: total.VisitCap - base.VisitCap*count,
		TimeMs:   total.TimeMs - base.TimeMs*count,
	}
	clamp := func(c SliceCaps) SliceCaps {
		return SliceCaps{PathsCap: maxOne(c.PathsCap), VisitCap: maxOne(c.VisitCap), TimeMs: maxOne(c.TimeMs)}
	}
	first := clamp(SliceCaps{
		PathsCap: base.PathsCap + remainder.PathsCap,
		VisitCap: base.VisitCap + remainder.VisitCap,
		TimeMs:   base.TimeMs + remainder.TimeMs,
	})
	out := make([]SliceCaps, 0, count)
	out = append(out, first)
	for i := 1; i < count; i++ {
		out = append(out, clamp(base))
	}
	return out
}

// PlanSlices gives the root bucket and each subdirectory a fair share; with
// zero or one subdirectory nothing is split.
func PlanSlices(subdirNames []string, total SliceCaps) SlicePlan {
	if len(subdirNames) <= 1 {
		plan := SlicePlan{RootBucket: total, Subdirs: make(map[string]SliceCaps, len(subdirNames))}
		for _, name := range subdirNames {
			plan.Subdirs[name] = total
		}
		return plan
	}
	slices := SplitTotalCaps(total, len(subdirNames)+1)
	plan := SlicePlan{RootBucket: slices[0], Subdirs: make(map[string]SliceCaps, len(subdirNames))}
	for i, name := range subdirNames {
		plan.Subdirs[name] = slices[i+1]
	}
	return plan
}

func elapsedMS(start time.Time) int {
	return int(time.Since(start).Milliseconds())
}

func walkRootFair(ctx context.Context, root Root, realRoot string, rootTotal SliceCaps, rootBucketStart time.Time, match func(string) bool) ([]IndexHit, bool, error) {
	entries, err := os.ReadDir(realRoot)
	if err != nil {
		return nil, false, err
	}
	subdirNames := []string{}
	looseFileNames := []string{}
	truncated := false
	totalVisited := 0
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		if totalVisited >= rootTotal.VisitCap || elapsedMS(rootBucketStart) >= rootTotal.TimeMs {
			truncated = true
			break
		}
		totalVisited++
		if entry.Type()&os.ModeSymlink != 0 {
			continue
		}
		if entry.IsDir() {
			if _, excluded := Excludes[entry.Name()]; !excluded {
				subdirNames = append(subdirNames, entry.Name())
			}
			continue
		}
		if entry.Type().IsRegular() {
			looseFileNames = append(looseFileNames, entry.Name())
		}
	}

	plan := PlanSlices(subdirNames, rootTotal)
	hits := []IndexHit{}
	overAggregate := func(extraHits int) bool {
		return len(hits)+extraHits >= rootTotal.PathsCap ||
			totalVisited >= rootTotal.VisitCap ||
			elapsedMS(rootBucketStart) >= rootTotal.TimeMs
	}

	{
		budget := plan.RootBucket
		sliceVisited := totalVisited
		if sliceVisited >= budget.VisitCap || totalVisited >= rootTotal.VisitCap ||
			elapsedMS(rootBucketStart) >= budget.TimeMs || elapsedMS(rootBucketStart) >= rootTotal.TimeMs {
			truncated = true
		}
		for _, name := range looseFileNames {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			if sliceVisited >= budget.VisitCap || len(hits) >= budget.PathsCap ||
				elapsedMS(rootBucketStart) >= budget.TimeMs || overAggregate(0) {
				truncated = true
				break
			}
			sliceVisited++
			totalVisited++
			if match(name) {
				hits = append(hits, IndexHit{Root: root, Rel: name, Name: name})
			}
		}
	}

	for _, name := range subdirNames {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		if overAggregate(0) {
			truncated = true
			break
		}
		budget := plan.Subdirs[name]
		sliceHits := []IndexHit{}
		sliceVisited := 0
		sliceTruncated := false
		start := time.Now()
		overBudget := func() bool {
			return overAggregate(len(sliceHits)) ||
				len(sliceHits) >= budget.PathsCap ||
				sliceVisited >= budget.VisitCap ||
				elapsedMS(start) >= budget.TimeMs
		}
		childAbs := filepath.Join(realRoot, name)
		childReal, err := filepath.EvalSymlinks(childAbs)
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return nil, false, ctxErr
			}
			sliceTruncated = true
		} else if childReal != childAbs {
			sliceTruncated = true
		} else if overBudget() {
			sliceTruncated = true
		} else {
			var walk func(absDir, rel string, depth int) error
			walk = func(absDir, rel string, depth int) error {
				if err := ctx.Err(); err != nil {
					return err
				}
				if overBudget() {
					sliceTruncated = true
					return nil
				}
				dirEntries, err := os.ReadDir(absDir)
				if err != nil {
					if ctxErr := ctx.Err(); ctxErr != nil {
						return ctxErr
					}
					sliceTruncated = true
					return nil
				}
				for _, entry := range dirEntries {
					if err := ctx.Err(); err != nil {
						return err
					}
					if overBudget() {
						sliceTruncated = true
						return nil
					}
					sliceVisited++
					totalVisited++
					if sliceVisited > budget.VisitCap || totalVisited > rootTotal.VisitCap {
						sliceTruncated = true
						return nil
					}
					childRel := entry.Name()
					if rel != "" {
						childRel = rel + "/" + entry.Name()
					}
					if entry.Type()&os.ModeSymlink != 0 {
						continue
					}
					if entry.IsDir() {
						if _, excluded := Excludes[entry.Name()]; excluded {
							continue
						}
						if depth >= SearchMaxDepth {
							sliceTruncated = true
							continue
						}
						grandAbs := filepath.Join(absDir, entry.Name())
						grandReal, err := filepath.EvalSymlinks(grandAbs)
						if err != nil {
							if ctxErr := ctx.Err(); ctxErr != nil {
								return ctxErr
							}
							sliceTruncated = true
							continue
						}
						if overBudget() {
							sliceTruncated = true
							return nil
						}
						if grandReal != grandAbs {
							sliceTruncated = true
							continue
						}
						if err := walk(grandReal, childRel, depth+1); err != nil {
							return err
						}
						if overBudget() {
							sliceTruncated = true
							return nil
						}
						continue
					}
					if entry.Type().IsRegular() && match(childRel) {
						sliceHits = append(sliceHits, IndexHit{Root: root, Rel: childRel, Name: entry.Name()})
						if len(sliceHits) >= budget.PathsCap || len(hits)+len(sliceHits) >= rootTotal.PathsCap {
							sliceTruncated = true
							return nil
						}
					}
				}
				return nil
			}
			if err := walk(childReal, name, 1); err != nil {
				return nil, false, err
			}
		}
		hits = append(hits, sliceHits...)
		if sliceTruncated {
			truncated = true
		}
	}
	return hits, truncated, nil
}

type searchTarget struct {
	Root       Root
	Path       string
	FilterRoot string
}

func searchTargets(roots Roots, scope Scope) ([]searchTarget, error) {
	switch scope.Kind {
	case ScopeAll:
		targets := []searchTarget{{Root: RootRepos, Path: roots.Repos, FilterRoot: roots.Repos}}
		if roots.Vault != nil {
			targets = append(targets, searchTarget{Root: RootVault, Path: *roots.Vault, FilterRoot: *roots.Vault})
		}
		return targets, nil
	case ScopeReposOnly:
		return []searchTarget{{Root: RootRepos, Path: roots.Repos, FilterRoot: roots.Repos}}, nil
	case ScopeVault:
		if roots.Vault == nil {
			return nil, ErrDisabled
		}
		return []searchTarget{{Root: RootVault, Path: *roots.Vault, FilterRoot: *roots.Vault}}, nil
	case ScopeRepo:
		resolved, err := ResolveWithin(roots.Repos, scope.Name)
		if err != nil {
			return nil, err
		}
		return []searchTarget{{Root: RootRepos, Path: resolved, FilterRoot: roots.Repos}}, nil
	}
	return nil, ErrBadName
}

// SearchByName runs the fairness-sliced DFS across the selected roots.
func SearchByName(ctx context.Context, roots Roots, scope Scope, query string) (SearchResult, error) {
	result := SearchResult{Hits: []SearchHit{}}
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		return result, nil
	}
	targets, err := searchTargets(roots, scope)
	if err != nil {
		return result, err
	}
	if len(targets) == 0 {
		return result, nil
	}
	perRoot := SplitTotalCaps(SliceCaps{PathsCap: SearchCap, VisitCap: SearchVisitCap, TimeMs: SearchTimeMS}, len(targets))
	match := func(rel string) bool { return strings.Contains(strings.ToLower(rel), q) }
	for i, target := range targets {
		if err := ctx.Err(); err != nil {
			return SearchResult{}, err
		}
		realRoot, err := filepath.EvalSymlinks(target.Path)
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return SearchResult{}, ctxErr
			}
			return SearchResult{}, ErrSearchUnavailable
		}
		hits, truncated, err := walkRootFair(ctx, target.Root, realRoot, perRoot[i], time.Now(), match)
		if err != nil {
			return SearchResult{}, err
		}
		for _, hit := range hits {
			rel := hit.Rel
			if scope.Kind == ScopeRepo {
				rel = scope.Name + "/" + rel
			}
			result.Hits = append(result.Hits, SearchHit{Root: hit.Root, Rel: rel, Name: hit.Name})
		}
		if truncated {
			result.Truncated = true
		}
	}
	return result, nil
}

// BuildIndexUncached walks every selected root with the unsplit index caps.
func BuildIndexUncached(ctx context.Context, roots Roots, scope Scope, now time.Time) (IndexResult, error) {
	result := IndexResult{Data: []IndexHit{}, TruncatedRoots: []string{}, BuiltAt: core.FormatTS(now)}
	targets, err := searchTargets(roots, scope)
	if err != nil {
		return result, err
	}
	total := SliceCaps{PathsCap: IndexPathsCap, VisitCap: IndexVisitCap, TimeMs: IndexTimeMS}
	for _, target := range targets {
		if err := ctx.Err(); err != nil {
			return IndexResult{}, err
		}
		realRoot, err := filepath.EvalSymlinks(target.Path)
		if err != nil {
			return IndexResult{}, err
		}
		hits, truncated, err := walkRootFair(ctx, target.Root, realRoot, total, time.Now(), func(string) bool { return true })
		if err != nil {
			return IndexResult{}, err
		}
		for _, hit := range hits {
			rel := hit.Rel
			if scope.Kind == ScopeRepo {
				rel = scope.Name + "/" + rel
			}
			result.Data = append(result.Data, IndexHit{Root: hit.Root, Rel: rel, Name: hit.Name})
		}
		if truncated {
			result.TruncatedRoots = append(result.TruncatedRoots, string(target.Root))
		}
	}
	result.Truncated = len(result.TruncatedRoots) > 0
	return result, nil
}

// IndexCacheKey is deterministic over canonical root paths and the scope, so a
// settings change never reads a stale entry.
func IndexCacheKey(roots Roots, scope Scope) string {
	vault := ""
	if roots.Vault != nil {
		vault = filepath.Clean(*roots.Vault)
	}
	return "repos=" + filepath.Clean(roots.Repos) + "\x00vault=" + vault + "\x00scope=" + string(scope.Kind) + ":" + scope.Name
}
