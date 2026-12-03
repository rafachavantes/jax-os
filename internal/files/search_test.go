package files

import (
	"context"
	"errors"
	"path/filepath"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func TestSplitTotalCaps(t *testing.T) {
	got := SplitTotalCaps(SliceCaps{PathsCap: 200, VisitCap: 20000, TimeMs: 5000}, 3)
	if len(got) != 3 || got[0].PathsCap != 68 || got[1].PathsCap != 66 || got[2].PathsCap != 66 {
		t.Fatalf("paths = %+v", got)
	}
	if got[0].VisitCap != 6668 || got[1].VisitCap != 6666 {
		t.Fatalf("visits = %+v", got)
	}
	if got[0].TimeMs != 1668 || got[1].TimeMs != 1666 {
		t.Fatalf("time = %+v", got)
	}
	if clamped := SplitTotalCaps(SliceCaps{PathsCap: 2, VisitCap: 2, TimeMs: 2}, 10); clamped[9].PathsCap != 1 {
		t.Fatalf("clamp = %+v", clamped)
	}
	if SplitTotalCaps(SliceCaps{}, 0) != nil {
		t.Fatal("zero count must be nil")
	}
}

func TestPlanSlices(t *testing.T) {
	total := SliceCaps{PathsCap: 200, VisitCap: 20000, TimeMs: 5000}
	single := PlanSlices([]string{"only"}, total)
	if single.RootBucket != total || single.Subdirs["only"] != total {
		t.Fatalf("single = %+v", single)
	}
	empty := PlanSlices(nil, total)
	if empty.RootBucket != total {
		t.Fatalf("empty = %+v", empty)
	}
	two := PlanSlices([]string{"a", "b"}, total)
	if two.RootBucket.PathsCap != 68 || two.Subdirs["a"].PathsCap != 66 || two.Subdirs["b"].PathsCap != 66 {
		t.Fatalf("two = %+v", two)
	}
}

func TestSearchByName(t *testing.T) {
	base := t.TempDir()
	mustMkdir(t, filepath.Join(base, "project"))
	mustWrite(t, filepath.Join(base, "project", "login.ts"), "")
	mustWrite(t, filepath.Join(base, "project", "other.txt"), "")
	mustMkdir(t, filepath.Join(base, "other"))
	mustWrite(t, filepath.Join(base, "other", "b.ts"), "")
	mustMkdir(t, filepath.Join(base, "node_modules"))
	mustWrite(t, filepath.Join(base, "node_modules", "hidden-match.txt"), "")

	roots := Roots{Repos: base}
	empty, err := SearchByName(context.Background(), roots, Scope{Kind: ScopeReposOnly}, "  ")
	if err != nil || len(empty.Hits) != 0 || empty.Truncated {
		t.Fatalf("empty = %+v, %v", empty, err)
	}

	got, err := SearchByName(context.Background(), roots, Scope{Kind: ScopeReposOnly}, "B.TS")
	if err != nil || len(got.Hits) != 1 || got.Hits[0].Rel != "other/b.ts" || got.Hits[0].Root != RootRepos {
		t.Fatalf("search = %+v, %v", got, err)
	}
	got, err = SearchByName(context.Background(), roots, Scope{Kind: ScopeReposOnly}, "match")
	if err != nil || len(got.Hits) != 0 {
		t.Fatalf("excluded search = %+v, %v", got, err)
	}

	repoScope, err := SearchByName(context.Background(), roots, Scope{Kind: ScopeRepo, Name: "project"}, "login")
	if err != nil || len(repoScope.Hits) != 1 || repoScope.Hits[0].Rel != "project/login.ts" {
		t.Fatalf("repo scope = %+v, %v", repoScope, err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := SearchByName(cancelled, roots, Scope{Kind: ScopeReposOnly}, "login"); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel err = %v", err)
	}
	if _, err := SearchByName(context.Background(), Roots{}, Scope{Kind: ScopeVault}, "x"); !errors.Is(err, ErrDisabled) {
		t.Fatalf("vault nil err = %v", err)
	}
}

func TestSearchByNameFairness(t *testing.T) {
	base := t.TempDir()
	for _, side := range []string{"left", "right"} {
		dir := filepath.Join(base, side)
		mustMkdir(t, dir)
		for i := 0; i < 150; i++ {
			mustWrite(t, filepath.Join(dir, "match-"+itoa(i)+".txt"), "")
		}
	}
	got, err := SearchByName(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "match")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Hits) != 132 || !got.Truncated {
		t.Fatalf("hits = %d truncated = %v", len(got.Hits), got.Truncated)
	}
	left, right := 0, 0
	for _, hit := range got.Hits {
		if hit.Rel[0] == 'l' {
			left++
		} else {
			right++
		}
	}
	if left == 0 || right == 0 {
		t.Fatalf("sibling starvation: left=%d right=%d", left, right)
	}
}

func TestSearchByNameMaxDepth(t *testing.T) {
	base := t.TempDir()
	dir := filepath.Join(base, "deep")
	mustMkdir(t, dir)
	for i := 0; i < 12; i++ {
		dir = filepath.Join(dir, "d"+itoa(i))
		mustMkdir(t, dir)
	}
	mustWrite(t, filepath.Join(dir, "needle.txt"), "")
	got, err := SearchByName(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "needle")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Hits) != 0 || !got.Truncated {
		t.Fatalf("hits = %+v truncated = %v", got.Hits, got.Truncated)
	}
}

func TestBuildIndexUncached(t *testing.T) {
	base := t.TempDir()
	mustWrite(t, filepath.Join(base, "a.txt"), "")
	mustMkdir(t, filepath.Join(base, "sub"))
	mustWrite(t, filepath.Join(base, "sub", "b.txt"), "")
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)

	result, err := BuildIndexUncached(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, now)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Data) != 2 || result.Truncated || result.TruncatedRoots == nil || len(result.TruncatedRoots) != 0 {
		t.Fatalf("result = %+v", result)
	}
	if result.BuiltAt != core.FormatTS(now) {
		t.Fatalf("builtAt = %q", result.BuiltAt)
	}

	repoResult, err := BuildIndexUncached(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeRepo, Name: "sub"}, now)
	if err != nil {
		t.Fatal(err)
	}
	if len(repoResult.Data) != 1 || repoResult.Data[0].Rel != "sub/b.txt" {
		t.Fatalf("repo data = %+v", repoResult.Data)
	}
}

func TestIndexCacheKey(t *testing.T) {
	vault := "/vault"
	a := IndexCacheKey(Roots{Repos: "/repos-a"}, Scope{Kind: ScopeAll})
	b := IndexCacheKey(Roots{Repos: "/repos-b"}, Scope{Kind: ScopeAll})
	c := IndexCacheKey(Roots{Repos: "/repos-a", Vault: &vault}, Scope{Kind: ScopeAll})
	d := IndexCacheKey(Roots{Repos: "/repos-a"}, Scope{Kind: ScopeRepo, Name: "x"})
	if a == b || a == c || a == d {
		t.Fatalf("keys must differ: %q %q %q %q", a, b, c, d)
	}
	if a != IndexCacheKey(Roots{Repos: "/repos-a/"}, Scope{Kind: ScopeAll}) {
		t.Fatal("cleaned path should produce the same key")
	}
}
