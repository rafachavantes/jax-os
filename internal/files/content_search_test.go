package files

import (
	"context"
	"errors"
	"os/exec"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestParseRgLine(t *testing.T) {
	path, line, snippet, ok := ParseRgLine(`{"type":"match","data":{"path":{"text":"a.txt"},"line_number":12,"lines":{"text":"needle here\n"}}}`)
	if !ok || path != "a.txt" || line != 12 || snippet != "needle here" {
		t.Fatalf("got %q %d %q %v", path, line, snippet, ok)
	}
	if _, _, snippet, ok := ParseRgLine(`{"type":"match","data":{"path":{"text":"a.txt"},"line_number":1}}`); !ok || snippet != "" {
		t.Fatalf("missing lines ok=%v snippet=%q", ok, snippet)
	}
	for _, invalid := range []string{
		"",
		"not json",
		`{"type":"begin","data":{"path":{"text":"a.txt"}}}`,
		`{"type":"match","data":{"path":{"text":""},"line_number":1}}`,
		`{"type":"match","data":{"path":{"text":"a.txt"}}}`,
		`{"type":"match","data":{"path":{"text":"a.txt"},"line_number":"1"}}`,
	} {
		if _, _, _, ok := ParseRgLine(invalid); ok {
			t.Fatalf("%q should not parse", invalid)
		}
	}
}

func requireRG(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("rg"); err != nil {
		t.Skip("rg unavailable")
	}
}

func TestSearchContentLive(t *testing.T) {
	requireRG(t)
	base := t.TempDir()
	mustWrite(t, filepath.Join(base, "alpha.txt"), "the needle is here\n")
	mustWrite(t, filepath.Join(base, "credentials.json"), `{"needle":"secret"}`)
	mustMkdir(t, filepath.Join(base, "sub"))
	mustWrite(t, filepath.Join(base, "sub", "b.txt"), "needle too\n")
	mustMkdir(t, filepath.Join(base, "node_modules"))
	mustWrite(t, filepath.Join(base, "node_modules", "dep.txt"), "needle excluded\n")

	got, err := SearchContent(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "needle", "")
	if err != nil {
		t.Fatal(err)
	}
	if got.Truncated {
		t.Fatal("unexpected truncation")
	}
	rels := map[string]ContentHit{}
	for _, hit := range got.Hits {
		rels[hit.Rel] = hit
	}
	if len(rels) != 2 {
		t.Fatalf("hits = %+v", got.Hits)
	}
	if hit, ok := rels["alpha.txt"]; !ok || hit.Line != 1 || hit.Snippet != "the needle is here" || hit.Root != RootRepos {
		t.Fatalf("alpha hit = %+v", hit)
	}
	if _, ok := rels["sub/b.txt"]; !ok {
		t.Fatalf("sub hit missing: %+v", rels)
	}
	if _, ok := rels["credentials.json"]; ok {
		t.Fatal("sensitive file leaked")
	}
}

func TestSearchContentCap(t *testing.T) {
	requireRG(t)
	base := t.TempDir()
	dir := filepath.Join(base, "many")
	mustMkdir(t, dir)
	for i := 0; i < ContentSearchCap+5; i++ {
		mustWrite(t, filepath.Join(dir, "f"+itoa(i)+".txt"), "hit\n")
	}
	got, err := SearchContent(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "hit", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Hits) != ContentSearchCap || !got.Truncated {
		t.Fatalf("hits = %d truncated = %v", len(got.Hits), got.Truncated)
	}
}

func TestSearchContentEmptyQuery(t *testing.T) {
	requireRG(t)
	base := t.TempDir()
	mustWrite(t, filepath.Join(base, "a.txt"), "hello\n")
	got, err := SearchContent(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Hits) == 0 {
		t.Fatal("empty query must be passed to rg, not short-circuited")
	}
}

func TestSearchContentMissingBinary(t *testing.T) {
	base := t.TempDir()
	if _, err := SearchContent(context.Background(), Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "x", "definitely-not-rg-xyz"); err == nil {
		t.Fatal("missing binary must error")
	}
}

func TestSearchContentCancelled(t *testing.T) {
	requireRG(t)
	base := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := SearchContent(ctx, Roots{Repos: base}, Scope{Kind: ScopeReposOnly}, "x", ""); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
}

func TestRunRgTargetCapCancelledStartup(t *testing.T) {
	base := t.TempDir()
	target := searchTarget{Root: RootRepos, Path: base, FilterRoot: base}

	// Sibling already hit the cap and canceled groupCtx before this target starts.
	groupCtx, groupCancel := context.WithCancel(context.Background())
	var capHit atomic.Bool
	capHit.Store(true)
	groupCancel()

	var mu sync.Mutex
	shared := ContentSearchCap
	out, err := runRgTarget(groupCtx, context.Background(), target, "hit", "rg", &mu, &shared, &capHit, groupCancel)
	if err != nil || !out.truncated || len(out.hits) != 0 {
		t.Fatalf("cap-canceled sibling: out=%+v err=%v, want truncated=true err=nil", out, err)
	}

	// Genuine parent cancellation takes precedence over capHit.
	parentCtx, parentCancel := context.WithCancel(context.Background())
	parentCancel()
	if _, err := runRgTarget(groupCtx, parentCtx, target, "hit", "rg", &mu, &shared, &capHit, groupCancel); !errors.Is(err, context.Canceled) {
		t.Fatalf("parent cancel err = %v, want context.Canceled", err)
	}

	// Per-target deadline exceeded classifies as truncation, not failure.
	expiredCtx, expiredCancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer expiredCancel()
	var noCap atomic.Bool
	shared = 0
	out, err = runRgTarget(expiredCtx, context.Background(), target, "hit", "rg", &mu, &shared, &noCap, groupCancel)
	if err != nil || !out.truncated {
		t.Fatalf("expired target: out=%+v err=%v, want truncated=true err=nil", out, err)
	}

	// Genuine startup failure (missing working dir, no cap/timeout/cancel) still errors.
	missingTarget := searchTarget{Root: RootRepos, Path: filepath.Join(base, "missing"), FilterRoot: base}
	if _, err := runRgTarget(context.Background(), context.Background(), missingTarget, "hit", "rg", &mu, &shared, &noCap, groupCancel); err == nil || err.Error() != "content search unavailable" {
		t.Fatalf("missing dir err = %v, want content search unavailable", err)
	}
}

func TestSearchContentCapAcrossTwoRoots(t *testing.T) {
	requireRG(t)
	repos := t.TempDir()
	vault := t.TempDir()
	for i := 0; i < ContentSearchCap+10; i++ {
		mustWrite(t, filepath.Join(repos, "r"+itoa(i)+".txt"), "needle\n")
	}
	for i := 0; i < 10; i++ {
		mustWrite(t, filepath.Join(vault, "v"+itoa(i)+".txt"), "needle\n")
	}
	got, err := SearchContent(context.Background(), Roots{Repos: repos, Vault: &vault}, Scope{Kind: ScopeAll}, "needle", "")
	if err != nil {
		t.Fatalf("SearchContent across two roots failed: %v", err)
	}
	if len(got.Hits) != ContentSearchCap || !got.Truncated {
		t.Fatalf("hits = %d truncated = %v, want %d and true", len(got.Hits), got.Truncated, ContentSearchCap)
	}
}
