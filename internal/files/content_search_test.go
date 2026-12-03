package files

import (
	"context"
	"errors"
	"os/exec"
	"path/filepath"
	"testing"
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
