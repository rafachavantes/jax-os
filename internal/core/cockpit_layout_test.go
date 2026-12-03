package core

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func TestNormalizeProjectKey(t *testing.T) {
	for _, bad := range []string{"", "\x00", "\x7f", "a\\b", "/abs", "a//b", "a/./b", "a/../b", ".", "..", strings.Repeat("x", 257)} {
		if _, ok := NormalizeProjectKey(bad); ok {
			t.Fatalf("expected invalid %q", bad)
		}
	}
	if got, ok := NormalizeProjectKey("jax-os"); !ok || got != "jax-os" {
		t.Fatalf("jax-os: (%q,%v)", got, ok)
	}
	if got, ok := NormalizeProjectKey("group/sub"); !ok || got != "group/sub" {
		t.Fatalf("group/sub: (%q,%v)", got, ok)
	}
}

func TestParseLayoutEntries(t *testing.T) {
	if _, err := ParseLayoutEntries([]byte(`[{"project":"a","width":"third"}]`)); err != nil {
		t.Fatalf("valid: %v", err)
	}
	bad := []string{
		`[{"project":"a","width":"third","extra":1}]`,
		`[{"project":"a"}]`,
		`[{"project":"a","width":"wide"}]`,
		`[{"project":"a","width":"third"},{"project":"a","width":"half"}]`,
		`{"project":"a","width":"third"}`,
	}
	for _, raw := range bad {
		if _, err := ParseLayoutEntries([]byte(raw)); !errors.Is(err, ErrMalformedLayout) {
			t.Fatalf("%s: %v", raw, err)
		}
	}
	many := make([]LayoutEntry, MaxLayoutProjects+1)
	for i := range many {
		many[i] = LayoutEntry{Project: string(rune('a'+i%26)) + strings.Repeat("x", i), Width: WidthThird}
	}
	raw, _ := json.Marshal(many)
	if _, err := ParseLayoutEntries(raw); !errors.Is(err, ErrTooManyLayouts) {
		t.Fatalf("too many: %v", err)
	}
}

func layoutOf(entries ...LayoutEntry) []LayoutEntry { return entries }

func le(project string, width ProjectWidth) LayoutEntry {
	return LayoutEntry{Project: project, Width: width}
}

func TestMergeSavedLayout(t *testing.T) {
	if got := MergeSavedLayout(nil, layoutOf(le("a", WidthThird))); len(got) != 1 || got[0].Project != "a" {
		t.Fatalf("nil prior: %+v", got)
	}

	prior := layoutOf(le("a", WidthThird), le("b", WidthHalf), le("c", WidthFull))
	got := MergeSavedLayout(prior, layoutOf(le("c", WidthFull), le("a", WidthThird)))
	if got := projects(got); strings.Join(got, ",") != "c,a,b" {
		t.Fatalf("anchored absent: %v", got)
	}

	prior = layoutOf(le("x", WidthThird), le("a", WidthHalf), le("b", WidthFull))
	got = MergeSavedLayout(prior, layoutOf(le("a", WidthHalf), le("b", WidthFull)))
	if got := projects(got); strings.Join(got, ",") != "a,b,x" {
		t.Fatalf("absent head trails: %v", got)
	}

	prior = layoutOf(le("a", WidthThird), le("x", WidthHalf), le("y", WidthFull), le("b", WidthThird))
	got = MergeSavedLayout(prior, layoutOf(le("a", WidthThird), le("b", WidthThird)))
	if got := projects(got); strings.Join(got, ",") != "a,x,y,b" {
		t.Fatalf("anchored chain: %v", got)
	}
}

func projects(entries []LayoutEntry) []string {
	out := make([]string, len(entries))
	for i, e := range entries {
		out[i] = e.Project
	}
	return out
}
