package workflow

import (
	"net/url"
	"os"
	"path/filepath"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
)

func codexSnapshotForTest(ids []string, threads []core.CodexThread) *core.CodexSnapshot {
	return &core.CodexSnapshot{Ok: true, Threads: threads, LoadedThreadIDs: ids}
}

func TestCodexTerminalBindingsHappyPath(t *testing.T) {
	id := "11111111-2222-3333-4444-555555555555"
	owner := "jax-os"
	snapshot := codexSnapshotForTest([]string{id}, []core.CodexThread{{
		ThreadID: id, Owner: &owner, Source: "cli", Status: "active",
	}})
	rows := []core.CodexTerminalObservation{{
		Pane: "%1", TmuxIncarnation: "10:20", Session: "agent",
		Command: "codex", Title: "jax | jax-os | " + id, Eligible: true,
	}}
	bindings := CodexTerminalBindings(snapshot, rows)
	binding, ok := bindings[id]
	if !ok {
		t.Fatalf("expected binding")
	}
	if binding.Project != owner || binding.Terminal.Pane != "%1" || binding.Terminal.TmuxIncarnation != "10:20" {
		t.Fatalf("unexpected binding %+v", binding)
	}
	prefix := []core.CodexTerminalObservation{{
		Pane: "%1", TmuxIncarnation: "10:20", Session: "agent",
		Command: "codex", Title: "x | jax-os | " + id[:29] + "...", Eligible: true,
	}}
	if _, ok := CodexTerminalBindings(snapshot, prefix)[id]; !ok {
		t.Fatalf("expected 29-char prefix match")
	}
}

func TestCodexTerminalBindingsAmbiguousPaneDropped(t *testing.T) {
	id := "11111111-2222-3333-4444-555555555555"
	owner := "jax-os"
	snapshot := codexSnapshotForTest([]string{id}, []core.CodexThread{{
		ThreadID: id, Owner: &owner, Source: "cli", Status: "idle",
	}})
	rows := []core.CodexTerminalObservation{
		{Pane: "%1", TmuxIncarnation: "10:20", Session: "a", Command: "codex", Title: "x | jax-os | " + id, Eligible: true},
		{Pane: "%1", TmuxIncarnation: "10:20", Session: "b", Command: "codex", Title: "x | jax-os | " + id, Eligible: true},
	}
	if got := CodexTerminalBindings(snapshot, rows); len(got) != 0 {
		t.Fatalf("ambiguous pane should drop, got %v", got)
	}
}

func TestGraphemeProjectTitle(t *testing.T) {
	if got := projectTitle("e\u0301e\u0301"); got != "e\u0301e\u0301" {
		t.Fatalf("combining clusters: %q", got)
	}
	family := "\U0001F468\u200D\U0001F469\u200D\U0001F467\u200D\U0001F466"
	if got := projectTitle(family); got != family {
		t.Fatalf("zwj family should stay intact, got %q", got)
	}
	long := ""
	for i := 0; i < 25; i++ {
		long += family
	}
	parts := GraphemeClusters(long)
	if len(parts) != 25 {
		t.Fatalf("expected 25 clusters, got %d", len(parts))
	}
	want := ""
	for _, part := range parts[:21] {
		want += part
	}
	if got := projectTitle(long); got != want+"..." {
		t.Fatalf("truncation mismatch")
	}
}

func TestChildLogPathValidation(t *testing.T) {
	root := t.TempDir()
	repo := filepath.Join(root, "repo")
	if err := os.MkdirAll(repo, 0o755); err != nil {
		t.Fatal(err)
	}
	if got := ChildLogPath(root, repo, "abc"); got != nil {
		t.Fatalf("bad run id must be nil")
	}
	runID := "0123456789ab"
	got := ChildLogPath(root, repo, runID)
	if got == nil || *got != filepath.Join(repo, ".local", "runs", runID, "child.log") {
		t.Fatalf("unexpected path %v", got)
	}
	if got := ChildLogPath(root, "/tmp/outside", runID); got != nil {
		t.Fatalf("outside repo must be nil")
	}
}

func TestChildLogPathRejectsParentSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	repo := filepath.Join(root, "repo")
	runID := "0123456789ab"
	if err := os.WriteFile(filepath.Join(outside, "child.log"), []byte(`{"type":"text","part":{"text":"secret"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	runsDir := filepath.Join(repo, ".local", "runs")
	if err := os.MkdirAll(runsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(runsDir, runID)); err != nil {
		t.Fatal(err)
	}
	if got := ChildLogPath(root, repo, runID); got != nil {
		t.Fatalf("parent symlink at .local/runs/<id> escaping root must be rejected, got %q", *got)
	}
}

func TestReadChildLogTailRejectsSymlinkAndTails(t *testing.T) {
	dir := t.TempDir()
	real := filepath.Join(dir, "real.log")
	if err := os.WriteFile(real, []byte("0123456789"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "link.log")
	if err := os.Symlink(real, link); err != nil {
		t.Fatal(err)
	}
	if got := ReadChildLogTail(link); got != nil {
		t.Fatalf("symlink must be rejected")
	}
	got := ReadChildLogTail(real)
	if got == nil || *got != "0123456789" {
		t.Fatalf("unexpected tail %v", got)
	}
}

func TestLastStreamTextLine(t *testing.T) {
	text := `{"type":"text","part":{"text":"first line\nsecond"}}
not json
{"type":"text","part":{"text":"  "}}
{"type":"other","part":{"text":"ignored"}}
{"type":"text","part":{"text":"  你好  \nnext"}}`
	got := LastStreamTextLine(text)
	if got == nil || *got != "你好" {
		t.Fatalf("unexpected line %v", got)
	}
	if got := LastStreamTextLine("not json"); got != nil {
		t.Fatalf("malformed-only should be nil")
	}
}

func TestBuildTtydFrameURL(t *testing.T) {
	got, err := BuildTtydFrameURL("http://127.0.0.1:7681", "$0:@0.%1")
	if err != nil {
		t.Fatal(err)
	}
	want := "http://127.0.0.1:7681/?arg=%240%3A%400.%251&disableReconnect=true"
	if got != want {
		t.Fatalf("got %q want %q", got, want)
	}
	for _, base := range []string{"ftp://x", "http://u:p@x", "http://x?a=1", "http://x#f", ""} {
		if _, err := BuildTtydFrameURL(base, "$0:@0.%1"); err == nil {
			t.Fatalf("base %q should fail", base)
		}
	}
}

func TestParseTargetQuery(t *testing.T) {
	u := mustURL(t, "/api/tmux/target?kind=card&project=p&harnessSession=&pane=%251&incarnation=1:2")
	query, ok := ParseTargetQuery(u)
	if !ok || query.Selector.Kind != "card" || query.Selector.HarnessSession != nil || query.Expected != nil {
		t.Fatalf("unexpected query %+v ok=%v", query, ok)
	}
	u = mustURL(t, "/api/tmux/target?kind=tmux&session=agent&expectedTarget=%240%3A%400.%251&expectedIncarnation=1:2")
	query, ok = ParseTargetQuery(u)
	if !ok || query.Selector.Kind != "tmux" || query.Expected == nil || query.Expected.Target != "$0:@0.%1" {
		t.Fatalf("unexpected tmux query %+v ok=%v", query, ok)
	}
	for _, bad := range []string{
		"kind=card&project=p&pane=%251",
		"kind=card&project=p&pane=%251&incarnation=1:2&session=x",
		"kind=tmux&session=a&pane=%251",
		"kind=tmux&session=a&expectedTarget=%240%3A%400.%251",
		"kind=tmux&session=a&kind=tmux",
		"kind=tmux&session=a&unknown=1",
		"kind=tmux&session=",
	} {
		if _, ok := ParseTargetQuery(mustURL(t, "/api/tmux/target?"+bad)); ok {
			t.Fatalf("expected invalid: %s", bad)
		}
	}
}

func mustURL(t *testing.T, raw string) *url.URL {
	t.Helper()
	u, err := url.Parse("http://127.0.0.1" + raw)
	if err != nil {
		t.Fatal(err)
	}
	return u
}
