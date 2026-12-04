package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
)

func testAccessSnapshot(command string) SessionAccessSnapshot {
	title := "title"
	return SessionAccessSnapshot{
		ServerIncarnation: strPtr("10:20"),
		Rows: []SessionAccessRow{{
			Pane: "%1", SessionID: "$1", WindowID: "@1", ServerPID: "10", ServerStart: "20",
			Dead: false, WindowActive: true, PaneActive: true, SessionName: "agent",
			Command: command, Title: &title, Target: "$1:@1.%1", Incarnation: "10:20", Eligible: true,
		}},
	}
}

func strPtr(v string) *string { return &v }

func testDeps(snapshot SessionAccessSnapshot, panes []AccessPane, seats []AccessSeat) SessionAccessDeps {
	return SessionAccessDeps{
		Collect: func(context.Context) (SessionAccessSnapshot, error) { return snapshot, nil },
		ProjectPanes: func(string, SessionAccessLive, int64) []AccessPane {
			return panes
		},
		SessionSeats: func([]AccessPane, []AccessCodexSession) []AccessSeat { return seats },
		Config: func() SessionAccessConfig {
			return SessionAccessConfig{Enabled: true, RoURL: "http://127.0.0.1:7681", RwURL: "http://127.0.0.1:7682"}
		},
		Now: func() int64 { return 1_700_000_000_000 },
	}
}

func requireSessionCode(t *testing.T, err error, code SessionAccessCode) {
	t.Helper()
	var accessErr *SessionAccessError
	if !errors.As(err, &accessErr) || accessErr.Code != code {
		t.Fatalf("expected %s, got %v", code, err)
	}
}

func TestResolveSessionAccessTmuxRenameSurvival(t *testing.T) {
	target := "$1:@1.%1"
	incarnation := "10:20"
	selector := SessionAccessSelector{Kind: "tmux", Session: "old-name"}
	expected := &ExpectedSessionTarget{Target: target, Incarnation: incarnation}
	deps := testDeps(testAccessSnapshot("claude"), nil, nil)
	resolved, err := ResolveSessionAccess(context.Background(), selector, expected, deps)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Expected.Target != target || resolved.SessionName != "agent" {
		t.Fatalf("unexpected resolution %+v", resolved)
	}
}

func TestResolveSessionAccessNonCodexCard(t *testing.T) {
	session := "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
	panes := []AccessPane{{Pane: "%1", TmuxIncarnation: "10:20", Live: true, HarnessSession: &session, Runtime: "claude"}}
	seats := []AccessSeat{{SessionID: &session, Transport: "tmux", Panes: []AccessPaneRef{{Pane: "%1", TmuxIncarnation: "10:20"}}}}
	selector := SessionAccessSelector{Kind: "card", Project: "proj", HarnessSession: &session, Pane: "%1", Incarnation: "10:20"}
	resolved, err := ResolveSessionAccess(context.Background(), selector, nil, testDeps(testAccessSnapshot("claude"), panes, seats))
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Runtime != "claude" || resolved.RoURL == "" {
		t.Fatalf("unexpected resolution %+v", resolved)
	}
}

func TestResolveSessionAccessCodexCard(t *testing.T) {
	id := "11111111-2222-3333-4444-555555555555"
	snapshot := testAccessSnapshot("codex")
	title := "work | proj | " + id
	snapshot.Rows[0].Title = &title
	owner := "proj"
	codex := &core.CodexSnapshot{
		Ok: true, LoadedThreadIDs: []string{id},
		Threads: []core.CodexThread{{ThreadID: id, Owner: &owner, Source: "cli", Status: "active"}},
	}
	deps := testDeps(snapshot, nil, nil)
	deps.CodexEnabled = func() bool { return true }
	deps.CodexSnapshot = func(context.Context, int64) (*core.CodexSnapshot, error) { return codex, nil }
	deps.CodexSessions = func(string, *core.CodexSnapshot, int64) []AccessCodexSession {
		return []AccessCodexSession{{ThreadID: id}}
	}
	selector := SessionAccessSelector{Kind: "card", Project: "proj", HarnessSession: &id, Pane: "%1", Incarnation: "10:20"}
	resolved, err := ResolveSessionAccess(context.Background(), selector, nil, deps)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Runtime != "codex" {
		t.Fatalf("unexpected resolution %+v", resolved)
	}
}

func TestResolveSessionAccessErrorCodes(t *testing.T) {
	selector := SessionAccessSelector{Kind: "tmux", Session: "agent"}
	base := testDeps(testAccessSnapshot("claude"), nil, nil)

	unconfigured := base
	unconfigured.Config = func() SessionAccessConfig { return SessionAccessConfig{} }
	_, err := ResolveSessionAccess(context.Background(), selector, nil, unconfigured)
	requireSessionCode(t, err, SessionAccessUnconfigured)

	sourceFailure := base
	sourceFailure.Collect = func(context.Context) (SessionAccessSnapshot, error) {
		return SessionAccessSnapshot{}, errors.New("boom")
	}
	_, err = ResolveSessionAccess(context.Background(), selector, nil, sourceFailure)
	requireSessionCode(t, err, SessionAccessSourceFailure)

	unavailable := base
	unavailable.Collect = func(context.Context) (SessionAccessSnapshot, error) {
		empty := testAccessSnapshot("claude")
		empty.Rows = []SessionAccessRow{}
		return empty, nil
	}
	_, err = ResolveSessionAccess(context.Background(), selector, nil, unavailable)
	requireSessionCode(t, err, SessionAccessUnavailable)

	_, err = ResolveSessionAccess(context.Background(), selector,
		&ExpectedSessionTarget{Target: "$9:@9.%9", Incarnation: "99:99"}, base)
	requireSessionCode(t, err, SessionAccessLostTarget)

	if _, ok := ParseTargetQuery(mustURL(t, "/api/tmux/target?kind=bogus")); ok {
		t.Fatalf("invalid selector must fail")
	}
}

func TestParseTakeControlBody(t *testing.T) {
	exact := parseRawObject(t, `{"selector":{"kind":"tmux","session":"agent"},"expected":{"target":"$1:@1.%1","incarnation":"10:20"}}`)
	parsed, ok := ParseTakeControlBody(exact)
	if !ok || parsed.Kind != "exact" || parsed.Selector.Session != "agent" {
		t.Fatalf("unexpected exact parse %+v ok=%v", parsed, ok)
	}
	legacy := parseRawObject(t, `{"session":"agent"}`)
	parsed, ok = ParseTakeControlBody(legacy)
	if !ok || parsed.Kind != "legacy" {
		t.Fatalf("unexpected legacy parse %+v ok=%v", parsed, ok)
	}
	for _, raw := range []string{
		`{"selector":{"kind":"tmux","session":"agent"},"expected":{"target":"$1:@1.%1","incarnation":"10:20"},"session":"x"}`,
		`{"expected":{"target":"$1:@1.%1","incarnation":"10:20"}}`,
		`{"selector":{"kind":"tmux","session":"agent"}}`,
	} {
		if _, ok := ParseTakeControlBody(parseRawObject(t, raw)); ok {
			t.Fatalf("expected invalid: %s", raw)
		}
	}
}

func TestParseSessionAccessSnapshot(t *testing.T) {
	line := "%1\t$1\t@1\t10\t20\t0\t1\t1\tagent\tclaude\tjax | proj | id\n"
	snapshot, err := ParseSessionAccessSnapshot(line)
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Rows) != 1 || !snapshot.Rows[0].Eligible || snapshot.ServerIncarnation == nil {
		t.Fatalf("unexpected snapshot %+v", snapshot)
	}
	if snapshot.Rows[0].Title == nil || *snapshot.Rows[0].Title != "jax | proj | id" {
		t.Fatalf("valid ASCII title must be kept, got %v", snapshot.Rows[0].Title)
	}
	for _, bad := range []string{"bad\x1ftitle", "bad\x7ftitle"} {
		badSnap, err := ParseSessionAccessSnapshot("%1\t$1\t@1\t10\t20\t0\t1\t1\tagent\tcodex\t" + bad + "\n")
		if err != nil {
			t.Fatal(err)
		}
		if badSnap.Rows[0].Title != nil {
			t.Fatalf("control char title %q must be rejected", bad)
		}
	}
	if _, err := ParseSessionAccessSnapshot("%1\t$1\n"); err == nil {
		t.Fatalf("malformed row must be unreadable")
	}
}

func parseRawObject(t *testing.T, raw string) map[string]json.RawMessage {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &obj); err != nil {
		t.Fatal(err)
	}
	return obj
}
