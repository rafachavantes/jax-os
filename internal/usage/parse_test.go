package usage

import (
	"database/sql"
	"net/url"
	"os"
	"path/filepath"
	"testing"
)

const parseNow = int64(1795003200) // 2026-11-18T12:00:00Z

func TestLoadNativeRootsMissingUsesDefaults(t *testing.T) {
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "jaxos")
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	config := LoadNativeRoots(jaxosHome, "/home/test", "/data")
	if len(config.Warnings) != 0 {
		t.Fatalf("warnings = %v", config.Warnings)
	}
	if config.Roots.Claude != "/home/test/.claude/projects" ||
		config.Roots.Codex != "/home/test/.codex/sessions" ||
		config.Roots.OpenCodeDB != "/data/opencode/opencode.db" {
		t.Fatalf("roots = %+v", config.Roots)
	}
}

func TestLoadNativeRootsValidWithOptionalAgy(t *testing.T) {
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "jaxos")
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"claude", "codex", "opencode", "agy"} {
		if err := os.MkdirAll(filepath.Join(jaxosHome, name), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	configJSON := `{"claude":"` + filepath.Join(jaxosHome, "claude") + `","codex":"` +
		filepath.Join(jaxosHome, "codex") + `","opencode":"` + filepath.Join(jaxosHome, "opencode") + `"}`
	if err := os.WriteFile(filepath.Join(jaxosHome, "native-roots.json"), []byte(configJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	config := LoadNativeRoots(jaxosHome, "/home/test", "")
	if len(config.Warnings) != 0 {
		t.Fatalf("warnings = %v", config.Warnings)
	}
	synthetic := filepath.Join(jaxosHome, "native-agy-unconfigured", "agy")
	if config.Roots.Agy != synthetic {
		t.Fatalf("agy = %q", config.Roots.Agy)
	}
	if _, err := os.Stat(filepath.Dir(synthetic)); !os.IsNotExist(err) {
		t.Fatalf("synthetic agy dir should not exist: %v", err)
	}

	configJSON = `{"claude":"` + filepath.Join(jaxosHome, "claude") + `","codex":"` +
		filepath.Join(jaxosHome, "codex") + `","opencode":"` + filepath.Join(jaxosHome, "opencode") +
		`","agy":"` + filepath.Join(jaxosHome, "agy") + `"}`
	if err := os.WriteFile(filepath.Join(jaxosHome, "native-roots.json"), []byte(configJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	config = LoadNativeRoots(jaxosHome, "/home/test", "")
	if config.Roots.Agy != filepath.Join(jaxosHome, "agy") ||
		config.Roots.AgySummariesDB != filepath.Join(jaxosHome, "conversation_summaries.db") {
		t.Fatalf("agy roots = %+v", config.Roots)
	}
}

func TestLoadNativeRootsFailsClosed(t *testing.T) {
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "jaxos")
	outside := filepath.Join(root, "outside")
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(outside, 0o700); err != nil {
		t.Fatal(err)
	}
	escape := filepath.Join(jaxosHome, "escape")
	if err := os.Symlink(outside, escape); err != nil {
		t.Fatal(err)
	}
	configJSON := `{"claude":"` + escape + `","codex":"` + filepath.Join(jaxosHome, "codex") +
		`","opencode":"` + filepath.Join(jaxosHome, "opencode") + `"}`
	if err := os.WriteFile(filepath.Join(jaxosHome, "native-roots.json"), []byte(configJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	config := LoadNativeRoots(jaxosHome, "/home/test", "")
	if len(config.Warnings) != 1 || config.Warnings[0] != "config-invalid" {
		t.Fatalf("warnings = %v", config.Warnings)
	}
	if config.Roots.Claude != filepath.Join(jaxosHome, "native-invalid", "claude") {
		t.Fatalf("claude = %q", config.Roots.Claude)
	}
}

func TestParseClaudeLeadChildAndModelConflict(t *testing.T) {
	line := `{"type":"assistant","sessionId":"sess-1","timestamp":"2026-11-17T10:00:00Z",
		"message":{"id":"m1","model":"claude-sonnet-5-5","usage":{"input_tokens":10,"output_tokens":5,
		"cache_read_input_tokens":2,"cache_creation_input_tokens":3}},"cwd":"/home/user/repos/alpha"}`
	item, skip := ParseClaudeLine(line, false, parseNow)
	if skip != "" || item == nil {
		t.Fatalf("parse = %q", skip)
	}
	if item.AllInput != 15 || item.AllOutput != 5 || item.Agent != "Claude Code" || item.Day != "2026-11-17" {
		t.Fatalf("item = %+v", item)
	}
	if item.Cwd == nil || *item.Cwd != "/home/user/repos/alpha" {
		t.Fatalf("cwd = %v", item.Cwd)
	}

	childLine := `{"type":"assistant","sessionId":"sess-1","agentId":"agent-7","timestamp":"2026-11-17T10:00:00Z",
		"message":{"id":"m2","model":"a","usage":{"input_tokens":1,"output_tokens":1}},"requestedModel":"b"}`
	child, skip := ParseClaudeLine(childLine, true, parseNow)
	if skip != "" || child == nil || child.ChildID == nil || *child.ChildID != "agent-7" || !child.IsChild {
		t.Fatalf("child = %+v %q", child, skip)
	}
	if !child.ModelConflict || child.Model != nil {
		t.Fatalf("model conflict = %+v", child)
	}

	if _, skip := ParseClaudeLine(`{"type":"user","sessionId":"s","message":{"id":"m"}}`, false, parseNow); skip != "not-assistant" {
		t.Fatalf("skip = %q", skip)
	}
	if _, skip := ParseClaudeLine(`{"type":"assistant","sessionId":"s","timestamp":"2026-11-17T10:00:00Z","message":{"id":"m","usage":{"input_tokens":-1,"output_tokens":1}}}`, false, parseNow); skip != "bad-counter" {
		t.Fatalf("skip = %q", skip)
	}
}

func TestParseCodexFormsAndConstraints(t *testing.T) {
	line := `{"type":"token_usage_record","timestamp":"2026-11-17T10:00:00Z","payload":{
		"session_id":"root-1","thread_id":"thread-1","turn_id":"turn-1","root_turn_id":"turn-1",
		"response_id":"resp-1","usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120,
		"cached_input_tokens":40,"reasoning_output_tokens":5,"cache_write_input_tokens":3,
		"total_token_usage":{"input_tokens":999}}}}`
	item, context, skip := ParseCodexLine(line, "r.jsonl", parseNow)
	if skip != "" || item == nil || context != nil {
		t.Fatalf("parse = %+v %+v %q", item, context, skip)
	}
	if item.AllInput != 100 || item.AllOutput != 20 || item.Provenance != "root-1" || item.ItemID != "thread-1|resp-1" {
		t.Fatalf("item = %+v", item)
	}
	if item.Details.CacheRead == nil || *item.Details.CacheRead != 40 || *item.Details.Reasoning != 5 || *item.Details.CacheWrite != 3 {
		t.Fatalf("details = %+v", item.Details)
	}

	tokenCount := `{"timestamp":"2026-11-17T10:00:00Z","payload":{"type":"token_count",
		"session_id":"root-1","thread_id":"thread-1","response_id":"resp-2",
		"info":{"last_token_usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}}`
	if item, _, skip := ParseCodexLine(tokenCount, "r.jsonl", parseNow); skip != "" || item.AllInput != 10 {
		t.Fatalf("delta = %+v %q", item, skip)
	}

	contextLine := `{"type":"turn_context","payload":{"turn_id":"t1","model":"gpt-5.6-luna","cwd":"/home/user/repos/alpha"}}`
	_, context, skip = ParseCodexLine(contextLine, "r.jsonl", parseNow)
	if skip != "" || context == nil || context.RootTurnID != "t1" || context.Cwd == nil {
		t.Fatalf("context = %+v %q", context, skip)
	}

	badConstraint := `{"timestamp":"2026-11-17T10:00:00Z","payload":{"session_id":"r","thread_id":"t","response_id":"x",
		"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":13}}}`
	if _, _, skip := ParseCodexLine(badConstraint, "r.jsonl", parseNow); skip != "bad-constraint" {
		t.Fatalf("constraint = %q", skip)
	}
	if _, _, skip := ParseCodexLine(`{"type":"session_meta","payload":{}}`, "r.jsonl", parseNow); skip != "non-usage" {
		t.Fatalf("chatter = %q", skip)
	}
	if _, _, skip := ParseCodexLine(`{"type":"token_usage_record","payload":{}}`, "r.jsonl", parseNow); skip != "unsupported" {
		t.Fatalf("record = %q", skip)
	}
}

func TestParseAgyLeadChildAndSummaries(t *testing.T) {
	lead := `{"source":"MODEL","type":"PLANNER_RESPONSE","step_index":0,"created_at":"2026-11-17T10:00:00Z",
		"input_tokens":100,"output_tokens":30,"cache_read_tokens":11,"model":"antigravity-1"}`
	item, skip := ParseAgyLine(lead, "conv-1", nil, parseNow)
	if skip != "" || item == nil || item.ItemID != "conv-1:0" || item.AllInput != 111 || item.AllOutput != 30 {
		t.Fatalf("item = %+v %q", item, skip)
	}
	parent := "conv-parent"
	child, skip := ParseAgyLine(lead, "conv-child", &AgyConversationMeta{ParentID: &parent}, parseNow)
	if skip != "" || child == nil || child.SessionID != "conv-parent" || child.ChildID == nil || *child.ChildID != "conv-child" || !child.IsChild {
		t.Fatalf("child = %+v %q", child, skip)
	}
	if _, skip := ParseAgyLine(`{"source":"USER","type":"PLANNER_RESPONSE"}`, "conv-1", nil, parseNow); skip != "non-usage" {
		t.Fatalf("skip = %q", skip)
	}

	dir := t.TempDir()
	dbPath := filepath.Join(dir, "conversation_summaries.db")
	dsn := (&url.URL{Scheme: "file", Path: dbPath}).String()
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := conn.Exec(`CREATE TABLE conversation_summaries (
		conversation_id TEXT, workspace_uris TEXT, parent_conversation_id TEXT)`); err != nil {
		t.Fatal(err)
	}
	if _, err := conn.Exec(`INSERT INTO conversation_summaries VALUES
		('conv-1', '["file:///home/user/repos/alpha"]', NULL),
		('conv-child', 'file:///home/user/repos/beta', 'conv-1')`); err != nil {
		t.Fatal(err)
	}
	_ = conn.Close()

	summaries := ReadAgySummaries(dbPath, dir)
	if len(summaries) != 2 {
		t.Fatalf("summaries = %+v", summaries)
	}
	if summaries["conv-1"].Cwd == nil || *summaries["conv-1"].Cwd != "/home/user/repos/alpha" {
		t.Fatalf("cwd = %+v", summaries["conv-1"])
	}
	if summaries["conv-child"].ParentID == nil || *summaries["conv-child"].ParentID != "conv-1" {
		t.Fatalf("parent = %+v", summaries["conv-child"])
	}

	outside := t.TempDir()
	escapedDB := filepath.Join(outside, "conversation_summaries.db")
	if err := os.WriteFile(escapedDB, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "escape.db")
	if err := os.Symlink(escapedDB, link); err != nil {
		t.Fatal(err)
	}
	if got := ReadAgySummaries(link, dir); len(got) != 0 {
		t.Fatalf("escape = %+v", got)
	}
	if got := ReadAgySummaries(filepath.Join(dir, "missing.db"), dir); len(got) != 0 {
		t.Fatalf("missing = %+v", got)
	}
}
