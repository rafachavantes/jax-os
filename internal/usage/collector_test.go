package usage

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

type usageTestEnv struct {
	root      string
	handle    *db.DbHandle
	roots     NativeRoots
	collector *Collector
	now       time.Time
}

func (e *usageTestEnv) advance(seconds int) { e.now = e.now.Add(time.Duration(seconds) * time.Second) }

func enabledTestSettings() (core.GeneralSettings, error) {
	settings := core.DefaultSettings("/home/test")
	settings.Integrations.Agents = core.AgentIntegrations{Claude: true, Codex: true, Opencode: true, Agy: true}
	return settings, nil
}

func newUsageTestEnv(t *testing.T) *usageTestEnv {
	t.Helper()
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "jaxos")
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	roots := NativeRoots{
		Claude:           filepath.Join(root, "claude"),
		Codex:            filepath.Join(root, "codex"),
		OpenCodeDataRoot: filepath.Join(root, "opencode"),
		OpenCodeDB:       filepath.Join(root, "opencode", "opencode.db"),
		Agy:              filepath.Join(root, "agy", "brain"),
		AgySummariesDB:   filepath.Join(root, "agy", "conversation_summaries.db"),
	}
	for _, dir := range []string{roots.Claude, roots.Codex, roots.OpenCodeDataRoot, roots.Agy, filepath.Dir(roots.AgySummariesDB)} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	handle, err := db.OpenInMemory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = handle.Close() })
	env := &usageTestEnv{root: root, handle: handle, roots: roots, now: time.Date(2026, 11, 18, 12, 0, 0, 0, time.UTC)}
	env.collector = NewCollector(CollectorOptions{
		DB:        handle,
		JaxosHome: jaxosHome,
		UserHome:  filepath.Join(root, "home"),
		Roots:     &StartupConfig{Roots: roots},
		Settings:  enabledTestSettings,
		Now:       func() time.Time { return env.now },
		ReposRoot: filepath.Join(root, "repos"),
	})
	return env
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func claudeLine(id, session, timestamp string) string {
	return `{"type":"assistant","sessionId":"` + session + `","timestamp":"` + timestamp + `",` +
		`"message":{"id":"` + id + `","model":"claude-sonnet-5-5","usage":{"input_tokens":10,"output_tokens":5}}}`
}

func codexLines(responseID string) string {
	return `{"type":"turn_context","payload":{"turn_id":"turn-1","model":"gpt-5.6-luna"}}` + "\n" +
		`{"type":"token_usage_record","timestamp":"2026-11-17T10:00:00Z","payload":{"session_id":"root-1",` +
		`"thread_id":"thread-1","turn_id":"turn-1","response_id":"` + responseID + `",` +
		`"usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120,"cached_input_tokens":40}}}` + "\n"
}

func agyLine() string {
	return `{"source":"MODEL","type":"PLANNER_RESPONSE","step_index":0,"created_at":"2026-11-17T10:00:00Z",` +
		`"input_tokens":50,"output_tokens":10,"cache_read_tokens":5,"model":"antigravity-1"}` + "\n"
}

func createOpenCodeDB(t *testing.T, path string, withV2 bool) {
	t.Helper()
	conn, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()
	statements := []string{
		`CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT)`,
		`CREATE TABLE migration (id TEXT)`,
		`CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT)`,
	}
	if withV2 {
		statements = append(statements, `CREATE TABLE session_message (id TEXT, session_id TEXT, type TEXT, time_created INTEGER, time_updated INTEGER, data TEXT)`)
	}
	for _, statement := range statements {
		if _, err := conn.Exec(statement); err != nil {
			t.Fatal(err)
		}
	}
	v1 := `{"role":"assistant","tokens":{"input":100,"output":30,"reasoning":7,"read":11,"write":5},` +
		`"modelID":"model-x","providerID":"provider-x","agent":"build","cost":12.5,"created":1794909600000}`
	if _, err := conn.Exec(`INSERT INTO message VALUES ('msg-1','ses-v1',1794909600000,1794909600000,?)`, v1); err != nil {
		t.Fatal(err)
	}
	if withV2 {
		v2 := `{"tokens":{"input":10,"output":5,"reasoning":1,"cache":{"read":2,"write":1}},` +
			`"model":{"id":"model-y","providerID":"provider-y"},"time":{"created":1794909600000},"cost":1.5}`
		if _, err := conn.Exec(`INSERT INTO session_message VALUES ('smsg-1','ses-v2','assistant',1794909600000,1794909600000,?)`, v2); err != nil {
			t.Fatal(err)
		}
	}
}

func findStatus(t *testing.T, handle *db.DbHandle, source string) *db.SourceCoverage {
	t.Helper()
	statuses, err := db.GetNativeSourceStatuses(context.Background(), handle.Reader())
	if err != nil {
		t.Fatal(err)
	}
	for index := range statuses {
		if statuses[index].Source == source {
			return &statuses[index]
		}
	}
	return nil
}

func TestCollectorEndToEndFourHarnesses(t *testing.T) {
	env := newUsageTestEnv(t)
	writeFile(t, filepath.Join(env.roots.Claude, "proj", "sess.jsonl"), claudeLine("m1", "sess-1", "2026-11-17T10:00:00Z")+"\n")
	writeFile(t, filepath.Join(env.roots.Codex, "2026", "11", "17", "rollout-a.jsonl"), codexLines("resp-1"))
	writeFile(t, filepath.Join(env.roots.Agy, "conv-1", ".system_generated", "logs", "transcript.jsonl"), agyLine())
	createOpenCodeDB(t, env.roots.OpenCodeDB, true)

	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	for _, source := range []string{"claude", "codex", "opencode", "agy"} {
		status := findStatus(t, env.handle, source)
		if status == nil || status.State != "available" {
			t.Fatalf("%s status = %+v", source, status)
		}
	}
	snapshot, err := db.QueryTokensUsage(context.Background(), env.handle.Reader(), db.UsageQueryParams{Range: 30}, 1795003200)
	if err != nil {
		t.Fatal(err)
	}
	// Claude 15 + Codex 120 + OpenCode v1 153 + v2 19 + Agy 65 = 372.
	if snapshot.TotalTokens != 372 {
		t.Fatalf("total = %d (%+v)", snapshot.TotalTokens, snapshot.ByAgent)
	}
	if len(snapshot.Daily) != 30 || snapshot.Sessions.Lead != 5 {
		t.Fatalf("snapshot = %+v", snapshot)
	}
}

func TestOpenCodeSchemaFailClosed(t *testing.T) {
	env := newUsageTestEnv(t)
	createOpenCodeDB(t, env.roots.OpenCodeDB, false)
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	status := findStatus(t, env.handle, "opencode")
	if status == nil || status.State != "incompatible" {
		t.Fatalf("status = %+v", status)
	}
	found := false
	for _, warning := range status.Warnings {
		if warning == "schema-fail-closed" {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings = %v", status.Warnings)
	}
}

func TestCollectorSymlinkEscapeRejected(t *testing.T) {
	env := newUsageTestEnv(t)
	outside := filepath.Join(env.root, "outside.jsonl")
	writeFile(t, outside, claudeLine("outside", "sess-out", "2026-11-17T10:00:00Z"))
	link := filepath.Join(env.roots.Claude, "proj", "link.jsonl")
	if err := os.MkdirAll(filepath.Dir(link), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, link); err != nil {
		t.Fatal(err)
	}
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	var items int
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM native_usage_items").Scan(&items)
	}); err != nil {
		t.Fatal(err)
	}
	if items != 0 {
		t.Fatalf("items = %d", items)
	}
	status := findStatus(t, env.handle, "claude")
	found := false
	for _, warning := range status.Warnings {
		if warning == "symlink-escape" {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings = %v", status.Warnings)
	}
}

func TestCollectorTruncationAndOversizedLine(t *testing.T) {
	env := newUsageTestEnv(t)
	path := filepath.Join(env.roots.Claude, "proj", "sess.jsonl")
	writeFile(t, path, `{"type":"assistant","sessionId":"sess-1","timestamp":"2026-11-17T10:00:00Z","padding":"`+
		strings.Repeat("x", 500)+`","message":{"id":"m1","usage":{"input_tokens":10,"output_tokens":5}}}`+"\n")
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	// Same inode truncation advances the generation and keeps measured identities.
	if err := os.Truncate(path, 0); err != nil {
		t.Fatal(err)
	}
	writeFile(t, path, claudeLine("m2", "sess-1", "2026-11-17T11:00:00Z")+"\n")
	env.advance(61)
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	checkpoint, err := db.GetFileCheckpoint(context.Background(), env.handle.Reader(), "claude", "proj/sess.jsonl")
	if err != nil || checkpoint == nil {
		t.Fatalf("checkpoint = %+v %v", checkpoint, err)
	}
	if !strings.Contains(checkpoint.Generation, ":") {
		t.Fatalf("generation = %q", checkpoint.Generation)
	}
	var items int
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM native_usage_items").Scan(&items)
	}); err != nil {
		t.Fatal(err)
	}
	if items != 2 {
		t.Fatalf("items after truncation = %d", items)
	}

	oversized := strings.Repeat("x", jsonlMaxLineBytes+1024) + "\n" +
		claudeLine("m3", "sess-1", "2026-11-17T12:00:00Z") + "\n"
	writeFile(t, path, oversized)
	env.advance(61)
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	status := findStatus(t, env.handle, "claude")
	found := false
	for _, warning := range status.Warnings {
		if warning == "line-too-long" {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings = %v", status.Warnings)
	}
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM native_usage_items").Scan(&items)
	}); err != nil {
		t.Fatal(err)
	}
	if items != 3 {
		t.Fatalf("items after oversized line = %d", items)
	}
}

func TestResolveUsageProjectsLadder(t *testing.T) {
	env := newUsageTestEnv(t)
	reposRoot := filepath.Join(env.root, "repos")
	live := filepath.Join(reposRoot, "alpha", ".worktrees", "branch")
	gone := filepath.Join(reposRoot, "beta-branch")
	item := func(itemID string, cwd *string) db.NativeUsageItem {
		value := db.NativeUsageItem{
			Harness: "claude", ItemID: itemID, SessionID: itemID, Provenance: "lead", Agent: "Claude Code",
			Ts: 1794909600, UpdatedTs: 1794909600, Day: "2026-11-17", AllInput: 1, AllOutput: 1,
			Cwd: cwd,
		}
		return value
	}
	for _, value := range []db.NativeUsageItem{
		item("live", &live),
		item("gone", &gone),
		item("event", nil),
	} {
		if _, err := db.UpsertNativeUsageItem(context.Background(), env.handle.Writer(), value); err != nil {
			t.Fatal(err)
		}
	}
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_events (ts, project, type, source, emitter, payload, delivery, harness_session)
			 VALUES ('2026-11-17T10:00:00Z', 'gamma', 'turn-stopped', 'deterministic', 'hook', '{}', 'delivered', 'event')`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	deps := ProjectResolverDeps{
		ReposRoot: reposRoot,
		DirExists: func(path string) bool { return path == live },
		Owner:     func(_ context.Context, path string) string { return "alpha" },
		KnownProjects: func() []string {
			return []string{"alpha", "beta"}
		},
	}
	resolved, failed := ResolveUsageProjects(context.Background(), env.handle, deps)
	if resolved != 3 || failed != 0 {
		t.Fatalf("resolved = %d failed = %d", resolved, failed)
	}
	projects := map[string]string{}
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		rows, err := tx.QueryContext(context.Background(), "SELECT item_id, project FROM native_usage_items")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var itemID string
			var project sql.NullString
			if err := rows.Scan(&itemID, &project); err != nil {
				return err
			}
			projects[itemID] = project.String
		}
		return rows.Err()
	}); err != nil {
		t.Fatal(err)
	}
	if projects["live"] != "alpha" || projects["gone"] != "beta" || projects["event"] != "gamma" {
		t.Fatalf("projects = %v", projects)
	}
}

func TestRunCatchUpLoopCatchUpAndDeadline(t *testing.T) {
	env := newUsageTestEnv(t)
	writeFile(t, filepath.Join(env.roots.Claude, "proj", "sess.jsonl"), claudeLine("m1", "sess-1", "2026-11-17T10:00:00Z")+"\n")
	result, err := env.collector.RunCatchUpLoop(context.Background(), 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !result.CaughtUp || result.Passes != 1 || len(result.Sources) != 4 {
		t.Fatalf("result = %+v", result)
	}

	// A file larger than one pass keeps a source indexing; a zero deadline stops.
	env.advance(61)
	padding := strings.Repeat("x", jsonlMaxLineBytes-200)
	var big strings.Builder
	for i := 0; i < 20; i++ {
		big.WriteString(`{"type":"assistant","sessionId":"sess-big","timestamp":"2026-11-17T10:00:00Z","padding":"` + padding + `",`)
		big.WriteString(`"message":{"id":"big-` + strconv.Itoa(i) + `","usage":{"input_tokens":1,"output_tokens":1}}}` + "\n")
	}
	writeFile(t, filepath.Join(env.roots.Claude, "proj", "big.jsonl"), big.String())
	result, err = env.collector.RunCatchUpLoop(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	if result.CaughtUp || result.Passes != 1 {
		t.Fatalf("deadline result = %+v", result)
	}
}

func TestRunCatchUpLoopSerializesConcurrentCalls(t *testing.T) {
	env := newUsageTestEnv(t)
	var wait sync.WaitGroup
	for i := 0; i < 4; i++ {
		wait.Add(1)
		go func() {
			defer wait.Done()
			if _, err := env.collector.RunCatchUpLoop(context.Background(), time.Second); err != nil {
				t.Error(err)
			}
		}()
	}
	wait.Wait()
	statuses, err := db.GetNativeSourceStatuses(context.Background(), env.handle.Reader())
	if err != nil || len(statuses) != 4 {
		t.Fatalf("statuses = %+v %v", statuses, err)
	}
}

func TestDiscoveryAdvancesPast64EntriesDirectory(t *testing.T) {
	env := newUsageTestEnv(t)
	const largeDirFiles = 70
	for i := 0; i < largeDirFiles; i++ {
		name := "s" + strconv.Itoa(100+i) + ".jsonl"
		id := "msg-" + strconv.Itoa(i)
		session := "sess-" + strconv.Itoa(i)
		writeFile(t, filepath.Join(env.roots.Claude, "proj-a", name), claudeLine(id, session, "2026-11-17T10:00:00Z")+"\n")
	}
	writeFile(t, filepath.Join(env.roots.Claude, "proj-b", "extra.jsonl"), claudeLine("msg-extra", "sess-extra", "2026-11-17T10:00:00Z")+"\n")

	result, err := env.collector.RunCatchUpLoop(context.Background(), 10*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !result.CaughtUp || result.Passes < 2 {
		t.Fatalf("catch-up = %+v", result)
	}
	status := findStatus(t, env.handle, "claude")
	if status == nil || status.State != "available" {
		t.Fatalf("claude status = %+v", status)
	}
	totalFiles, err := db.CountSourceFiles(context.Background(), env.handle.Reader(), "claude")
	if err != nil || totalFiles != largeDirFiles+1 {
		t.Fatalf("discovered files = %d err = %v", totalFiles, err)
	}
	snapshot, err := db.QueryTokensUsage(context.Background(), env.handle.Reader(), db.UsageQueryParams{Range: 30}, env.now.Unix())
	if err != nil {
		t.Fatal(err)
	}
	// Each claudeLine contributes 10 input + 5 output = 15 tokens.
	wantTokens := int64((largeDirFiles + 1) * 15)
	if snapshot.TotalTokens != wantTokens {
		t.Fatalf("tokens = %d want %d", snapshot.TotalTokens, wantTokens)
	}
}

func TestOpenCodeRecoversFromNullProgress(t *testing.T) {
	env := newUsageTestEnv(t)
	opencodeEnabled := false
	env.collector.opts.Settings = func() (core.GeneralSettings, error) {
		settings := core.DefaultSettings("/home/test")
		settings.Integrations.Agents = core.AgentIntegrations{Claude: false, Codex: false, Opencode: opencodeEnabled, Agy: false}
		return settings, nil
	}
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	status := findStatus(t, env.handle, "opencode")
	if status == nil || status.State != "disabled" {
		t.Fatalf("initial status = %+v", status)
	}

	// Re-enable OpenCode with a valid DB; the persisted row still has NULL progress.
	createOpenCodeDB(t, env.roots.OpenCodeDB, true)
	opencodeEnabled = true
	env.advance(61)
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	status = findStatus(t, env.handle, "opencode")
	if status == nil || status.State != "available" || len(status.Warnings) != 0 {
		t.Fatalf("recovered status = %+v", status)
	}
	snapshot, err := db.QueryTokensUsage(context.Background(), env.handle.Reader(), db.UsageQueryParams{Range: 30}, env.now.Unix())
	if err != nil {
		t.Fatal(err)
	}
	// OpenCode v1 153 + v2 19 = 172.
	if snapshot.TotalTokens != 172 {
		t.Fatalf("tokens = %d want 172", snapshot.TotalTokens)
	}
}

func TestJsonlEmptyAndUnsupportedOnlyRootsReportEmpty(t *testing.T) {
	env := newUsageTestEnv(t)
	// Claude root exists and is completely empty.
	// Codex root exists and contains only unsupported files.
	writeFile(t, filepath.Join(env.roots.Codex, "notes.txt"), "not a transcript\n")
	writeFile(t, filepath.Join(env.roots.Codex, "2026", "11", "17", "other.json"), "{}\n")
	// Agy root exists and contains only unsupported files.
	writeFile(t, filepath.Join(env.roots.Agy, "conv-1", "README.md"), "ignored\n")

	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatal(err)
	}
	for _, source := range []string{"claude", "codex", "agy"} {
		status := findStatus(t, env.handle, source)
		if status == nil || status.State != "empty" {
			t.Fatalf("%s status = %+v want state=empty", source, status)
		}
		for _, warning := range status.Warnings {
			if warning == "read-failed" {
				t.Fatalf("%s unexpected read-failed warning: %+v", source, status)
			}
		}
	}
}

func TestCollectorPropagatesRollupErrorAndKeepsSourceFailurePartialSuccess(t *testing.T) {
	env := newUsageTestEnv(t)
	writeFile(t, filepath.Join(env.roots.Claude, "proj", "sess.jsonl"), claudeLine("m1", "sess-1", "2026-11-17T10:00:00Z")+"\n")
	// OpenCode DB is intentionally missing: source fails safely, DB stays healthy.
	result, err := env.collector.RunCatchUpLoop(context.Background(), 5*time.Second)
	if err != nil {
		t.Fatalf("partial source failure should succeed when warning persisted: %v", err)
	}
	if !result.CaughtUp {
		t.Fatalf("result = %+v", result)
	}
	opencode := findStatus(t, env.handle, "opencode")
	if opencode == nil || opencode.State != "unavailable" {
		t.Fatalf("opencode status = %+v", opencode)
	}

	// A clean pass after daily completion must not rewrite the summary tables.
	if err := env.handle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`CREATE TRIGGER fail_rollup_delete BEFORE DELETE ON native_usage_days
			 BEGIN SELECT RAISE(ABORT, 'rollup failed'); END`)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if err := env.collector.RunPass(context.Background()); err != nil {
		t.Fatalf("clean pass should skip summary writes: %v", err)
	}

	// A material input change forces a summary rebuild and propagates the error.
	writeFile(t, filepath.Join(env.roots.Claude, "proj", "sess.jsonl"),
		claudeLine("m1", "sess-1", "2026-11-17T10:00:00Z")+"\n"+
			claudeLine("m2", "sess-1", "2026-11-17T11:00:00Z")+"\n")
	env.advance(61)
	if err := env.collector.RunPass(context.Background()); err == nil {
		t.Fatal("expected RunPass error when rollup fails")
	}
	if _, err := env.collector.RunCatchUpLoop(context.Background(), time.Second); err == nil {
		t.Fatal("expected RunCatchUpLoop error when rollup fails")
	}
}
