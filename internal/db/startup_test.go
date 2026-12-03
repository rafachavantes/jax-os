package db

import (
	"database/sql"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func insertMutationRow(t *testing.T, w *DbWriter, kind string) int64 {
	t.Helper()
	var id int64
	err := w.WriteTx(testCtx(), func(tx *Tx) error {
		result, err := tx.ExecContext(testCtx(),
			"INSERT INTO mutations (ts, kind, ok, error, payload) VALUES ('2026-12-03T00:00:00.000Z', ?, NULL, NULL, '{}')", kind)
		if err != nil {
			return err
		}
		id, err = result.LastInsertId()
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return id
}

func TestParseLogLines(t *testing.T) {
	raw := "{\"kind\":\"a\"}\n\n  \nnot json\n[1,2]\nnull\n{\"kind\":\"b\"}\r\n"
	entries, skipped := ParseLogLines(raw)
	if len(entries) != 2 || skipped != 3 {
		t.Fatalf("entries=%d skipped=%d", len(entries), skipped)
	}
	if entries[0]["kind"] != "a" || entries[1]["kind"] != "b" {
		t.Fatalf("entries = %+v", entries)
	}
}

func TestImportMutationsLog(t *testing.T) {
	t.Run("imports and renames", func(t *testing.T) {
		h := openMemory(t)
		dir := t.TempDir()
		logPath := filepath.Join(dir, "mutations.log")
		if err := os.WriteFile(logPath, []byte("{\"kind\":\"a\"}\nnot json\n{\"kind\":\"b\"}\n[1]\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := ImportMutationsLog(testCtx(), h.Writer(), logPath); err != nil {
			t.Fatal(err)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 2 {
			t.Fatalf("count = %d", got)
		}
		if _, err := os.Stat(logPath + ".imported"); err != nil {
			t.Fatalf("marker missing: %v", err)
		}
		if _, err := os.Stat(logPath); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("log should be renamed: %v", err)
		}

		if err := os.WriteFile(logPath, []byte("{\"kind\":\"c\"}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := ImportMutationsLog(testCtx(), h.Writer(), logPath); err != nil {
			t.Fatal(err)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 2 {
			t.Fatalf("marker guard failed, count = %d", got)
		}
	})

	t.Run("skips non-empty table", func(t *testing.T) {
		h := openMemory(t)
		insertMutationRow(t, h.Writer(), "existing")
		logPath := filepath.Join(t.TempDir(), "mutations.log")
		if err := os.WriteFile(logPath, []byte("{\"kind\":\"a\"}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := ImportMutationsLog(testCtx(), h.Writer(), logPath); err != nil {
			t.Fatal(err)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != 1 {
			t.Fatalf("count = %d", got)
		}
		if _, err := os.Stat(logPath); err != nil {
			t.Fatalf("log must remain: %v", err)
		}
	})

	t.Run("missing log is a no-op", func(t *testing.T) {
		h := openMemory(t)
		if err := ImportMutationsLog(testCtx(), h.Writer(), filepath.Join(t.TempDir(), "none.log")); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("concurrent import does not duplicate rows", func(t *testing.T) {
		dir := t.TempDir()
		dbPath := filepath.Join(dir, "jaxos.db")
		logPath := filepath.Join(dir, "mutations.log")
		if err := os.WriteFile(logPath, []byte("{\"kind\":\"a\"}\n{\"kind\":\"b\"}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		h1, err := OpenFile(testCtx(), dbPath)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = h1.Close() }()
		h2, err := OpenFile(testCtx(), dbPath)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = h2.Close() }()

		start := make(chan struct{})
		errs := make(chan error, 2)
		for _, h := range []*DbHandle{h1, h2} {
			go func(handle *DbHandle) {
				<-start
				errs <- ImportMutationsLog(testCtx(), handle.Writer(), logPath)
			}(h)
		}
		close(start)
		for range 2 {
			if err := <-errs; err != nil {
				t.Fatalf("concurrent import err: %v", err)
			}
		}
		if got := scanReaderOne[int](t, h1.Reader(), "SELECT COUNT(*) FROM mutations"); got != 2 {
			t.Fatalf("count = %d, want 2", got)
		}
		if _, err := os.Stat(logPath + ".imported"); err != nil {
			t.Fatalf("marker missing: %v", err)
		}
	})
}

func TestAbandonInjectingAnswers(t *testing.T) {
	h := openMemory(t)
	w := h.Writer()
	injectingMutation := insertMutationRow(t, w, "answer-inject")
	doneMutation := insertMutationRow(t, w, "answer-inject")
	execWrite(t, w,
		"INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, claimed_at, status, mutation_id) VALUES (1,'structured','tu-1','2026-12-03T00:00:00.000Z','injecting',"+itoa(injectingMutation)+")",
		"INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, claimed_at, status, mutation_id) VALUES (2,'structured','tu-2','2026-12-03T00:00:00.000Z','done',"+itoa(doneMutation)+")")

	count, err := AbandonInjectingAnswers(testCtx(), w)
	if err != nil {
		t.Fatal(err)
	}
	if count != 1 {
		t.Fatalf("count = %d", count)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT status FROM workflow_answer_claims WHERE source_event_id = 1"); got != "abandoned" {
		t.Fatalf("injecting status = %q", got)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT status FROM workflow_answer_claims WHERE source_event_id = 2"); got != "done" {
		t.Fatalf("done status = %q", got)
	}
	var ok sql.NullInt64
	var errMsg, payload string
	err = w.probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(), "SELECT ok, error, payload FROM mutations WHERE id = ?", injectingMutation).
			Scan(&ok, &errMsg, &payload)
	})
	if err != nil {
		t.Fatal(err)
	}
	if !ok.Valid || ok.Int64 != 0 || errMsg != RecoveryError {
		t.Fatalf("mutation = %v %q", ok, errMsg)
	}
	if !strings.Contains(payload, `"outcome":"abandoned"`) {
		t.Fatalf("payload = %s", payload)
	}
}

func itoa(v int64) string { return strconv.FormatInt(v, 10) }

func TestOpenHomeCoexistence(t *testing.T) {
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "jaxos-home")
	userHome := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", filepath.Join(userHome, "no-claude"))
	t.Setenv("CODEX_HOME", filepath.Join(userHome, "no-codex"))

	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	h, err := OpenFile(testCtx(), filepath.Join(jaxosHome, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	claimMutation := insertMutationRow(t, h.Writer(), "answer-inject")
	execWrite(t, h.Writer(),
		"INSERT INTO workflow_answer_claims (source_event_id, kind, tool_use_id, claimed_at, status, mutation_id) VALUES (7,'structured','tu','2026-12-03T00:00:00.000Z','injecting',"+itoa(claimMutation)+")")
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}

	reopened, err := OpenHome(testCtx(), jaxosHome, userHome, "")
	if err != nil {
		t.Fatalf("OpenHome: %v", err)
	}
	defer func() { _ = reopened.Close() }()
	if got := scanReaderOne[string](t, reopened.Reader(), "SELECT status FROM workflow_answer_claims WHERE source_event_id = 7"); got != "injecting" {
		t.Fatalf("claim status = %q (must stay injecting)", got)
	}
	var ok sql.NullInt64
	err = reopened.Writer().probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(), "SELECT ok FROM mutations WHERE id = ?", claimMutation).Scan(&ok)
	})
	if err != nil {
		t.Fatal(err)
	}
	if ok.Valid {
		t.Fatalf("mutation ok = %v (must stay NULL)", ok)
	}
	if got := scanReaderOne[int](t, reopened.Reader(), "SELECT COUNT(*) FROM rule_docs"); got != 5 {
		t.Fatalf("rule_docs = %d", got)
	}
}

func TestOpenHomeCreatesDirectory(t *testing.T) {
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "created")
	userHome := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", filepath.Join(userHome, "no-claude"))
	t.Setenv("CODEX_HOME", filepath.Join(userHome, "no-codex"))
	h, err := OpenHome(testCtx(), jaxosHome, userHome, "")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	info, err := os.Stat(jaxosHome)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o700 {
		t.Fatalf("mode = %o", info.Mode().Perm())
	}
}

func writeRuleFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestReadLegacyRuleFiles(t *testing.T) {
	userHome := t.TempDir()
	claudePath := filepath.Join(userHome, ".claude", "CLAUDE.md")
	codexPath := filepath.Join(userHome, ".codex", "AGENTS.md")
	claudeRaw, codexRaw, err := ReadLegacyRuleFiles(userHome, "", "")
	if err != nil || claudeRaw != nil || codexRaw != nil {
		t.Fatalf("missing: %v %v %v", claudeRaw, codexRaw, err)
	}
	writeRuleFile(t, claudePath, "claude rules")
	writeRuleFile(t, codexPath, "codex rules")
	claudeRaw, codexRaw, err = ReadLegacyRuleFiles(userHome, "", "")
	if err != nil || claudeRaw == nil || *claudeRaw != "claude rules" || codexRaw == nil || *codexRaw != "codex rules" {
		t.Fatalf("read: %v %v %v", claudeRaw, codexRaw, err)
	}
	if err := os.MkdirAll(filepath.Join(userHome, "bad", "CLAUDE.md"), 0o700); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ReadLegacyRuleFiles(userHome, filepath.Join(userHome, "bad"), ""); err == nil {
		t.Fatal("directory read must fail")
	}
}

func TestSeedRuleDocsEmptyImportsLegacy(t *testing.T) {
	h := openMemory(t)
	userHome := t.TempDir()
	writeRuleFile(t, filepath.Join(userHome, ".claude", "CLAUDE.md"), "claude rules\n")
	writeRuleFile(t, filepath.Join(userHome, ".codex", "AGENTS.md"), "codex rules\n")
	readSources := func() (SeedSources, error) {
		starter, err := ReadEmbeddedStarterRuleDocs()
		if err != nil {
			return SeedSources{}, err
		}
		claudeRaw, codexRaw, err := ReadLegacyRuleFiles(userHome, "", "")
		if err != nil {
			return SeedSources{}, err
		}
		return SeedSources{Starter: starter, ClaudeRaw: claudeRaw, CodexRaw: codexRaw}, nil
	}
	if err := SeedRuleDocsIfNeeded(testCtx(), h.Writer(), readSources, ReadEmbeddedStarterRuleDocs); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM rule_docs"); got != 5 {
		t.Fatalf("slots = %d", got)
	}
	global := scanReaderOne[string](t, h.Reader(), "SELECT content FROM rule_docs WHERE slot = 'global'")
	if !strings.Contains(global, "## Your existing rules (imported)") || !strings.Contains(global, "claude rules") {
		t.Fatalf("global = %q", global)
	}
	if strings.Contains(global, "codex rules") {
		t.Fatal("claude must win over codex")
	}
	for _, slot := range []string{"claude", "codex", "opencode", "agy"} {
		starter, err := ReadEmbeddedStarterRuleDocs()
		if err != nil {
			t.Fatal(err)
		}
		rawBySlot := map[string]string{"claude": starter.Claude, "codex": starter.Codex, "opencode": starter.Opencode, "agy": starter.Agy}
		want := rawBySlot[slot]
		if want != "" {
			want = core.Norm(want)
		}
		if got := scanReaderOne[string](t, h.Reader(), "SELECT content FROM rule_docs WHERE slot = ?", slot); got != want {
			t.Fatalf("slot %s mismatch", slot)
		}
	}
}

func TestSeedRuleDocsRecoverableReadError(t *testing.T) {
	h := openMemory(t)
	userHome := t.TempDir()
	if err := os.MkdirAll(filepath.Join(userHome, ".claude", "CLAUDE.md"), 0o700); err != nil {
		t.Fatal(err)
	}
	readSources := func() (SeedSources, error) {
		starter, err := ReadEmbeddedStarterRuleDocs()
		if err != nil {
			return SeedSources{}, err
		}
		claudeRaw, codexRaw, err := ReadLegacyRuleFiles(userHome, "", "")
		if err != nil {
			return SeedSources{}, err
		}
		return SeedSources{Starter: starter, ClaudeRaw: claudeRaw, CodexRaw: codexRaw}, nil
	}
	if err := SeedRuleDocsIfNeeded(testCtx(), h.Writer(), readSources, ReadEmbeddedStarterRuleDocs); err == nil {
		t.Fatal("expected read error")
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM rule_docs"); got != 0 {
		t.Fatalf("table must stay empty, got %d", got)
	}

	if err := os.Remove(filepath.Join(userHome, ".claude", "CLAUDE.md")); err != nil {
		t.Fatal(err)
	}
	writeRuleFile(t, filepath.Join(userHome, ".claude", "CLAUDE.md"), "recovered rules\n")
	if err := SeedRuleDocsIfNeeded(testCtx(), h.Writer(), readSources, ReadEmbeddedStarterRuleDocs); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM rule_docs"); got != 5 {
		t.Fatalf("retry slots = %d", got)
	}
}

func TestSeedRuleDocsPartialBackfill(t *testing.T) {
	h := openMemory(t)
	execWrite(t, h.Writer(),
		"INSERT INTO rule_docs (slot, content, updated_at) VALUES ('global','existing global','t')",
		"INSERT INTO rule_docs (slot, content, updated_at) VALUES ('claude','existing claude','t')")
	readSources := func() (SeedSources, error) {
		t.Fatal("readSources must not be called for a partial table")
		return SeedSources{}, nil
	}
	starter := core.RuleDocs{
		Global: "new global\n", Claude: "new claude\n", Codex: "codex\n", Opencode: "opencode\n", Agy: "agy\n",
	}
	readStarter := func() (core.RuleDocs, error) { return starter, nil }
	if err := SeedRuleDocsIfNeeded(testCtx(), h.Writer(), readSources, readStarter); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM rule_docs"); got != 5 {
		t.Fatalf("slots = %d", got)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT content FROM rule_docs WHERE slot = 'global'"); got != "existing global" {
		t.Fatalf("existing global overwritten: %q", got)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT content FROM rule_docs WHERE slot = 'codex'"); got != "codex\n" {
		t.Fatalf("backfilled codex = %q", got)
	}
}

func TestSeedRuleDocsCompleteSkipsDisk(t *testing.T) {
	h := openMemory(t)
	for _, slot := range []string{"global", "claude", "codex", "opencode", "agy"} {
		execWrite(t, h.Writer(), "INSERT INTO rule_docs (slot, content, updated_at) VALUES ('"+slot+"','x','t')")
	}
	readSources := func() (SeedSources, error) { t.Fatal("no disk reads expected"); return SeedSources{}, nil }
	readStarter := func() (core.RuleDocs, error) { t.Fatal("no disk reads expected"); return core.RuleDocs{}, nil }
	if err := SeedRuleDocsIfNeeded(testCtx(), h.Writer(), readSources, readStarter); err != nil {
		t.Fatal(err)
	}
}

func TestReadStarterRuleDocsFromDir(t *testing.T) {
	dir := t.TempDir()
	files := map[string]string{
		"canonical.md": "g", "claude.md": "c", "codex.md": "x", "opencode.md": "o", "agy.md": "a",
	}
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	docs, err := ReadStarterRuleDocsFromDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if docs.Global != "g" || docs.Claude != "c" || docs.Codex != "x" || docs.Opencode != "o" || docs.Agy != "a" {
		t.Fatalf("docs = %+v", docs)
	}
}

func TestComputeSeed(t *testing.T) {
	starter := core.RuleDocs{Global: "g", Claude: "c", Codex: "", Opencode: "o", Agy: ""}
	claude := "legacy claude"
	seed := ComputeSeed(starter, &claude, nil)
	if seed.Global != "g\n\n\n## Your existing rules (imported)\n\nlegacy claude\n" {
		t.Fatalf("global = %q", seed.Global)
	}
	if seed.Codex != "" || seed.Agy != "" {
		t.Fatalf("empty exceptions must stay empty: %+v", seed)
	}
	if seed.Claude != "c\n" || seed.Opencode != "o\n" {
		t.Fatalf("exceptions = %+v", seed)
	}
}

func TestWriteGeneralSettings(t *testing.T) {
	h := openMemory(t)
	jaxosHome := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	data := core.DefaultSettings("/home/u")
	data.OwnerName = "Ada"
	if err := WriteGeneralSettings(testCtx(), h.Writer(), jaxosHome, data, now); err != nil {
		t.Fatal(err)
	}
	parsed, err := core.ReadGeneralSettings(jaxosHome, "/home/u")
	if err != nil || parsed.OwnerName != "Ada" {
		t.Fatalf("settings = %+v, err = %v", parsed, err)
	}
	var payload string
	err = h.Writer().probeRead(testCtx(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(testCtx(),
			"SELECT payload FROM mutations WHERE kind = 'general-settings-write'").Scan(&payload)
	})
	if err != nil {
		t.Fatal(err)
	}
	var parsedPayload map[string]any
	if err := json.Unmarshal([]byte(payload), &parsedPayload); err != nil {
		t.Fatal(err)
	}
	changed, ok := parsedPayload["changed"].([]any)
	if !ok || len(changed) != len(core.TopSettingKeys) {
		t.Fatalf("changed = %#v", parsedPayload["changed"])
	}
}

func TestWriteGeneralSettingsAuditUnavailable(t *testing.T) {
	h := openMemory(t)
	execWrite(t, h.Writer(), "ALTER TABLE mutations RENAME TO mutations_gone")
	jaxosHome := t.TempDir()
	err := WriteGeneralSettings(testCtx(), h.Writer(), jaxosHome, core.DefaultSettings("/h"), time.Now())
	if !errors.Is(err, ErrSettingsAuditUnavailable) {
		t.Fatalf("err = %v", err)
	}
	if _, statErr := os.Stat(filepath.Join(jaxosHome, "settings.json")); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("settings.json must not be written: %v", statErr)
	}
}

func TestSeedAgentsIfFirstRun(t *testing.T) {
	h := openMemory(t)
	jaxosHome := t.TempDir()
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	detected := func(name string) bool { return name == "claude" || name == "opencode" }
	seeded, err := SeedAgentsIfFirstRun(testCtx(), h.Writer(), jaxosHome, "/home/u", detected, now)
	if err != nil || !seeded {
		t.Fatalf("seeded=%v err=%v", seeded, err)
	}
	parsed, err := core.ReadGeneralSettings(jaxosHome, "/home/u")
	if err != nil {
		t.Fatal(err)
	}
	want := core.AgentIntegrations{Claude: true, Codex: false, Opencode: true, Agy: false}
	if parsed.Integrations.Agents != want {
		t.Fatalf("agents = %+v", parsed.Integrations.Agents)
	}
	if seeded, err := SeedAgentsIfFirstRun(testCtx(), h.Writer(), jaxosHome, "/home/u", detected, now); err != nil || seeded {
		t.Fatalf("second run seeded=%v err=%v", seeded, err)
	}

	malformedHome := t.TempDir()
	if err := os.WriteFile(filepath.Join(malformedHome, "settings.json"), []byte("{bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	if seeded, err := SeedAgentsIfFirstRun(testCtx(), h.Writer(), malformedHome, "/home/u", detected, now); err != nil || seeded {
		t.Fatalf("malformed existing seeded=%v err=%v", seeded, err)
	}
}
