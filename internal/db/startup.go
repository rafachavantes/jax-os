package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/workflow/templates"
)

// RecoveryError is the audit error stamped when an in-flight answer injection
// is abandoned after a restart.
const RecoveryError = "answer delivery unconfirmed after restart"

// SeedSources carries the bundled starter plus the installer's legacy files.
type SeedSources struct {
	Starter   core.RuleDocs
	ClaudeRaw *string
	CodexRaw  *string
}

var starterFiles = map[string]string{
	"global":   "canonical.md",
	"claude":   "claude.md",
	"codex":    "codex.md",
	"opencode": "opencode.md",
	"agy":      "agy.md",
}

func ruleDocsFrom(read func(string) ([]byte, error)) (core.RuleDocs, error) {
	var docs core.RuleDocs
	fields := map[string]*string{
		"global":   &docs.Global,
		"claude":   &docs.Claude,
		"codex":    &docs.Codex,
		"opencode": &docs.Opencode,
		"agy":      &docs.Agy,
	}
	for slot, file := range starterFiles {
		raw, err := read(file)
		if err != nil {
			return core.RuleDocs{}, err
		}
		*fields[slot] = string(raw)
	}
	return docs, nil
}

// ReadEmbeddedStarterRuleDocs reads the starter templates embedded in the binary.
func ReadEmbeddedStarterRuleDocs() (core.RuleDocs, error) {
	return ruleDocsFrom(func(name string) ([]byte, error) {
		return templates.GlobalRulesFS.ReadFile("global-rules/" + name)
	})
}

// ReadStarterRuleDocsFromDir reads the starter templates from an override directory.
func ReadStarterRuleDocsFromDir(dir string) (core.RuleDocs, error) {
	return ruleDocsFrom(func(name string) ([]byte, error) {
		return os.ReadFile(filepath.Join(dir, name))
	})
}

func readLegacyFile(path string) (*string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	text := string(raw)
	return &text, nil
}

// ReadLegacyRuleFiles reads the installer's CLAUDE.md/AGENTS.md; only ENOENT
// maps to nil, every other error propagates so the table stays unseeded.
func ReadLegacyRuleFiles(userHome, claudeConfigDir, codexHome string) (*string, *string, error) {
	if claudeConfigDir == "" {
		claudeConfigDir = filepath.Join(userHome, ".claude")
	}
	if codexHome == "" {
		codexHome = filepath.Join(userHome, ".codex")
	}
	claudeRaw, err := readLegacyFile(filepath.Join(claudeConfigDir, "CLAUDE.md"))
	if err != nil {
		return nil, nil, err
	}
	codexRaw, err := readLegacyFile(filepath.Join(codexHome, "AGENTS.md"))
	if err != nil {
		return nil, nil, err
	}
	return claudeRaw, codexRaw, nil
}

// ParseLogLines parses a JSONL audit log, skipping blank/corrupt/non-object lines.
func ParseLogLines(raw string) ([]map[string]any, int) {
	entries := make([]map[string]any, 0)
	skipped := 0
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSuffix(line, "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		var parsed any
		if err := json.Unmarshal([]byte(line), &parsed); err != nil {
			skipped++
			continue
		}
		obj, ok := parsed.(map[string]any)
		if !ok {
			skipped++
			continue
		}
		entries = append(entries, obj)
	}
	return entries, skipped
}

// ImportMutationsLog performs the one-shot pre-DB JSONL import.
func ImportMutationsLog(ctx context.Context, writer *DbWriter, logPath string) error {
	marker := logPath + ".imported"
	if _, err := os.Stat(marker); err == nil {
		return nil
	}
	if _, err := os.Stat(logPath); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	var count int
	err := writer.probeRead(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, "SELECT COUNT(*) FROM mutations").Scan(&count)
	})
	if err != nil {
		return err
	}
	if count > 0 {
		return nil
	}
	raw, err := os.ReadFile(logPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	entries, _ := ParseLogLines(string(raw))
	now := time.Now()
	imported := false
	if err := writer.WriteTx(ctx, func(tx *Tx) error {
		var txCount int
		if err := tx.QueryRowContext(ctx, "SELECT COUNT(*) FROM mutations").Scan(&txCount); err != nil {
			return err
		}
		if txCount > 0 {
			return nil
		}
		for _, entry := range entries {
			if _, err := insertMutationTx(ctx, tx, MutationEntry(entry), now); err != nil {
				return err
			}
		}
		imported = true
		return nil
	}); err != nil {
		return err
	}
	if !imported {
		return nil
	}
	if err := os.Rename(logPath, marker); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			if _, statErr := os.Stat(marker); statErr == nil {
				return nil
			}
		}
		return err
	}
	return nil
}

// RecoverInterruptedAnswers runs before serve starts readers or workers.
func (h *DbHandle) RecoverInterruptedAnswers(ctx context.Context) error {
	var pending bool
	if err := h.writer.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM workflow_answer_claims WHERE status='injecting')").Scan(&pending); err != nil || !pending {
		return err
	}
	// Release our own idle WAL connection before requesting exclusive access.
	h.writer.db.SetMaxIdleConns(0)
	h.writer.db.SetMaxIdleConns(1)
	w, err := openWriter(fileDSN(h.path, "mode=rw&_pragma=busy_timeout(0)&_pragma=locking_mode(EXCLUSIVE)"))
	if err != nil {
		return err
	}
	defer func() { _ = w.db.Close() }()
	_, err = AbandonInjectingAnswers(ctx, w)
	return err
}

// AbandonInjectingAnswers preserves the original claim to prevent replay.
func AbandonInjectingAnswers(ctx context.Context, writer *DbWriter) (int, error) {
	count := 0
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		rows, err := tx.QueryContext(ctx,
			"SELECT source_event_id, mutation_id FROM workflow_answer_claims WHERE status = 'injecting'")
		if err != nil {
			return err
		}
		type claim struct {
			sourceEventID int64
			mutationID    int64
		}
		claims := make([]claim, 0)
		for rows.Next() {
			var c claim
			if err := rows.Scan(&c.sourceEventID, &c.mutationID); err != nil {
				_ = rows.Close()
				return err
			}
			claims = append(claims, c)
		}
		if err := rows.Close(); err != nil {
			return err
		}
		errMsg := RecoveryError
		for _, c := range claims {
			if err := finishMutationTx(ctx, tx, c.mutationID, false, &errMsg, "abandoned", nil); err != nil {
				return err
			}
			if _, err := tx.ExecContext(ctx,
				"UPDATE workflow_answer_claims SET status = 'abandoned' WHERE source_event_id = ?", c.sourceEventID); err != nil {
				return err
			}
			if err := applyWorkflowStateChangeTx(ctx, tx, workflowStateChange{SourceEventID: c.sourceEventID}); err != nil {
				return err
			}
		}
		count = len(claims)
		return nil
	})
	if err != nil {
		return 0, err
	}
	return count, nil
}

// ComputeSeed is the pure seed computation from src/server/db/rules.ts.
func ComputeSeed(starter core.RuleDocs, claudeRaw, codexRaw *string) core.RuleDocs {
	global := core.Norm(starter.Global)
	imported := claudeRaw
	if imported == nil {
		imported = codexRaw
	}
	if imported != nil {
		global = global + "\n\n## Your existing rules (imported)\n\n" + core.Norm(*imported)
	}
	exception := func(t string) string {
		if t == "" {
			return ""
		}
		return core.Norm(t)
	}
	return core.RuleDocs{
		Global:   global,
		Claude:   exception(starter.Claude),
		Codex:    exception(starter.Codex),
		Opencode: exception(starter.Opencode),
		Agy:      exception(starter.Agy),
	}
}

func presentRuleSlots(ctx context.Context, writer *DbWriter) (map[string]bool, error) {
	present := make(map[string]bool, len(core.RuleSlots))
	err := writer.probeRead(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, "SELECT slot FROM rule_docs")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var slot string
			if err := rows.Scan(&slot); err != nil {
				return err
			}
			present[slot] = true
		}
		return rows.Err()
	})
	return present, err
}

func missingSlots(present map[string]bool) []string {
	missing := make([]string, 0)
	for _, slot := range core.RuleSlots {
		if !present[slot] {
			missing = append(missing, slot)
		}
	}
	return missing
}

func seedInsertTx(ctx context.Context, tx *Tx, slot, content string, now time.Time) error {
	_, err := tx.ExecContext(ctx,
		"INSERT OR IGNORE INTO rule_docs (slot, content, updated_at) VALUES (?, ?, ?)",
		slot, content, FormatTS(now))
	return err
}

// SeedRuleDocsIfNeeded seeds rule_docs once, retrying on the next boot when a
// legacy read error leaves the table untouched.
func SeedRuleDocsIfNeeded(
	ctx context.Context,
	writer *DbWriter,
	readSources func() (SeedSources, error),
	readStarter func() (core.RuleDocs, error),
) error {
	present, err := presentRuleSlots(ctx, writer)
	if err != nil {
		return err
	}
	missing := missingSlots(present)
	if len(missing) == 0 {
		return nil
	}
	now := time.Now()

	if len(present) == 0 {
		sources, err := readSources()
		if err != nil {
			return err
		}
		seed := ComputeSeed(sources.Starter, sources.ClaudeRaw, sources.CodexRaw)
		docs := map[string]string{
			"global": seed.Global, "claude": seed.Claude, "codex": seed.Codex,
			"opencode": seed.Opencode, "agy": seed.Agy,
		}
		return writer.WriteTx(ctx, func(tx *Tx) error {
			for _, slot := range core.RuleSlots {
				if err := seedInsertTx(ctx, tx, slot, docs[slot], now); err != nil {
					return err
				}
			}
			return nil
		})
	}

	starter, err := readStarter()
	if err != nil {
		return err
	}
	rawBySlot := map[string]string{
		"global": starter.Global, "claude": starter.Claude, "codex": starter.Codex,
		"opencode": starter.Opencode, "agy": starter.Agy,
	}
	return writer.WriteTx(ctx, func(tx *Tx) error {
		for _, slot := range missing {
			raw := rawBySlot[slot]
			content := raw
			if slot == "global" || raw != "" {
				content = core.Norm(raw)
			}
			if err := seedInsertTx(ctx, tx, slot, content, now); err != nil {
				return err
			}
		}
		return nil
	})
}
