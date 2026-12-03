package db

import (
	"context"
	"database/sql"
	"errors"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type SetRuleDocResult struct {
	Stale    bool
	Revision string
}

func ruleDocForSlot(docs core.RuleDocs, slot string) (string, bool) {
	switch slot {
	case "global":
		return docs.Global, true
	case "claude":
		return docs.Claude, true
	case "codex":
		return docs.Codex, true
	case "opencode":
		return docs.Opencode, true
	case "agy":
		return docs.Agy, true
	}
	return "", false
}

func assembleRuleDocs(rows map[string]string) (core.RuleDocs, error) {
	var docs core.RuleDocs
	for _, slot := range core.RuleSlots {
		if _, ok := rows[slot]; !ok {
			return core.RuleDocs{}, ErrRuleDocsUninitialized
		}
	}
	docs.Global = rows["global"]
	docs.Claude = rows["claude"]
	docs.Codex = rows["codex"]
	docs.Opencode = rows["opencode"]
	docs.Agy = rows["agy"]
	return docs, nil
}

func getRuleDocsTx(ctx context.Context, tx *Tx) (core.RuleDocs, error) {
	rows, err := tx.QueryContext(ctx, "SELECT slot, content FROM rule_docs")
	if err != nil {
		return core.RuleDocs{}, err
	}
	defer func() { _ = rows.Close() }()
	bySlot := make(map[string]string)
	for rows.Next() {
		var slot, content string
		if err := rows.Scan(&slot, &content); err != nil {
			return core.RuleDocs{}, err
		}
		bySlot[slot] = content
	}
	if err := rows.Err(); err != nil {
		return core.RuleDocs{}, err
	}
	return assembleRuleDocs(bySlot)
}

// GetRuleDocs fails closed when any of the five slots is missing.
func GetRuleDocs(ctx context.Context, reader *DbReader) (core.RuleDocs, error) {
	var docs core.RuleDocs
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, "SELECT slot, content FROM rule_docs")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		bySlot := make(map[string]string)
		for rows.Next() {
			var slot, content string
			if err := rows.Scan(&slot, &content); err != nil {
				return err
			}
			bySlot[slot] = content
		}
		if err := rows.Err(); err != nil {
			return err
		}
		docs, err = assembleRuleDocs(bySlot)
		return err
	})
	return docs, err
}

// SetRuleDoc compares the expected revision and writes row + audit atomically.
func SetRuleDoc(ctx context.Context, writer *DbWriter, slot, content, expectedRevision string, now time.Time) (SetRuleDocResult, error) {
	var result SetRuleDocResult
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		var current string
		err := tx.QueryRowContext(ctx, "SELECT content FROM rule_docs WHERE slot = ?", slot).Scan(&current)
		if errors.Is(err, sql.ErrNoRows) {
			return ErrRuleDocsUninitialized
		}
		if err != nil {
			return err
		}
		if core.SHA256Hex([]byte(current)) != expectedRevision {
			result = SetRuleDocResult{Stale: true}
			return nil
		}
		if _, err := tx.ExecContext(ctx,
			"UPDATE rule_docs SET content = ?, updated_at = ? WHERE slot = ?", content, FormatTS(now), slot); err != nil {
			return err
		}
		kind := "rules-exception-edit"
		if slot == "global" {
			kind = "rules-edit"
		}
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": kind, "ok": true, "slot": slot, "previous": current, "content": content,
		}, now); err != nil {
			return err
		}
		result = SetRuleDocResult{Revision: core.SHA256Hex([]byte(content))}
		return nil
	})
	return result, err
}

// WithVerifiedRuleApplyTx holds BEGIN IMMEDIATE across the revision checks and
// the caller's disk apply, without re-entering DbWriter.
func WithVerifiedRuleApplyTx[T any](
	ctx context.Context,
	writer *DbWriter,
	app, expectedGlobalRev, expectedExceptionRev string,
	applyFn func(composed string) (T, error),
) (T, error) {
	var zero T
	var out T
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		docs, err := getRuleDocsTx(ctx, tx)
		if err != nil {
			return err
		}
		if core.SHA256Hex([]byte(docs.Global)) != expectedGlobalRev {
			return ErrStaleCanonicalRevision
		}
		exception, ok := ruleDocForSlot(docs, app)
		if !ok {
			return ErrRuleDocsUninitialized
		}
		if core.SHA256Hex([]byte(exception)) != expectedExceptionRev {
			return ErrStaleExceptionRevision
		}
		value, err := applyFn(core.Compose(exception, docs.Global))
		if err != nil {
			return err
		}
		out = value
		return nil
	})
	if err != nil {
		return zero, err
	}
	return out, nil
}
