package db

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// WriteGeneralSettings audits settings.json writes: the mutations table is
// checked before the file is touched; an audit failure after the atomic write
// is reported without rolling the file back.
func WriteGeneralSettings(ctx context.Context, writer *DbWriter, jaxosHome string, data core.GeneralSettings, now time.Time) error {
	err := writer.probeRead(ctx, func(conn *sql.Conn) error {
		var one int
		err := conn.QueryRowContext(ctx, "SELECT 1 FROM mutations LIMIT 1").Scan(&one)
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		return err
	})
	if err != nil {
		return ErrSettingsAuditUnavailable
	}
	if err := core.WriteSettingsFileAtomic(jaxosHome, data); err != nil {
		return err
	}
	_, err = InsertMutation(ctx, writer, MutationEntry{
		"kind":    "general-settings-write",
		"ok":      true,
		"changed": core.TopSettingKeys,
	}, now)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrSettingsAuditFailed, err)
	}
	return nil
}

// UpdateGeneralSettings runs the whole read/merge/write/audit sequence inside ONE
// BEGIN IMMEDIATE write transaction (busy_timeout 5000ms), which serializes both
// intra-process goroutines and external processes (Next.js) touching the same SQLite
// file. An apply error rolls back before settings.json is touched; an audit failure
// after the atomic file replace is reported as ErrSettingsAuditFailed.
func UpdateGeneralSettings(
	ctx context.Context,
	writer *DbWriter,
	jaxosHome, userHome string,
	now time.Time,
	fn func(current core.GeneralSettings, readErr error) (core.GeneralSettings, error),
) (core.GeneralSettings, error) {
	var out core.GeneralSettings
	fnRan := false
	wroteFile := false
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		fnRan = true
		var one int
		probeErr := tx.QueryRowContext(ctx, "SELECT 1 FROM mutations LIMIT 1").Scan(&one)
		if probeErr != nil && !errors.Is(probeErr, sql.ErrNoRows) {
			return ErrSettingsAuditUnavailable
		}
		current, readErr := core.ReadGeneralSettings(jaxosHome, userHome)
		validated, applyErr := fn(current, readErr)
		if applyErr != nil {
			return applyErr
		}
		if err := core.WriteSettingsFileAtomic(jaxosHome, validated); err != nil {
			return err
		}
		wroteFile = true
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"kind":    "general-settings-write",
			"ok":      true,
			"changed": core.TopSettingKeys,
		}, now); err != nil {
			return fmt.Errorf("%w: %v", ErrSettingsAuditFailed, err)
		}
		out = validated
		return nil
	})
	if err == nil {
		return out, nil
	}
	if !fnRan {
		return core.GeneralSettings{}, fmt.Errorf("%w: %w", ErrSettingsAuditUnavailable, err)
	}
	if errors.Is(err, ErrSettingsAuditUnavailable) || errors.Is(err, ErrSettingsAuditFailed) {
		return out, err
	}
	if wroteFile {
		return out, fmt.Errorf("%w: %v", ErrSettingsAuditFailed, err)
	}
	return out, err
}

// SeedAgentsIfFirstRun seeds settings.json exactly once: only ENOENT counts as
// first run, an existing file (even malformed) is left untouched.
func SeedAgentsIfFirstRun(
	ctx context.Context,
	writer *DbWriter,
	jaxosHome, userHome string,
	isCliPresent func(string) bool,
	now time.Time,
) (bool, error) {
	exists, err := core.SettingsFileExistsStat(jaxosHome)
	if err != nil {
		return false, err
	}
	if exists {
		return false, nil
	}
	data := core.DefaultSettings(userHome)
	data.Integrations.Agents = core.AgentIntegrations{
		Claude:   isCliPresent("claude"),
		Codex:    isCliPresent("codex"),
		Opencode: isCliPresent("opencode"),
		Agy:      isCliPresent("agy"),
	}
	if err := WriteGeneralSettings(ctx, writer, jaxosHome, data, now); err != nil {
		return false, err
	}
	return true, nil
}
