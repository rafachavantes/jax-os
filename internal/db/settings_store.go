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
