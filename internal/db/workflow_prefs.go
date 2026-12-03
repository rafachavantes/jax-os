package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	ArchiveAfterDaysDefault = 14
	ArchiveAfterDaysMin     = 1
	ArchiveAfterDaysMax     = 30
	missionPruneIntervalMs  = 60_000
)

type ProjectPrefs struct {
	Pinned   bool    `json:"pinned"`
	HiddenAt *string `json:"hiddenAt"`
}

type ProjectPrefsPatch struct {
	Pinned *bool
	Hidden *bool
}

func getAfkEnabledTx(ctx context.Context, tx *Tx) (bool, error) {
	var enabled int
	err := tx.QueryRowContext(ctx, "SELECT enabled FROM workflow_afk WHERE id = 1").Scan(&enabled)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return enabled == 1, nil
}

func getForwardTypesTx(ctx context.Context, tx *Tx) ([]string, error) {
	var raw string
	err := tx.QueryRowContext(ctx, "SELECT forward_types FROM workflow_afk WHERE id = 1").Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return append([]string{}, core.DefaultForwardTypes...), nil
	}
	if err != nil {
		return nil, err
	}
	var types []string
	if err := json.Unmarshal([]byte(raw), &types); err != nil {
		return nil, err
	}
	return types, nil
}

func getAfkEnabledFromReader(ctx context.Context, reader *DbReader) (bool, error) {
	var enabled int
	err := reader.query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx, "SELECT enabled FROM workflow_afk WHERE id = 1").Scan(&enabled)
	})
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return enabled == 1, nil
}

func GetAfkEnabled(ctx context.Context, reader *DbReader) (bool, error) {
	return getAfkEnabledFromReader(ctx, reader)
}

func SetAfk(ctx context.Context, writer *DbWriter, enabled bool, now time.Time) error {
	return writer.WriteTx(ctx, func(tx *Tx) error {
		previous, err := getAfkEnabledTx(ctx, tx)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			"INSERT INTO workflow_afk (id, enabled, updated_at) VALUES (1, ?, ?) "+
				"ON CONFLICT(id) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at",
			boolToInt(enabled), FormatTS(now)); err != nil {
			return err
		}
		_, err = insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "workflow-afk-toggle", "enabled": enabled, "previous": previous,
		}, now)
		return err
	})
}

func GetForwardTypes(ctx context.Context, reader *DbReader) ([]string, error) {
	var types []string
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var raw string
		err := conn.QueryRowContext(ctx, "SELECT forward_types FROM workflow_afk WHERE id = 1").Scan(&raw)
		if errors.Is(err, sql.ErrNoRows) {
			types = append([]string{}, core.DefaultForwardTypes...)
			return nil
		}
		if err != nil {
			return err
		}
		return json.Unmarshal([]byte(raw), &types)
	})
	return types, err
}

func SetForwardTypes(ctx context.Context, writer *DbWriter, types []string, now time.Time) error {
	encoded, err := json.Marshal(types)
	if err != nil {
		return err
	}
	return writer.WriteTx(ctx, func(tx *Tx) error {
		previous, err := getForwardTypesTx(ctx, tx)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			"INSERT INTO workflow_afk (id, enabled, updated_at, forward_types) VALUES (1, 0, ?, ?) "+
				"ON CONFLICT(id) DO UPDATE SET forward_types = excluded.forward_types, updated_at = excluded.updated_at",
			FormatTS(now), string(encoded)); err != nil {
			return err
		}
		_, err = insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "workflow-forward-types", "types": types, "previous": previous,
		}, now)
		return err
	})
}

func GetArchiveAfterDays(ctx context.Context, reader *DbReader) (int, error) {
	var days int
	err := reader.query(ctx, func(conn *sql.Conn) error {
		err := conn.QueryRowContext(ctx, "SELECT archive_after_days FROM workflow_afk WHERE id = 1").Scan(&days)
		if errors.Is(err, sql.ErrNoRows) {
			days = ArchiveAfterDaysDefault
			return nil
		}
		return err
	})
	return days, err
}

func SetArchiveAfterDays(ctx context.Context, writer *DbWriter, days int, now time.Time) error {
	if days < ArchiveAfterDaysMin || days > ArchiveAfterDaysMax {
		return fmt.Errorf("archive_after_days must be an integer %d-%d", ArchiveAfterDaysMin, ArchiveAfterDaysMax)
	}
	return writer.WriteTx(ctx, func(tx *Tx) error {
		var previous int
		err := tx.QueryRowContext(ctx, "SELECT archive_after_days FROM workflow_afk WHERE id = 1").Scan(&previous)
		if errors.Is(err, sql.ErrNoRows) {
			previous = ArchiveAfterDaysDefault
		} else if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			"INSERT INTO workflow_afk (id, enabled, updated_at, archive_after_days) VALUES (1, 0, ?, ?) "+
				"ON CONFLICT(id) DO UPDATE SET archive_after_days = excluded.archive_after_days, updated_at = excluded.updated_at",
			FormatTS(now), days); err != nil {
			return err
		}
		_, err = insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "mission-archive-after-days", "days": days, "previous": previous,
		}, now)
		return err
	})
}

func GetProjectPrefs(ctx context.Context, reader *DbReader) (map[string]ProjectPrefs, error) {
	prefs := make(map[string]ProjectPrefs)
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, "SELECT project, pinned, hidden_at FROM project_prefs")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var project string
			var pinned int
			var hiddenAt sql.NullString
			if err := rows.Scan(&project, &pinned, &hiddenAt); err != nil {
				return err
			}
			entry := ProjectPrefs{Pinned: pinned == 1}
			if hiddenAt.Valid {
				v := hiddenAt.String
				entry.HiddenAt = &v
			}
			prefs[project] = entry
		}
		return rows.Err()
	})
	return prefs, err
}

func SetProjectPrefs(ctx context.Context, writer *DbWriter, project string, patch ProjectPrefsPatch, now time.Time) (ProjectPrefs, error) {
	var next ProjectPrefs
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		previous := ProjectPrefs{}
		var pinned int
		var hiddenAt sql.NullString
		err := tx.QueryRowContext(ctx, "SELECT pinned, hidden_at FROM project_prefs WHERE project = ?", project).
			Scan(&pinned, &hiddenAt)
		if err == nil {
			previous.Pinned = pinned == 1
			if hiddenAt.Valid {
				v := hiddenAt.String
				previous.HiddenAt = &v
			}
		} else if !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		next = ProjectPrefs{Pinned: previous.Pinned, HiddenAt: previous.HiddenAt}
		if patch.Pinned != nil {
			next.Pinned = *patch.Pinned
		}
		if patch.Hidden != nil {
			if *patch.Hidden {
				stamp := FormatTS(now)
				next.HiddenAt = &stamp
			} else {
				next.HiddenAt = nil
			}
		}
		var hidden any
		if next.HiddenAt != nil {
			hidden = *next.HiddenAt
		}
		if _, err := tx.ExecContext(ctx,
			"INSERT INTO project_prefs (project, pinned, hidden_at) VALUES (?, ?, ?) "+
				"ON CONFLICT(project) DO UPDATE SET pinned = excluded.pinned, hidden_at = excluded.hidden_at",
			project, boolToInt(next.Pinned), hidden); err != nil {
			return err
		}
		entry := MutationEntry{
			"ts": FormatTS(now), "kind": "mission-prefs", "project": project, "previous": previous,
		}
		if patch.Pinned != nil {
			entry["pinned"] = *patch.Pinned
		}
		if patch.Hidden != nil {
			entry["hidden"] = *patch.Hidden
		}
		_, err = insertMutationTx(ctx, tx, entry, now)
		return err
	})
	return next, err
}

func containsString(values []string, want string) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}

// insertMissionEventTx applies the delivery ladder and the 60s-throttled
// telemetry prune inside the caller's transaction.
func insertMissionEventTx(
	ctx context.Context,
	tx *Tx,
	eventType string,
	payload map[string]any,
	webhookEnabled bool,
	now time.Time,
	lastPruneMs *atomic.Int64,
) error {
	nowMs := now.UnixMilli()
	if lastPruneMs != nil && nowMs-lastPruneMs.Load() >= missionPruneIntervalMs {
		if _, err := tx.ExecContext(ctx,
			"DELETE FROM workflow_events WHERE type IN ('tool-used','subagent-started','subagent-stopped') AND ts < ?",
			FormatTS(now.Add(-core.HookTelemetryRetention))); err != nil {
			return err
		}
		lastPruneMs.Store(nowMs)
	}
	afkEnabled, err := getAfkEnabledTx(ctx, tx)
	if err != nil {
		return err
	}
	forwardTypes, err := getForwardTypesTx(ctx, tx)
	if err != nil {
		return err
	}
	delivery := "local"
	if afkEnabled && containsString(forwardTypes, eventType) && webhookEnabled {
		delivery = "pending"
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx,
		"INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery) "+
			"VALUES (?, NULL, '_mission', 'lead', ?, 'deterministic', 'wrapper', ?, ?)",
		FormatTS(now), eventType, string(encoded), delivery)
	return err
}

var missionPruneState atomic.Int64
