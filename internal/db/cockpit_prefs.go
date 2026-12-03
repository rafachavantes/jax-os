package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const defaultLayoutRevision = 1

type LayoutWriteResult struct {
	Conflict bool                 `json:"conflict,omitempty"`
	Snapshot core.CockpitSnapshot `json:"snapshot"`
}

func scanCockpitSnapshot(scanner missionScanner) (core.CockpitSnapshot, error) {
	var revision int
	var layout sql.NullString
	var prScope string
	if err := scanner.Scan(&revision, &layout, &prScope); err != nil {
		return core.CockpitSnapshot{}, err
	}
	snapshot := core.CockpitSnapshot{Revision: revision, PrScope: core.PrScopeMine}
	if prScope == string(core.PrScopeAll) {
		snapshot.PrScope = core.PrScopeAll
	}
	if layout.Valid {
		entries, err := core.ParseLayoutEntries([]byte(layout.String))
		if err != nil {
			return core.CockpitSnapshot{}, ErrCorruptData
		}
		snapshot.Layout = entries
	}
	return snapshot, nil
}

func getCockpitPrefsTx(ctx context.Context, tx *Tx) (core.CockpitSnapshot, error) {
	snapshot, err := scanCockpitSnapshot(tx.QueryRowContext(ctx,
		"SELECT layout_revision, layout, pr_scope FROM cockpit_prefs WHERE id = 1"))
	if errors.Is(err, sql.ErrNoRows) {
		return core.CockpitSnapshot{Revision: defaultLayoutRevision, Layout: nil, PrScope: core.PrScopeMine}, nil
	}
	return snapshot, err
}

func GetCockpitPrefs(ctx context.Context, reader *DbReader) (core.CockpitSnapshot, error) {
	var snapshot core.CockpitSnapshot
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var err error
		snapshot, err = scanCockpitSnapshot(conn.QueryRowContext(ctx,
			"SELECT layout_revision, layout, pr_scope FROM cockpit_prefs WHERE id = 1"))
		if errors.Is(err, sql.ErrNoRows) {
			snapshot = core.CockpitSnapshot{Revision: defaultLayoutRevision, Layout: nil, PrScope: core.PrScopeMine}
			return nil
		}
		return err
	})
	return snapshot, err
}

func writeCockpitSnapshotTx(ctx context.Context, tx *Tx, snapshot core.CockpitSnapshot) error {
	var layout any
	if snapshot.Layout != nil {
		encoded, err := json.Marshal(snapshot.Layout)
		if err != nil {
			return err
		}
		layout = string(encoded)
	}
	_, err := tx.ExecContext(ctx,
		"INSERT INTO cockpit_prefs (id, layout_revision, layout, pr_scope) VALUES (1, ?, ?, ?) "+
			"ON CONFLICT(id) DO UPDATE SET layout_revision = excluded.layout_revision, layout = excluded.layout, pr_scope = excluded.pr_scope",
		snapshot.Revision, layout, string(snapshot.PrScope))
	return err
}

func SaveCockpitLayout(ctx context.Context, writer *DbWriter, expectedRevision int, submitted []core.LayoutEntry, now time.Time) (LayoutWriteResult, error) {
	var result LayoutWriteResult
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		current, err := getCockpitPrefsTx(ctx, tx)
		if err != nil {
			return err
		}
		if current.Revision != expectedRevision {
			result = LayoutWriteResult{Conflict: true, Snapshot: current}
			return nil
		}
		merged := core.MergeSavedLayout(current.Layout, submitted)
		if merged == nil {
			merged = []core.LayoutEntry{}
		}
		encoded, err := json.Marshal(merged)
		if err != nil {
			return err
		}
		validated, err := core.ParseLayoutEntries(encoded)
		if err != nil {
			return fmt.Errorf("%w: %v", ErrValidation, err)
		}
		next := core.CockpitSnapshot{Revision: current.Revision + 1, Layout: validated, PrScope: current.PrScope}
		if err := writeCockpitSnapshotTx(ctx, tx, next); err != nil {
			return err
		}
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "cockpit-layout-save", "revision": next.Revision,
			"layout": next.Layout, "previous": current,
		}, now); err != nil {
			return err
		}
		result = LayoutWriteResult{Snapshot: next}
		return nil
	})
	return result, err
}

func ResetCockpitLayout(ctx context.Context, writer *DbWriter, expectedRevision int, now time.Time) (LayoutWriteResult, error) {
	var result LayoutWriteResult
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		current, err := getCockpitPrefsTx(ctx, tx)
		if err != nil {
			return err
		}
		if current.Revision != expectedRevision {
			result = LayoutWriteResult{Conflict: true, Snapshot: current}
			return nil
		}
		next := core.CockpitSnapshot{Revision: current.Revision + 1, Layout: nil, PrScope: current.PrScope}
		if err := writeCockpitSnapshotTx(ctx, tx, next); err != nil {
			return err
		}
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "cockpit-layout-reset", "revision": next.Revision, "previous": current,
		}, now); err != nil {
			return err
		}
		result = LayoutWriteResult{Snapshot: next}
		return nil
	})
	return result, err
}

func SetPrScope(ctx context.Context, writer *DbWriter, scope core.PrScope, now time.Time) (core.CockpitSnapshot, error) {
	if !core.IsPrScope(string(scope)) {
		return core.CockpitSnapshot{}, fmt.Errorf("%w: invalid PR scope", ErrValidation)
	}
	var next core.CockpitSnapshot
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		current, err := getCockpitPrefsTx(ctx, tx)
		if err != nil {
			return err
		}
		next = core.CockpitSnapshot{Revision: current.Revision, Layout: current.Layout, PrScope: scope}
		if err := writeCockpitSnapshotTx(ctx, tx, next); err != nil {
			return err
		}
		_, err = insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "cockpit-pr-scope", "scope": string(scope), "previous": string(current.PrScope),
		}, now)
		return err
	})
	return next, err
}
