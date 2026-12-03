package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	sqliteDriver "modernc.org/sqlite"
)

const missionCols = "id, name, goal, status_line, state, started_at, ended_at, milestones, autonomous"

type StartMissionInput struct {
	Name       string
	Goal       string
	Milestones []string
	Autonomous bool
}

type missionScanner interface {
	Scan(dest ...any) error
}

func scanMission(scanner missionScanner) (core.UserMission, error) {
	var m core.UserMission
	var milestones string
	var state string
	var autonomous int
	if err := scanner.Scan(&m.ID, &m.Name, &m.Goal, &m.StatusLine, &state, &m.StartedAt, &m.EndedAt,
		&milestones, &autonomous); err != nil {
		return core.UserMission{}, err
	}
	m.State = core.UserMissionState(state)
	m.Autonomous = autonomous == 1
	if err := json.Unmarshal([]byte(milestones), &m.Milestones); err != nil {
		return core.UserMission{}, err
	}
	return m, nil
}

func getActiveMissionTx(ctx context.Context, tx *Tx) (*core.UserMission, error) {
	m, err := scanMission(tx.QueryRowContext(ctx,
		"SELECT "+missionCols+" FROM missions WHERE state = 'active' LIMIT 1"))
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &m, nil
}

func GetActiveMission(ctx context.Context, reader *DbReader) (*core.UserMission, error) {
	var mission *core.UserMission
	err := reader.query(ctx, func(conn *sql.Conn) error {
		m, err := scanMission(conn.QueryRowContext(ctx,
			"SELECT "+missionCols+" FROM missions WHERE state = 'active' LIMIT 1"))
		if errors.Is(err, sql.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		mission = &m
		return nil
	})
	return mission, err
}

func isUniqueConstraint(err error) bool {
	var sqliteErr *sqliteDriver.Error
	return errors.As(err, &sqliteErr) && sqliteErr.Code()&0xff == 19
}

func missionEventPayload(m core.UserMission) map[string]any {
	done := 0
	for _, milestone := range m.Milestones {
		if milestone.State == core.MilestoneDone {
			done++
		}
	}
	return map[string]any{
		"missionId":         m.ID,
		"missionName":       m.Name,
		"missionStatusLine": m.StatusLine,
		"milestonesDone":    done,
		"milestonesTotal":   len(m.Milestones),
	}
}

func StartMission(ctx context.Context, writer *DbWriter, input StartMissionInput, now time.Time) (*core.UserMission, error) {
	var created core.UserMission
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		active, err := getActiveMissionTx(ctx, tx)
		if err != nil {
			return err
		}
		if active != nil {
			return ErrMissionActive
		}
		milestones := make([]core.MissionMilestone, len(input.Milestones))
		for i, title := range input.Milestones {
			milestones[i] = core.MissionMilestone{Title: title, State: core.MilestonePending}
		}
		encoded, err := json.Marshal(milestones)
		if err != nil {
			return err
		}
		startedAt := FormatTS(now)
		result, err := tx.ExecContext(ctx,
			"INSERT INTO missions (name, goal, status_line, state, started_at, ended_at, milestones, autonomous) "+
				"VALUES (?, ?, '', 'active', ?, NULL, ?, ?)",
			input.Name, input.Goal, startedAt, string(encoded), boolToInt(input.Autonomous))
		if err != nil {
			return err
		}
		id, err := result.LastInsertId()
		if err != nil {
			return err
		}
		created = core.UserMission{
			ID: id, Name: input.Name, Goal: input.Goal, StatusLine: "", State: core.MissionActive,
			StartedAt: startedAt, EndedAt: nil, Milestones: milestones, Autonomous: input.Autonomous,
		}
		_, err = insertMutationTx(ctx, tx, MutationEntry{
			"ts": startedAt, "kind": "mission-start", "mission_id": created.ID,
			"name": created.Name, "goal": created.Goal, "milestones": created.Milestones,
			"autonomous": created.Autonomous,
		}, now)
		return err
	})
	if err != nil {
		if isUniqueConstraint(err) {
			return nil, ErrMissionActive
		}
		return nil, err
	}
	return &created, nil
}

func UpdateMissionStatus(ctx context.Context, writer *DbWriter, statusLine string, webhookEnabled bool, now time.Time) (*core.UserMission, error) {
	var updated core.UserMission
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		active, err := getActiveMissionTx(ctx, tx)
		if err != nil {
			return err
		}
		if active == nil {
			return ErrNoActiveMission
		}
		if _, err := tx.ExecContext(ctx,
			"UPDATE missions SET status_line = ? WHERE id = ? AND state = 'active'", statusLine, active.ID); err != nil {
			return err
		}
		mission, err := scanMission(tx.QueryRowContext(ctx,
			"SELECT "+missionCols+" FROM missions WHERE id = ? AND state = 'active'", active.ID))
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNoActiveMission
		}
		if err != nil {
			return err
		}
		updated = mission
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "mission-status", "mission_id": updated.ID, "status_line": updated.StatusLine,
		}, now); err != nil {
			return err
		}
		return insertMissionEventTx(ctx, tx, "mission-status-updated", missionEventPayload(updated), webhookEnabled, now, &missionPruneState)
	})
	if err != nil {
		return nil, err
	}
	return &updated, nil
}

func UpdateMissionMilestone(ctx context.Context, writer *DbWriter, ref string, state core.MilestoneState, webhookEnabled bool, now time.Time) (*core.UserMission, error) {
	var updated core.UserMission
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		active, err := getActiveMissionTx(ctx, tx)
		if err != nil {
			return err
		}
		if active == nil {
			return ErrNoActiveMission
		}
		index := core.ResolveMilestoneIndex(active.Milestones, ref)
		if index < 0 {
			return ErrUnknownMilestone
		}
		active.Milestones[index] = core.MissionMilestone{Title: active.Milestones[index].Title, State: state}
		encoded, err := json.Marshal(active.Milestones)
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			"UPDATE missions SET milestones = ? WHERE id = ? AND state = 'active'", string(encoded), active.ID); err != nil {
			return err
		}
		active.State = core.MissionActive
		updated = *active
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "mission-milestone", "mission_id": updated.ID,
			"milestone": ref, "state": string(state),
		}, now); err != nil {
			return err
		}
		return insertMissionEventTx(ctx, tx, "mission-status-updated", missionEventPayload(updated), webhookEnabled, now, &missionPruneState)
	})
	if err != nil {
		return nil, err
	}
	return &updated, nil
}

func FinishMission(ctx context.Context, writer *DbWriter, outcome string, webhookEnabled bool, now time.Time) (*core.UserMission, error) {
	var updated core.UserMission
	err := writer.WriteTx(ctx, func(tx *Tx) error {
		active, err := getActiveMissionTx(ctx, tx)
		if err != nil {
			return err
		}
		if active == nil {
			return ErrNoActiveMission
		}
		endedAt := FormatTS(now)
		result, err := tx.ExecContext(ctx,
			"UPDATE missions SET state = ?, ended_at = ? WHERE id = ? AND state = 'active'", outcome, endedAt, active.ID)
		if err != nil {
			return err
		}
		changed, err := result.RowsAffected()
		if err != nil {
			return err
		}
		if changed == 0 {
			return ErrNoActiveMission
		}
		mission, err := scanMission(tx.QueryRowContext(ctx,
			"SELECT "+missionCols+" FROM missions WHERE id = ?", active.ID))
		if err != nil {
			return err
		}
		updated = mission
		if _, err := insertMutationTx(ctx, tx, MutationEntry{
			"ts": FormatTS(now), "kind": "mission-finish", "mission_id": updated.ID, "outcome": outcome,
		}, now); err != nil {
			return err
		}
		payload := map[string]any{"missionId": updated.ID, "missionName": updated.Name, "outcome": outcome}
		return insertMissionEventTx(ctx, tx, "mission-finished", payload, webhookEnabled, now, &missionPruneState)
	})
	if err != nil {
		return nil, err
	}
	return &updated, nil
}
