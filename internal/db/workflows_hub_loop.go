package db

import (
	"context"
	"database/sql"
	"errors"
	"strings"
)

func normalizeLoopPhase(s string) string {
	var out strings.Builder
	for _, r := range strings.ToLower(s) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			out.WriteRune(r)
		}
	}
	return out.String()
}

func loopRunRowsFor(ctx context.Context, reader *DbReader, project string) ([]loopRunRow, error) {
	rows := make([]loopRunRow, 0)
	err := queryRows(ctx, reader,
		`SELECT id, run_id, ts, payload FROM workflow_events
		 WHERE project = ? AND type = 'run-started' AND role IN ('builder', 'reviewer')
		 ORDER BY ts, id`, []any{project}, func(qr *sql.Rows) error {
			for qr.Next() {
				var id int64
				var runID, ts string
				var payload sql.NullString
				if err := qr.Scan(&id, &runID, &ts, &payload); err != nil {
					return err
				}
				p := map[string]any{}
				if payload.Valid {
					p = parseStoredPayload(payload.String)
				}
				kind, _ := p["kind"].(string)
				phase, _ := p["phase"].(string)
				branch, _ := p["target"].(string)
				var builderRunID *string
				if raw, ok := p["builder_run_id"].(string); ok {
					builderRunID = &raw
				}
				rows = append(rows, loopRunRow{
					ID: id, RunID: runID, Ts: ts, Kind: kind, Phase: phase, Branch: branch, BuilderRunID: builderRunID,
				})
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	filtered := rows[:0]
	for _, row := range rows {
		if row.Kind == "spec" || row.Kind == "plan" || row.Kind == "diff" || row.Kind == "build" {
			filtered = append(filtered, row)
		}
	}
	return filtered, nil
}

func loopRunFinished(ctx context.Context, reader *DbReader, runID string) (string, *string, error) {
	var payload sql.NullString
	err := queryRowScan(ctx, reader,
		"SELECT payload FROM workflow_events WHERE run_id = ? AND type = 'run-finished' LIMIT 1", []any{runID}, &payload)
	if errors.Is(err, sql.ErrNoRows) {
		return "", nil, nil
	}
	if err != nil {
		return "", nil, err
	}
	p := map[string]any{}
	if payload.Valid {
		p = parseStoredPayload(payload.String)
	}
	contract, _ := p["contract_status"].(string)
	var verdict *string
	if raw, ok := p["verdict"].(string); ok {
		verdict = &raw
	}
	return contract, verdict, nil
}

func getLoopSummary(ctx context.Context, reader *DbReader, project string) (*LoopSummary, error) {
	rows, err := loopRunRowsFor(ctx, reader, project)
	if err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, nil
	}
	seed := rows[len(rows)-1]
	builds := make([]loopRunRow, 0)
	for _, row := range rows {
		if row.Kind == "build" {
			builds = append(builds, row)
		}
	}
	var seedAnchor *loopRunRow
	switch seed.Kind {
	case "build":
		seedAnchor = &seed
	case "diff":
		for i := range builds {
			if seed.BuilderRunID != nil && builds[i].RunID == *seed.BuilderRunID {
				seedAnchor = &builds[i]
				break
			}
		}
		if seedAnchor == nil {
			for i := len(builds) - 1; i >= 0; i-- {
				if builds[i].Branch == seed.Branch {
					seedAnchor = &builds[i]
					break
				}
			}
		}
	default:
		for i := len(builds) - 1; i >= 0; i-- {
			if strings.Contains(normalizeLoopPhase(builds[i].Phase), normalizeLoopPhase(seed.Phase)) {
				seedAnchor = &builds[i]
				break
			}
		}
	}

	var anchors, specs, plans []loopRunRow
	if seedAnchor != nil {
		prefix := normalizeLoopPhase(seedAnchor.Phase)
		buildPhases := make([]string, 0)
		for _, build := range builds {
			if strings.Contains(normalizeLoopPhase(build.Phase), prefix) {
				anchors = append(anchors, build)
				buildPhases = append(buildPhases, normalizeLoopPhase(build.Phase))
			}
		}
		for _, row := range rows {
			if row.Kind == "spec" {
				for _, buildPhase := range buildPhases {
					if strings.HasPrefix(buildPhase, normalizeLoopPhase(row.Phase)) {
						specs = append(specs, row)
						break
					}
				}
			}
			if row.Kind == "plan" {
				for _, buildPhase := range buildPhases {
					if strings.HasPrefix(buildPhase, normalizeLoopPhase(row.Phase)) {
						plans = append(plans, row)
						break
					}
				}
			}
		}
	} else {
		prefix := normalizeLoopPhase(seed.Phase)
		for _, row := range rows {
			if row.Kind == "spec" && strings.Contains(normalizeLoopPhase(row.Phase), prefix) {
				specs = append(specs, row)
			}
			if row.Kind == "plan" && strings.Contains(normalizeLoopPhase(row.Phase), prefix) {
				plans = append(plans, row)
			}
		}
	}
	anchorRunIDs := make(map[string]struct{})
	branchSeen := make(map[string]struct{})
	anchorBranches := make([]string, 0)
	for _, anchor := range anchors {
		anchorRunIDs[anchor.RunID] = struct{}{}
		if _, seen := branchSeen[anchor.Branch]; !seen {
			branchSeen[anchor.Branch] = struct{}{}
			anchorBranches = append(anchorBranches, anchor.Branch)
		}
	}
	diffs := make([]loopRunRow, 0)
	for _, row := range rows {
		if row.Kind != "diff" {
			continue
		}
		if row.BuilderRunID != nil {
			if _, ok := anchorRunIDs[*row.BuilderRunID]; ok {
				diffs = append(diffs, row)
			}
		} else {
			for _, branch := range anchorBranches {
				if branch == row.Branch {
					diffs = append(diffs, row)
					break
				}
			}
		}
	}
	rounds := 0
	approved := false
	for _, diff := range diffs {
		rounds++
		contract, verdict, err := loopRunFinished(ctx, reader, diff.RunID)
		if err != nil {
			return nil, err
		}
		if contract == "ok" && verdict != nil && (*verdict == "approve" || *verdict == "approve-with-changes") {
			approved = true
			break
		}
	}
	var wallDays *float64
	if len(anchors) > 0 {
		type mergeRow struct {
			Ts      string
			Payload map[string]any
		}
		merges := make([]mergeRow, 0)
		err := queryRows(ctx, reader,
			`SELECT ts, payload FROM workflow_events WHERE project = ? AND type = 'merge-approved' ORDER BY ts`,
			[]any{project}, func(qr *sql.Rows) error {
				for qr.Next() {
					var row mergeRow
					var payload sql.NullString
					if err := qr.Scan(&row.Ts, &payload); err != nil {
						return err
					}
					if payload.Valid {
						row.Payload = parseStoredPayload(payload.String)
					}
					merges = append(merges, row)
				}
				return nil
			})
		if err != nil {
			return nil, err
		}
		var mergeTs *string
		for _, branch := range anchorBranches {
			var windowStart *string
			for i := range anchors {
				if anchors[i].Branch != branch {
					continue
				}
				if windowStart == nil || anchors[i].Ts < *windowStart {
					ts := anchors[i].Ts
					windowStart = &ts
				}
			}
			if windowStart == nil {
				continue
			}
			var laterBuild *loopRunRow
			for i := range builds {
				if builds[i].Branch != branch || builds[i].Ts <= *windowStart {
					continue
				}
				if laterBuild == nil || builds[i].Ts < laterBuild.Ts {
					laterBuild = &builds[i]
				}
			}
			for _, merge := range merges {
				branchValue, _ := merge.Payload["branch"].(string)
				if branchValue != branch || merge.Ts < *windowStart {
					continue
				}
				if laterBuild != nil && merge.Ts >= laterBuild.Ts {
					continue
				}
				if mergeTs == nil || merge.Ts < *mergeTs {
					ts := merge.Ts
					mergeTs = &ts
				}
				break
			}
		}
		if mergeTs != nil {
			startRows := specs
			if len(startRows) == 0 {
				startRows = plans
			}
			if len(startRows) == 0 {
				startRows = anchors
			}
			if len(startRows) > 0 {
				startTs := startRows[0].Ts
				for _, row := range startRows[1:] {
					if row.Ts < startTs {
						startTs = row.Ts
					}
				}
				if startTs <= *mergeTs {
					startMs, okStart := ParseWorkflowTs(startTs)
					mergeMs, okMerge := ParseWorkflowTs(*mergeTs)
					if okStart && okMerge {
						value := float64(mergeMs-startMs) / 86_400_000
						wallDays = &value
					}
				}
			}
		}
	}
	return &LoopSummary{
		SpecCount: len(specs), PlanCount: len(plans), BuildCount: len(anchors), DiffCount: len(diffs),
		Rounds: rounds, Approved: approved, WallDays: wallDays,
	}, nil
}
