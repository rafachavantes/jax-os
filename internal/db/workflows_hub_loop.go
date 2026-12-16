package db

import (
	"context"
	"database/sql"
	"sort"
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

type hubLoopFinish struct {
	contract string
	verdict  *string
}

type hubLoopMerge struct {
	ts     string
	branch string
}

type hubLoopData struct {
	starts   map[string][]loopRunRow
	finishes map[string]hubLoopFinish
	merges   map[string][]hubLoopMerge
}

func newHubLoopData() *hubLoopData {
	return &hubLoopData{
		starts:   make(map[string][]loopRunRow),
		finishes: make(map[string]hubLoopFinish),
		merges:   make(map[string][]hubLoopMerge),
	}
}

func (s *hubSnapshot) loadHubLoopData(projects []string) (*hubLoopData, error) {
	data := newHubLoopData()
	if len(projects) == 0 {
		return data, nil
	}
	projectsJSON, err := hubJSONList(projects)
	if err != nil {
		return nil, err
	}
	err = s.queryRows(
		`SELECT project, id, run_id, ts,
		        CASE WHEN json_valid(payload) AND json_type(payload, '$.kind') = 'text'
		             THEN json_extract(payload, '$.kind') END,
		        CASE WHEN json_valid(payload) AND json_type(payload, '$.phase') = 'text'
		             THEN json_extract(payload, '$.phase') END,
		        CASE WHEN json_valid(payload) AND json_type(payload, '$.target') = 'text'
		             THEN json_extract(payload, '$.target') END,
		        CASE WHEN json_valid(payload) AND json_type(payload, '$.builder_run_id') = 'text'
		             THEN json_extract(payload, '$.builder_run_id') END
		 FROM workflow_events
		 WHERE project IN (SELECT value FROM json_each(?))
		   AND type = 'run-started' AND run_id IS NOT NULL AND role IN ('builder', 'reviewer')
		   AND CASE WHEN json_valid(payload) THEN json_extract(payload, '$.kind') END IN ('spec', 'plan', 'diff', 'build')
		 ORDER BY project, ts, id`, []any{projectsJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project string
				var id int64
				var runID, ts string
				var kind, phase, branch, builderRunID sql.NullString
				if err := rows.Scan(&project, &id, &runID, &ts, &kind, &phase, &branch, &builderRunID); err != nil {
					return err
				}
				row := loopRunRow{
					ID: id, RunID: runID, Ts: ts,
					Kind: kind.String, Phase: phase.String, Branch: branch.String,
				}
				if builderRunID.Valid {
					value := builderRunID.String
					row.BuilderRunID = &value
				}
				data.starts[project] = append(data.starts[project], row)
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	diffRunIDs := make(map[string]struct{})
	for _, rows := range data.starts {
		for _, row := range rows {
			if row.Kind == "diff" {
				diffRunIDs[row.RunID] = struct{}{}
			}
		}
	}
	if len(diffRunIDs) > 0 {
		diffIDs := make([]string, 0, len(diffRunIDs))
		for runID := range diffRunIDs {
			diffIDs = append(diffIDs, runID)
		}
		sort.Strings(diffIDs)
		diffJSON, err := hubJSONList(diffIDs)
		if err != nil {
			return nil, err
		}
		err = s.queryRows(
			`SELECT run_id,
			        CASE WHEN json_valid(payload) AND json_type(payload, '$.contract_status') = 'text'
			             THEN json_extract(payload, '$.contract_status') END,
			        CASE WHEN json_valid(payload) AND json_type(payload, '$.verdict') = 'text'
			             THEN json_extract(payload, '$.verdict') END
			 FROM workflow_events
			 WHERE type = 'run-finished' AND run_id IN (SELECT value FROM json_each(?))
			 ORDER BY id`, []any{diffJSON}, func(rows *sql.Rows) error {
				for rows.Next() {
					var runID string
					var contract, verdict sql.NullString
					if err := rows.Scan(&runID, &contract, &verdict); err != nil {
						return err
					}
					if _, exists := data.finishes[runID]; exists {
						continue
					}
					finish := hubLoopFinish{contract: contract.String}
					if verdict.Valid {
						value := verdict.String
						finish.verdict = &value
					}
					data.finishes[runID] = finish
				}
				return nil
			})
		if err != nil {
			return nil, err
		}
	}
	err = s.queryRows(
		`SELECT project, ts,
		        CASE WHEN json_valid(payload) AND json_type(payload, '$.branch') = 'text'
		             THEN json_extract(payload, '$.branch') END
		 FROM workflow_events
		 WHERE project IN (SELECT value FROM json_each(?)) AND type = 'merge-approved'
		 ORDER BY project, ts, id`, []any{projectsJSON}, func(rows *sql.Rows) error {
			for rows.Next() {
				var project, ts string
				var branch sql.NullString
				if err := rows.Scan(&project, &ts, &branch); err != nil {
					return err
				}
				data.merges[project] = append(data.merges[project], hubLoopMerge{ts: ts, branch: branch.String})
			}
			return nil
		})
	if err != nil {
		return nil, err
	}
	return data, nil
}

func (data *hubLoopData) summaryFor(project string) *LoopSummary {
	rows := data.starts[project]
	if len(rows) == 0 {
		return nil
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
		finish, ok := data.finishes[diff.RunID]
		if !ok {
			continue
		}
		if finish.contract == "ok" && finish.verdict != nil && (*finish.verdict == "approve" || *finish.verdict == "approve-with-changes") {
			approved = true
			break
		}
	}
	var wallDays *float64
	if len(anchors) > 0 {
		merges := data.merges[project]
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
				if merge.branch != branch || merge.ts < *windowStart {
					continue
				}
				if laterBuild != nil && merge.ts >= laterBuild.Ts {
					continue
				}
				if mergeTs == nil || merge.ts < *mergeTs {
					ts := merge.ts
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
	}
}

func getLoopSummary(ctx context.Context, reader *DbReader, project string) (*LoopSummary, error) {
	var summary *LoopSummary
	err := withHubSnapshot(ctx, reader, func(s *hubSnapshot) error {
		data, err := s.loadHubLoopData([]string{project})
		if err != nil {
			return err
		}
		summary = data.summaryFor(project)
		return nil
	})
	return summary, err
}
