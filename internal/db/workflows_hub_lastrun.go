package db

import (
	"context"
	"database/sql"
	"errors"
	"math"

	"github.com/rafachavantes/jax-os/internal/core"
)

func boundedCommand(value any, cap int) *string {
	text, ok := value.(string)
	if !ok || text == "" || len(text) > cap || hasControlChars(text) {
		return nil
	}
	return &text
}

func integerInRange(value any, min, max int) (int, bool) {
	switch v := value.(type) {
	case float64:
		if math.Trunc(v) == v && int(v) >= min && int(v) <= max {
			return int(v), true
		}
	case int:
		if v >= min && v <= max {
			return v, true
		}
	}
	return 0, false
}

func finishedRunProjection(ctx context.Context, reader *DbReader, project string, row runRow, relToRepos RelToRepos, ownerProject *string) (*HubLastRun, error) {
	p := core.ProjectPayload("run-finished", row.Payload)
	role := row.Role
	runID := ""
	if row.RunID != nil {
		runID = *row.RunID
	}
	var startedPayload sql.NullString
	err := queryRowScan(ctx, reader,
		`SELECT payload FROM workflow_events WHERE project = ? AND run_id = ? AND type = 'run-started'
		 AND emitter != 'jaxos' ORDER BY id DESC LIMIT 1`, []any{project, runID}, &startedPayload)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return nil, err
	}
	sp := map[string]any{}
	if startedPayload.Valid {
		sp = core.ProjectPayload("run-started", parseStoredPayload(startedPayload.String))
	}
	kind, runtime, target := boundedRunFields(sp)
	contractStatus := "ok"
	if raw, ok := p["contract_status"].(string); ok {
		valid := false
		for _, candidate := range core.ContractStatuses {
			if raw == candidate {
				valid = true
				break
			}
		}
		if valid {
			contractStatus = raw
		}
	}
	var stage *string
	if raw, ok := p["stage"].(string); ok {
		for _, candidate := range core.Stages {
			if raw == candidate {
				value := candidate
				stage = &value
				break
			}
		}
	}
	var diagnostic *string
	if raw, ok := p["diagnostic"].(string); ok {
		diagnostic = &raw
	}
	var outcome *string
	if role == "reviewer" {
		if contractStatus == "ok" {
			if raw, ok := p["verdict"].(string); ok {
				outcome = &raw
			}
		}
	} else if raw, ok := p["result"].(string); ok {
		outcome = &raw
	}
	var headSha *string
	if role == "builder" {
		if raw, ok := p["head_sha"].(string); ok {
			headSha = &raw
		}
	}
	var finishedAt *string
	if _, ok := ParseWorkflowTs(row.Ts); ok {
		ts := row.Ts
		finishedAt = &ts
	}
	isBuild := role == "builder" && kind != nil && *kind == "build"
	var verifyCommand, buildCommand *string
	if isBuild {
		verifyCommand = boundedCommand(sp["verify"], core.WorkflowLimitVerify)
		buildCommand = boundedCommand(sp["build"], core.WorkflowLimitBuild)
	}
	var findings *Findings
	if role == "reviewer" && contractStatus == "ok" {
		if raw, ok := p["findings"].(map[string]any); ok {
			high, highOK := integerInRange(raw["high"], 0, 999)
			medium, mediumOK := integerInRange(raw["medium"], 0, 999)
			low, lowOK := integerInRange(raw["low"], 0, 999)
			if highOK && mediumOK && lowOK {
				findings = &Findings{High: high, Medium: medium, Low: low}
			}
		}
	}
	var runtimeModel *string
	if raw, ok := sp["model"].(string); ok && raw != "" {
		runtimeModel = &raw
	}
	var profileName *string
	if role == "builder" {
		if raw, ok := sp["requested_profile"].(string); ok && raw != "" {
			profileName = &raw
		}
	}
	var reportRel *string
	if raw, ok := p["report_path"].(string); ok && raw != "" && relToRepos != nil {
		reportRel = relToRepos(project, raw)
	}
	var targetRel *string
	if kind != nil && (*kind == "spec" || *kind == "plan") && relToRepos != nil {
		if raw, ok := sp["target"].(string); ok && raw != "" {
			targetRel = relToRepos(project, raw)
		}
	}
	lastRun := &HubLastRun{
		RunID: runID, Role: role, Kind: kind, Runtime: runtime, Target: target,
		FinishedAt: finishedAt, Outcome: outcome, ContractStatus: contractStatus, Stage: stage,
		Diagnostic: diagnostic, HeadSha: headSha, Findings: findings, RuntimeModel: runtimeModel,
		ProfileName: profileName, ReportRel: reportRel, TargetRel: targetRel,
		VerifyCommand: verifyCommand, BuildCommand: buildCommand,
	}
	if ownerProject != nil && *ownerProject != project {
		lastRun.DestinationProject = project
	}
	return lastRun, nil
}
