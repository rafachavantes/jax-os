package db

import (
	"database/sql"
	"regexp"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type ExecutionRow struct {
	Destination       string   `json:"destination"`
	RunID             string   `json:"runId"`
	LatestEventID     int64    `json:"latestEventId"`
	StartEventID      *int64   `json:"startEventId"`
	FinishEventID     *int64   `json:"finishEventId"`
	Role              *string  `json:"role"`
	Kind              *string  `json:"kind"`
	Runtime           *string  `json:"runtime"`
	Model             *string  `json:"model"`
	Caller            *string  `json:"caller"`
	Profile           *string  `json:"profile"`
	Phase             *string  `json:"phase"`
	Target            *string  `json:"target"`
	FirstDispatchedAt *string  `json:"firstDispatchedAt"`
	AttemptStartedAt  *string  `json:"attemptStartedAt"`
	FinishedAt        *string  `json:"finishedAt"`
	Outcome           string   `json:"outcome"`
	Terminal          bool     `json:"terminal"`
	ContractStatus    *string  `json:"contractStatus"`
	DurationMs        *int64   `json:"durationMs"`
	Warnings          []string `json:"warnings"`
}

type ExecutionEventFact struct {
	ID      int64
	Role    *string
	Ts      string
	Payload map[string]any
}

type ExecutionFacts struct {
	Project        string
	RunID          string
	LatestEventID  int64
	Start          *ExecutionEventFact
	Finish         *ExecutionEventFact
	FirstStartTs   *string
	LastFinishTs   *string
	FinishConflict bool
}

type ExecutionPage struct {
	Rows       []ExecutionRow `json:"rows"`
	NextCursor *string        `json:"nextCursor"`
}

func projectStoredPayload(eventType string, raw sql.NullString) map[string]any {
	if !raw.Valid {
		return nil
	}
	return core.ProjectPayload(eventType, parseStoredPayload(raw.String))
}

func contractOf(payload map[string]any) string {
	if payload == nil {
		return "invalid"
	}
	raw, ok := payload["contract_status"].(string)
	if !ok || !containsValue(core.ContractStatuses, raw) {
		return "invalid"
	}
	return raw
}

type workflowRunResult struct {
	Role           string
	ContractStatus string
	Outcome        string
	Known          bool
}

// deriveWorkflowRunResult is the shared role/contract/outcome rule used by the
// execution projection and the persisted run-state facts. Warnings and reader
// filters remain at each reader boundary.
func deriveWorkflowRunResult(role string, finishPayload map[string]any) workflowRunResult {
	contract := contractOf(finishPayload)
	result := workflowRunResult{Role: role, ContractStatus: contract, Outcome: "unknown"}
	switch {
	case contract == "cancelled" || contract == "interrupted":
		result.Outcome = contract
		result.Known = true
	case role == "builder":
		if raw, ok := finishPayload["result"].(string); ok && containsValue(core.Results, raw) {
			result.Outcome = raw
			result.Known = true
		}
	case role == "reviewer":
		raw, ok := finishPayload["verdict"].(string)
		if contract == "ok" && ok && containsValue(core.Verdicts, raw) {
			result.Outcome = raw
			result.Known = true
		}
	}
	return result
}

func finiteTimestamp(ts *string) (int64, bool) {
	if ts == nil || *ts == "" || len(*ts) > executionTsMax {
		return 0, false
	}
	return ParseWorkflowTs(*ts)
}

func executionDuration(startTs, finishTs *string) *int64 {
	start, okStart := finiteTimestamp(startTs)
	finish, okFinish := finiteTimestamp(finishTs)
	if !okStart || !okFinish || finish < start {
		return nil
	}
	value := finish - start
	return &value
}

func executionPeriodAnchor(firstStart, lastFinish *string) *string {
	if _, ok := finiteTimestamp(firstStart); ok {
		return firstStart
	}
	if _, ok := finiteTimestamp(lastFinish); ok {
		return lastFinish
	}
	return nil
}

func boundedExecutionString(value any, cap int, pattern *regexp.Regexp) *string {
	text, ok := value.(string)
	if !ok || text == "" || len(text) > cap || hasControlChars(text) {
		return nil
	}
	if pattern != nil && !pattern.MatchString(text) {
		return nil
	}
	return &text
}

var tokenRe = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

// BuildExecutionRow is the single pure projection from event facts to a public row.
func BuildExecutionRow(facts ExecutionFacts) *ExecutionRow {
	if !projectLabelRe.MatchString(facts.Project) || !core.RunIDRe.MatchString(facts.RunID) {
		return nil
	}
	isRole := func(value *string) bool {
		return value != nil && (*value == "builder" || *value == "reviewer")
	}
	start := facts.Start
	if start != nil && !isRole(start.Role) {
		start = nil
	}
	finish := facts.Finish
	if finish != nil && !isRole(finish.Role) {
		finish = nil
	}
	if start == nil && finish == nil {
		return nil
	}
	var role *string
	if start != nil && isRole(start.Role) {
		role = start.Role
	} else if finish != nil && isRole(finish.Role) {
		role = finish.Role
	}
	var startPayload, finishPayload map[string]any
	if start != nil {
		startPayload = start.Payload
	}
	if finish != nil {
		finishPayload = finish.Payload
	}
	var kind *string
	if raw, ok := startPayload["kind"].(string); ok && containsValue(core.RunKinds, raw) {
		value := raw
		kind = &value
	}
	if kind != nil && *kind == "merge" {
		return nil
	}
	terminal := finish != nil && (start == nil || finish.ID > start.ID)
	var contractStatus *string
	outcome := "open"
	var resolved workflowRunResult
	if terminal {
		resolved = deriveWorkflowRunResult(*role, finishPayload)
		status := resolved.ContractStatus
		contractStatus = &status
		outcome = resolved.Outcome
	}
	warnings := make([]string, 0)
	if start == nil {
		warnings = append(warnings, "orphan")
	}
	if start != nil && finish != nil && *start.Role != *finish.Role {
		warnings = append(warnings, "role-conflict")
	}
	if terminal && facts.FinishConflict {
		warnings = append(warnings, "finish-conflict")
	}
	if kind != nil && role != nil {
		expected := "reviewer"
		if *kind == "build" {
			expected = "builder"
		}
		if *role != expected {
			warnings = append(warnings, "kind-role-conflict")
		}
	}
	if terminal && !resolved.Known {
		switch *role {
		case "builder":
			warnings = append(warnings, "result-unknown")
		case "reviewer":
			warnings = append(warnings, "verdict-unknown")
		}
	}
	if contractStatus != nil && *contractStatus == "missing" {
		warnings = append(warnings, "contract-missing")
	}
	if contractStatus != nil && *contractStatus == "invalid" {
		warnings = append(warnings, "contract-invalid")
	}
	var firstDispatchedAt *string
	if _, ok := finiteTimestamp(facts.FirstStartTs); ok {
		firstDispatchedAt = facts.FirstStartTs
	}
	if executionPeriodAnchor(facts.FirstStartTs, facts.LastFinishTs) == nil {
		warnings = append(warnings, "period-unknown")
	}
	var attemptStartedAt *string
	if start != nil {
		if _, ok := finiteTimestamp(&start.Ts); ok {
			value := start.Ts
			attemptStartedAt = &value
		} else {
			warnings = append(warnings, "attempt-timestamp-unknown")
		}
	}
	var finishedAt *string
	if terminal && finish != nil {
		if _, ok := finiteTimestamp(&finish.Ts); ok {
			value := finish.Ts
			finishedAt = &value
		}
	}
	var durationMs *int64
	if terminal {
		var startTs *string
		if start != nil {
			startTs = &start.Ts
		}
		var finishTs *string
		if finish != nil {
			finishTs = &finish.Ts
		}
		durationMs = executionDuration(startTs, finishTs)
		if durationMs == nil {
			warnings = append(warnings, "duration-unknown")
		}
	}
	var runtime *string
	if raw, ok := startPayload["runtime"].(string); ok && containsValue(core.Runtimes, raw) {
		value := raw
		runtime = &value
	}
	row := &ExecutionRow{
		Destination: facts.Project, RunID: facts.RunID, LatestEventID: facts.LatestEventID,
		Role: role, Kind: kind, Runtime: runtime,
		Model:             boundedExecutionString(startPayload["model"], core.WorkflowLimitModel, nil),
		Caller:            boundedExecutionString(startPayload["caller"], 32, nil),
		Profile:           boundedExecutionString(startPayload["requested_profile"], core.WorkflowLimitPhase, nil),
		Phase:             boundedExecutionString(startPayload["phase"], core.WorkflowLimitPhase, tokenRe),
		Target:            boundedExecutionString(startPayload["target"], core.WorkflowLimitTarget, nil),
		FirstDispatchedAt: firstDispatchedAt, AttemptStartedAt: attemptStartedAt, FinishedAt: finishedAt,
		Outcome: outcome, Terminal: terminal, ContractStatus: contractStatus, DurationMs: durationMs,
		Warnings: warnings,
	}
	if start != nil {
		id := start.ID
		row.StartEventID = &id
	}
	if finish != nil {
		id := finish.ID
		row.FinishEventID = &id
	}
	return row
}

func executionPeriodCutoff(period string, nowMs int64) *string {
	if period == "all" {
		return nil
	}
	days := int64(30)
	if period == "7d" {
		days = 7
	}
	value := core.FormatTS(timeFromMs(nowMs - days*86_400_000))
	return &value
}

func timeFromMs(ms int64) time.Time { return time.UnixMilli(ms) }
