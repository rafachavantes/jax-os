package workflow

import (
	"github.com/rafachavantes/jax-os/internal/core"
)

func validateQuestions(v any) {
	list, ok := v.([]any)
	if !ok || len(list) == 0 || len(list) > core.WorkflowLimitQuestions {
		fail("questions must be a non-empty array (max %d)", core.WorkflowLimitQuestions)
	}
	for _, raw := range list {
		q, ok := isObj(raw)
		if !ok {
			fail("question must be an object")
		}
		onlyKeys(q, "question", "header", "options", "multiSelect")
		reqStr(q, "question", core.WorkflowLimitQuestionText, nil)
		optStr(q, "header", core.WorkflowLimitHeader, nil)
		if multi, present := q["multiSelect"]; present {
			if _, ok := multi.(bool); !ok {
				fail("multiSelect must be boolean")
			}
		}
		opts, ok := q["options"].([]any)
		if !ok || len(opts) == 0 || len(opts) > core.WorkflowLimitOptions {
			fail("options must be a non-empty array (max %d)", core.WorkflowLimitOptions)
		}
		for _, rawOpt := range opts {
			o, ok := isObj(rawOpt)
			if !ok {
				fail("option must be an object")
			}
			onlyKeys(o, "label", "description")
			reqStr(o, "label", core.WorkflowLimitOptionLabel, nil)
			optStr(o, "description", core.WorkflowLimitOptionDesc, nil)
		}
	}
}

func validatePayload(eventType, role, source string, p map[string]any) {
	switch eventType {
	case "run-started":
		validateRunStarted(role, p)
	case "run-finished":
		validateRunFinished(role, p)
	case "question":
		onlyKeys(p, "tool_use_id", "questions")
		reqStr(p, "tool_use_id", core.WorkflowLimitToolUseID, toolUseIDRe)
		validateQuestions(p["questions"])
	case "question-resolved":
		onlyKeys(p, "tool_use_id")
		reqStr(p, "tool_use_id", core.WorkflowLimitToolUseID, toolUseIDRe)
	case "attention-needed":
		onlyKeys(p, "reason", "excerpt")
		reqStr(p, "reason", core.WorkflowLimitReason, nil)
		optStr(p, "excerpt", core.WorkflowLimitAttentionExcerpt, nil)
	case "turn-stopped":
		validateTurnStopped(source, p)
	case "turn-started":
		onlyKeys(p)
	case "tool-used":
		onlyKeys(p, "tool")
		reqStr(p, "tool", core.WorkflowLimitTool, noControlRe)
	case "subagent-started":
		onlyKeys(p, "agent_id", "agent_type")
		reqStr(p, "agent_id", core.WorkflowLimitAgentID, noControlRe)
		reqStr(p, "agent_type", core.WorkflowLimitAgentType, noControlRe)
	case "subagent-stopped":
		onlyKeys(p, "agent_id")
		reqStr(p, "agent_id", core.WorkflowLimitAgentID, noControlRe)
	case "question-answered":
		validateQuestionAnswered(p)
	case "merge-approved":
		validateMergeApproved(p)
	case "pr-opened":
		validatePROpened(p)
	case "gc-removed":
		onlyKeys(p, "run_id", "branch", "worktree", "reason", "age_days")
		reqStr(p, "run_id", 12, core.RunIDRe)
		reqStr(p, "branch", core.WorkflowLimitTarget, nil)
		reqStr(p, "worktree", core.WorkflowLimitReportPath, nil)
		reqStr(p, "reason", core.WorkflowLimitReason, nil)
		age, ok := numberValue(p["age_days"])
		if !ok || age < 0 || age != age {
			fail("age_days must be a non-negative number")
		}
	case "builder-launched":
		onlyKeys(p, "launched_at", "worktree", "runtime_model", "model", "profile")
		launched := reqStr(p, "launched_at", 64, nil)
		if !isISOUTCTimestamp(launched) {
			fail("launched_at must be an ISO-8601 UTC instant")
		}
		reqStr(p, "worktree", core.WorkflowLimitReportPath, nil)
		reqStr(p, "runtime_model", 128, nil)
		reqStr(p, "model", 128, nil)
		if _, ok := oneOf(p["profile"], []string{"default", "fallback"}); !ok {
			fail("profile not allowed")
		}
	case "mission-status-updated":
		onlyKeys(p, "missionId", "missionName", "missionStatusLine", "milestonesDone", "milestonesTotal")
		posInt(p, "missionId")
		if name, ok := p["missionName"].(string); !ok || !core.ValidMissionText(name, 80) {
			fail("missionName must be a valid mission text up to 80 chars")
		}
		statusLine, ok := p["missionStatusLine"].(string)
		if !ok || (statusLine != "" && !core.ValidMissionText(statusLine, 280)) {
			fail("missionStatusLine must be '' or a valid mission text up to 280 chars")
		}
		done := nonNegInt(p, "milestonesDone")
		total := nonNegInt(p, "milestonesTotal")
		if done > total {
			fail("milestonesDone must not exceed milestonesTotal")
		}
		if total > 12 {
			fail("milestonesTotal must not exceed 12")
		}
	case "mission-finished":
		onlyKeys(p, "missionId", "missionName", "outcome")
		posInt(p, "missionId")
		if name, ok := p["missionName"].(string); !ok || !core.ValidMissionText(name, 80) {
			fail("missionName must be a valid mission text up to 80 chars")
		}
		if _, ok := oneOf(p["outcome"], []string{"done", "cancelled"}); !ok {
			fail("outcome not allowed")
		}
	}
}

func validateRunStarted(role string, p map[string]any) {
	onlyKeys(p,
		"phase", "runtime", "kind", "target", "caller", "caller_session", "caller_pane",
		"model", "effort", "verify", "build", "session", "repo", "requested_profile",
		"root_build_run_id", "resumes_run_id", "builder_run_id")
	reqStr(p, "phase", core.WorkflowLimitPhase, tokenRe)
	if _, ok := oneOf(p["runtime"], core.Runtimes); !ok {
		fail("runtime not allowed")
	}
	kind, ok := oneOf(p["kind"], core.RunKinds)
	if !ok {
		fail("kind not allowed")
	}
	reqStr(p, "target", core.WorkflowLimitTarget, nil)
	if _, ok := oneOf(p["caller"], core.Callers); !ok {
		fail("caller not allowed")
	}
	reqStr(p, "caller_session", core.WorkflowLimitCallerSession, nil)
	optStr(p, "caller_pane", core.WorkflowLimitCallerPane, nil)
	reqStr(p, "model", core.WorkflowLimitModel, nil)
	reqStr(p, "effort", core.WorkflowLimitEffort, nil)
	reqStr(p, "session", core.WorkflowLimitSession, nil)
	reqStr(p, "repo", core.WorkflowLimitRepo, nil)
	if kind == "build" {
		reqStr(p, "verify", core.WorkflowLimitVerify, nil)
		optStr(p, "build", core.WorkflowLimitBuild, nil)
	} else if hasKey(p, "verify") || hasKey(p, "build") {
		fail("verify/build only for kind build")
	}
	runtime, _ := p["runtime"].(string)
	managed := role == "builder" && kind == "build" && runtime == "opencode-builder"
	lineageKeys := []string{"requested_profile", "root_build_run_id", "resumes_run_id"}
	if managed {
		if profile, ok := oneOf(p["requested_profile"], []string{"default", "fallback"}); !ok {
			if hasKey(p, "requested_profile") {
				_ = profile
				fail("requested_profile not allowed")
			}
			fail("requested_profile required")
		}
		reqStr(p, "root_build_run_id", 12, core.RunIDRe)
		optStr(p, "resumes_run_id", 12, core.RunIDRe)
	} else {
		for _, k := range lineageKeys {
			if hasKey(p, k) {
				fail("lineage only for managed builder runs")
			}
		}
	}
	if kind == "diff" {
		reqStr(p, "builder_run_id", 12, core.RunIDRe)
	} else if hasKey(p, "builder_run_id") {
		fail("builder_run_id only for kind diff")
	}
}

func validateRunFinished(role string, p map[string]any) {
	onlyKeys(p,
		"phase", "exit_code", "contract_status", "report_path", "summary", "head_sha",
		"cleanup_error", "verdict", "result", "tail", "reason", "stage", "diagnostic",
		"findings", "log_context", "tally")
	reqStr(p, "phase", core.WorkflowLimitPhase, tokenRe)
	contractStatus, ok := oneOf(p["contract_status"], core.ContractStatuses)
	if !ok {
		fail("contract_status not allowed")
	}
	notFinalized := contractStatus == "cancelled" || contractStatus == "interrupted"
	cancelled := contractStatus == "cancelled"
	ecRaw, ecPresent := p["exit_code"]
	if notFinalized {
		if !ecPresent || ecRaw != nil {
			fail("exit_code must be null when contract_status is cancelled or interrupted")
		}
	} else {
		ec, ok := numberValue(ecRaw)
		if !ok || ec != float64(int64(ec)) || ec < 0 || ec > 255 {
			fail("exit_code must be an integer 0-255")
		}
	}
	rpRaw, rpPresent := p["report_path"]
	if notFinalized {
		if !rpPresent || rpRaw != nil {
			fail("report_path must be null when contract_status is cancelled or interrupted")
		}
	} else {
		reqStr(p, "report_path", core.WorkflowLimitReportPath, nil)
	}
	v, present := p["summary"]
	if !present {
		fail("summary required")
	}
	summary, ok := v.(string)
	if !ok || summary == "" {
		fail("summary must be a non-empty string")
	}
	if runeLen(summary) > core.WorkflowLimitSummary {
		fail("summary exceeds %d chars", core.WorkflowLimitSummary)
	}
	if hasControl(summary) {
		fail("summary must be a single line")
	}
	optStr(p, "cleanup_error", core.WorkflowLimitError, nil)
	sha, shaPresent := p["head_sha"]
	if role == "builder" {
		if !shaPresent {
			fail("head_sha required for builder runs")
		}
		if sha != nil {
			s, ok := sha.(string)
			if !ok || !sha40Re.MatchString(s) {
				fail("head_sha must be a full 40-hex sha or null")
			}
		}
	} else if shaPresent && sha != nil {
		fail("head_sha only for builder runs")
	}
	if role == "reviewer" && contractStatus == "ok" {
		if _, ok := oneOf(p["verdict"], core.Verdicts); !ok {
			fail("verdict required for reviewer runs with contract_status ok")
		}
	} else if hasKey(p, "verdict") {
		fail("verdict only for reviewer runs with contract_status ok")
	}
	if hasKey(p, "findings") {
		if role != "reviewer" || contractStatus != "ok" {
			fail("findings only for reviewer runs with contract_status ok")
		}
		if !validFindings(p["findings"]) {
			delete(p, "findings")
		}
	}
	if hasKey(p, "tally") {
		if role != "reviewer" || contractStatus != "ok" {
			fail("tally only for reviewer runs with contract_status ok")
		}
		t, ok := p["tally"].(string)
		if !ok || t == "" {
			fail("tally must be a non-empty string")
		}
		if runeLen(t) > core.WorkflowLimitTally {
			fail("tally exceeds %d chars", core.WorkflowLimitTally)
		}
		if hasControl(t) {
			fail("tally must be a single line")
		}
	}
	if role == "builder" && !cancelled {
		if contractStatus == "ok" && !hasKey(p, "result") {
			fail("result required for builder runs with contract_status ok")
		}
		if contractStatus == "interrupted" {
			if result, _ := p["result"].(string); result != "failure" {
				fail("result must be failure for an interrupted builder row")
			}
		}
		if hasKey(p, "result") {
			if _, ok := oneOf(p["result"], core.Results); !ok {
				fail("result not allowed")
			}
		}
	} else if hasKey(p, "result") {
		fail("result only for builder runs with contract_status ok/missing/invalid/interrupted")
	}
	if cancelled {
		if hasKey(p, "stage") {
			fail("stage only for contract_status other than cancelled")
		}
		if hasKey(p, "diagnostic") {
			fail("diagnostic only for contract_status other than cancelled")
		}
	} else {
		interrupted := contractStatus == "interrupted"
		if interrupted && !hasKey(p, "stage") {
			fail("stage required for contract_status interrupted")
		}
		if hasKey(p, "stage") {
			stage, ok := oneOf(p["stage"], core.Stages)
			if !ok {
				fail("stage not allowed")
			}
			if interrupted && stage != "runtime" && stage != "worker" {
				fail("stage must be runtime or worker for contract_status interrupted")
			}
		}
		if interrupted && !hasKey(p, "diagnostic") {
			fail("diagnostic required for contract_status interrupted")
		}
		if hasKey(p, "diagnostic") {
			d, ok := p["diagnostic"].(string)
			if !ok || d == "" {
				fail("diagnostic must be a non-empty string")
			}
			if runeLen(d) > 300 {
				fail("diagnostic exceeds 300 chars")
			}
			if hasControl(d) {
				fail("diagnostic must be a single line")
			}
		}
	}
	diagnosable := contractStatus == "missing" || contractStatus == "invalid"
	if !diagnosable {
		if hasKey(p, "tail") {
			fail("tail only for contract_status missing/invalid")
		}
		if hasKey(p, "reason") {
			fail("reason only for contract_status missing/invalid")
		}
		if hasKey(p, "log_context") {
			fail("log_context only for contract_status missing/invalid")
		}
	} else {
		if hasKey(p, "tail") && !hasKey(p, "reason") {
			fail("reason required when tail is present")
		}
		if hasKey(p, "reason") && !hasKey(p, "tail") {
			fail("tail required when reason is present")
		}
		if hasKey(p, "tail") {
			t, ok := p["tail"].(string)
			if !ok {
				fail("tail must be a string")
			}
			if runeLen(t) > core.WorkflowLimitChildTail {
				fail("tail exceeds %d chars", core.WorkflowLimitChildTail)
			}
		}
		if hasKey(p, "reason") {
			if _, ok := oneOf(p["reason"], core.ChildLogReasons); !ok {
				fail("reason not allowed")
			}
		}
		if hasKey(p, "log_context") {
			lc, ok := p["log_context"].([]any)
			if !ok || len(lc) == 0 || len(lc) > core.WorkflowLimitLogMax {
				fail("log_context must be an array of 1-%d strings", core.WorkflowLimitLogMax)
			}
			for _, chunkRaw := range lc {
				chunk, ok := chunkRaw.(string)
				if !ok || chunk == "" {
					fail("log_context entries must be non-empty strings")
				}
				if runeLen(chunk) > core.WorkflowLimitLogChunk {
					fail("log_context entry exceeds %d chars", core.WorkflowLimitLogChunk)
				}
				if hasControl(chunk) {
					fail("log_context entries must be a single line")
				}
			}
		}
	}
}

func validFindings(raw any) bool {
	f, ok := isObj(raw)
	if !ok {
		return false
	}
	for _, key := range []string{"high", "medium", "low"} {
		n, ok := isInteger(f[key])
		if !ok || n < 0 || n > core.WorkflowFindingsCountMax {
			return false
		}
	}
	return true
}

func validateTurnStopped(source string, p map[string]any) {
	onlyKeys(p, "capsule_status", "capsule_minutes", "excerpt", "message_tail", "capsule_rule",
		"capsule_attempts", "merge_ask", "merge_branch", "merge_target", "merge_head_sha")
	if rule, _ := p["capsule_rule"].(string); rule == "merge-question" {
		if source != "deterministic" {
			fail("capsule_rule merge-question requires source deterministic")
		}
		if status, _ := p["capsule_status"].(string); status != "needs_input" {
			fail("capsule_rule merge-question requires capsule_status needs_input")
		}
		if n, ok := numberValue(p["capsule_attempts"]); !ok || n != 0 {
			fail("capsule_rule merge-question requires capsule_attempts 0")
		}
		if n, ok := numberValue(p["merge_ask"]); !ok || n != 1 {
			fail("capsule_rule merge-question requires merge_ask 1")
		}
		for _, k := range []string{"message_tail", "capsule_minutes", "excerpt"} {
			if hasKey(p, k) {
				fail("%s cannot accompany a merge-question payload", k)
			}
		}
		reqStr(p, "merge_branch", 200, mergeRefRe)
		reqStr(p, "merge_target", 200, mergeRefRe)
		shaRaw, present := p["merge_head_sha"]
		if !present {
			fail("merge_head_sha required")
		}
		if shaRaw != nil {
			s, ok := shaRaw.(string)
			if !ok || !mergeHeadShaRe.MatchString(s) {
				fail("merge_head_sha malformed")
			}
		}
		return
	}
	if hasKey(p, "capsule_attempts") {
		fail("payload: unknown key capsule_attempts")
	}
	for _, k := range []string{"merge_branch", "merge_target", "merge_head_sha"} {
		if hasKey(p, k) {
			fail("%s requires merge_ask 1 on a merge-question payload", k)
		}
	}
	if hasKey(p, "merge_ask") {
		if n, ok := numberValue(p["merge_ask"]); !ok || n != 0 {
			fail("merge_ask must be 0 outside a merge-question payload")
		}
	}
	tagged := hasKey(p, "capsule_rule") || hasKey(p, "capsule_status") || hasKey(p, "capsule_minutes") || hasKey(p, "excerpt")
	if tagged && hasKey(p, "message_tail") {
		fail("message_tail cannot accompany a tagged payload")
	}
	if tagged {
		if !hasKey(p, "capsule_rule") {
			fail("a tagged payload requires capsule_rule tag")
		}
		if rule, _ := p["capsule_rule"].(string); rule != "tag" {
			fail("capsule_rule not allowed from a producer")
		}
		if source != "deterministic" {
			fail("capsule_rule tag requires source deterministic")
		}
		status, ok := oneOf(p["capsule_status"], []string{"done", "needs_input", "waiting", "blocked", "unknown"})
		if !ok {
			fail("capsule_rule tag requires a capsule_status")
		}
		if status == "unknown" {
			fail("capsule_rule tag cannot be unknown")
		}
		if status == "waiting" {
			m, ok := numberValue(p["capsule_minutes"])
			if !ok || m != float64(int64(m)) || m < 1 || m > 480 {
				fail("capsule_minutes must be 1-480")
			}
		} else if hasKey(p, "capsule_minutes") {
			fail("capsule_minutes only with capsule_status waiting")
		}
		optStr(p, "excerpt", core.WorkflowLimitCapsuleExcerpt, nil)
	} else {
		optStr(p, "message_tail", core.WorkflowLimitMessageTail, nil)
	}
}

func validateQuestionAnswered(p map[string]any) {
	onlyKeys(p, "kind", "question_event_id", "tool_use_id", "mutation_id", "ok", "error")
	kind, ok := oneOf(p["kind"], []string{"structured", "freeform"})
	if !ok {
		fail("kind not allowed")
	}
	posInt(p, "question_event_id")
	toolRaw, present := p["tool_use_id"]
	if !present {
		fail("tool_use_id required")
	}
	if kind == "structured" {
		s, ok := toolRaw.(string)
		if !ok || !toolUseIDRe.MatchString(s) || core.UTF16Len(s) > core.WorkflowLimitToolUseID {
			fail("tool_use_id must be a valid string for kind structured")
		}
	} else if toolRaw != nil {
		fail("tool_use_id must be null for kind freeform")
	}
	posInt(p, "mutation_id")
	if _, ok := p["ok"].(bool); !ok {
		fail("ok must be boolean")
	}
	optStr(p, "error", core.WorkflowLimitError, nil)
}

func validateMergeApproved(p map[string]any) {
	onlyKeys(p, "phase", "branch", "sha", "target", "approved_by", "merge_sha", "pr_number", "pr_url", "checks", "mission_id")
	phase := reqStr(p, "phase", core.WorkflowLimitSummary, nil)
	if !validPhaseTitle(phase) {
		fail("phase malformed")
	}
	reqStr(p, "branch", core.WorkflowLimitTarget, nil)
	reqStr(p, "target", core.WorkflowLimitTarget, nil)
	for _, key := range []string{"sha", "merge_sha"} {
		s, ok := p[key].(string)
		if !ok || !sha40Re.MatchString(s) {
			fail("%s must be a full 40-hex sha", key)
		}
	}
	approvedBy, ok := oneOf(p["approved_by"], []string{"owner", "rafa"})
	if !ok || approvedBy == "" {
		fail("approved_by must be owner")
	}
	if hasKey(p, "pr_number") {
		posInt(p, "pr_number")
	}
	if hasKey(p, "mission_id") {
		posInt(p, "mission_id")
	}
	if hasKey(p, "pr_url") {
		reqStr(p, "pr_url", core.WorkflowLimitPRURL, githubPRURLRe)
	}
	if hasKey(p, "checks") {
		checks, ok := isObj(p["checks"])
		if !ok {
			fail("checks must be an object")
		}
		mode, ok := oneOf(checks["mode"], []string{"reused", "run", "resumed"})
		if !ok {
			fail("checks.mode not allowed")
		}
		if mode == "reused" {
			onlyKeys(checks, "mode", "source_review_run_id", "head_sha")
			reqStr(checks, "source_review_run_id", 12, core.RunIDRe)
			reqStr(checks, "head_sha", 40, sha40Re)
		} else {
			onlyKeys(checks, "mode")
		}
	}
}

func validatePROpened(p map[string]any) {
	onlyKeys(p, "repo", "branch", "sha", "base", "pr_number", "pr_url", "kind", "snapshot_sha")
	reqStr(p, "repo", core.WorkflowLimitRepo, nil)
	reqStr(p, "branch", core.WorkflowLimitTarget, nil)
	reqStr(p, "sha", 40, sha40Re)
	reqStr(p, "base", core.WorkflowLimitTarget, nil)
	posInt(p, "pr_number")
	reqStr(p, "pr_url", core.WorkflowLimitPRURL, githubPRURLRe)
	if _, ok := oneOf(p["kind"], []string{"feature", "release"}); !ok {
		fail("kind not allowed")
	}
	optStr(p, "snapshot_sha", 40, sha40Re)
}
