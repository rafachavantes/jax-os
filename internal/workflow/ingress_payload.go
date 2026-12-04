package workflow

import (
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
)

var (
	toolUseIDRe    = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
	githubPRURLRe  = regexp.MustCompile(`^https://github\.com/[\w.-]+/[\w.-]+/pull/[1-9][0-9]*$`)
	mergeRefRe     = regexp.MustCompile(`^[A-Za-z0-9._/-]+$`)
	mergeHeadShaRe = regexp.MustCompile(`^[0-9a-f]{7,40}$`)
	noControlRe    = regexp.MustCompile(`^[^\x00-\x1f\x7f]+$`)
)

func isISOUTCTimestamp(s string) bool {
	if !strings.HasSuffix(s, "Z") {
		return false
	}
	_, err := time.Parse(time.RFC3339Nano, s)
	return err == nil
}

func validPhaseTitle(s string) bool {
	if s == "" || !utf8.ValidString(s) {
		return false
	}
	runes := []rune(s)
	if core.IsJSWhitespace(runes[0]) || core.IsJSWhitespace(runes[len(runes)-1]) {
		return false
	}
	for _, r := range runes {
		if r == '\t' || r == '\r' || r == '\n' {
			return false
		}
	}
	return true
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
