package workflow

import (
	"math"
	"regexp"

	"github.com/rafachavantes/jax-os/internal/core"
)

var (
	sha40Re      = regexp.MustCompile(`^[0-9a-f]{40}$`)
	controlAnyRe = regexp.MustCompile(`[\x00-\x1f]`)
)

func isInteger(v any) (int64, bool) {
	n, ok := numberValue(v)
	if !ok || math.Trunc(n) != n || n > 9007199254740991 || n < -9007199254740991 {
		return 0, false
	}
	return int64(n), true
}

func hasKey(obj map[string]any, key string) bool {
	_, ok := obj[key]
	return ok
}

func hasControl(s string) bool { return controlAnyRe.MatchString(s) }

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
