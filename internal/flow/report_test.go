package flow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
)

const validBuilderReport = `---
run_id: aaaaaaaaaaaa
project: demo
role: builder
phase: p1
result: success
summary: all done
---

Body.
`

func TestValidateReportStrictAndLoose(t *testing.T) {
	t.Run("strict ok", func(t *testing.T) {
		got := ValidateReport(validBuilderReport, "aaaaaaaaaaaa", "demo", "builder", "p1")
		if got.Status != "ok" || got.Outcome != "success" || got.Summary != "all done" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("wrong run id falls back to loose scan", func(t *testing.T) {
		text := strings.Replace(validBuilderReport, "aaaaaaaaaaaa", "bbbbbbbbbbbb", 1)
		got := ValidateReport(text, "aaaaaaaaaaaa", "demo", "builder", "p1")
		if got.Status != "ok" || got.Outcome != "success" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("defective summary is invalid", func(t *testing.T) {
		text := strings.Replace(validBuilderReport, "summary: all done", "summary:", 1)
		got := ValidateReport(text, "aaaaaaaaaaaa", "demo", "builder", "p1")
		if got.Status != "invalid" || got.Summary != "Report invalid" || got.Outcome != "success" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("code fence trap ignored", func(t *testing.T) {
		text := "```\nresult: success\nsummary: fake\n```\n\nsummary: real summary\nresult: failure\n"
		got := ValidateReport(text, "x", "demo", "builder", "p1")
		if got.Status != "ok" || got.Outcome != "failure" || got.Summary != "real summary" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("missing summary is invalid and keeps diagnostic fallback", func(t *testing.T) {
		builderText := "## Report\n\nThis is the body line.\n\nresult: success\n"
		got := ValidateReport(builderText, "x", "demo", "builder", "p1")
		if got.Status != "invalid" || got.Summary != "This is the body line." || got.Outcome != "success" {
			t.Fatalf("builder missing summary = %+v", got)
		}
		reviewerText := "## Review\n\nLooks clean.\n\nverdict: approve\n"
		gotRev := ValidateReport(reviewerText, "x", "demo", "reviewer", "p1")
		if gotRev.Status != "invalid" || gotRev.Summary != "Looks clean." || gotRev.Outcome != "approve" {
			t.Fatalf("reviewer missing summary = %+v", gotRev)
		}
		bare := ValidateReport("verdict: approve\n", "x", "demo", "reviewer", "p1")
		if bare.Status != "invalid" || bare.Summary != "no summary in report" || bare.Outcome != "approve" {
			t.Fatalf("bare reviewer = %+v", bare)
		}
	})
	t.Run("loose outcome and valid summary is ok", func(t *testing.T) {
		got := ValidateReport("verdict: approve\nsummary: no findings\n", "x", "demo", "reviewer", "p1")
		if got.Status != "ok" || got.Outcome != "approve" || got.Summary != "no findings" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("markup labels", func(t *testing.T) {
		text := "**verdict**: approve-with-changes\n* summary: ok fine\n"
		got := ValidateReport(text, "x", "demo", "reviewer", "p1")
		if got.Status != "ok" || got.Outcome != "approve-with-changes" || got.Summary != "ok fine" {
			t.Fatalf("got %+v", got)
		}
	})
	t.Run("garbage outcome is invalid and keeps summary", func(t *testing.T) {
		text := "result: nonsense\nsummary: useful\n"
		got := ValidateReport(text, "x", "demo", "builder", "p1")
		if got.Status != "invalid" || got.Summary != "useful" || got.Outcome != "nonsense" {
			t.Fatalf("got %+v", got)
		}
	})
}

func TestFinalizeBuilderReportLocksAndRefusesSymlink(t *testing.T) {
	root := t.TempDir()
	worktree := filepath.Join(root, "wt")
	if err := os.MkdirAll(filepath.Join(worktree, ".local", "reports"), 0o700); err != nil {
		t.Fatal(err)
	}
	report := filepath.Join(worktree, ".local", "reports", "aaaaaaaaaaaa.md")
	if err := os.WriteFile(report, []byte(validBuilderReport), 0o600); err != nil {
		t.Fatal(err)
	}
	e, _, _ := testEnv(t)
	status, summary, outcome := FinalizeBuilderReport(e, worktree, report, "aaaaaaaaaaaa", "demo", "p1")
	if status != "ok" || summary != "all done" || outcome != "success" {
		t.Fatalf("status=%s summary=%s outcome=%s", status, summary, outcome)
	}
	info, err := os.Stat(report)
	if err != nil || info.Mode().Perm() != 0o444 {
		t.Fatalf("mode = %v", info.Mode())
	}
	target := filepath.Join(worktree, "elsewhere.md")
	if err := os.WriteFile(target, []byte(validBuilderReport), 0o600); err != nil {
		t.Fatal(err)
	}
	symlink := filepath.Join(worktree, ".local", "reports", "bbbbbbbbbbbb.md")
	if err := os.Symlink(target, symlink); err != nil {
		t.Fatal(err)
	}
	if status, _, _ := FinalizeBuilderReport(e, worktree, symlink, "bbbbbbbbbbbb", "demo", "p1"); status != "invalid" {
		t.Fatalf("symlink status = %s", status)
	}
}

func TestDeriveOutcomeLadder(t *testing.T) {
	blocked := DeriveOutcome(Evidence{
		Role: "builder", ReportResult: "blocked", HasReportResult: true,
		ReportSummary: "needs input", ContractStatus: "ok",
	})
	if blocked.Result != "blocked" || blocked.Stage != "report" || blocked.Diagnostic != "needs input" {
		t.Fatalf("blocked = %+v", blocked)
	}
	claimedSuccessButError := DeriveOutcome(Evidence{
		Role: "builder", ReportResult: "success", HasReportResult: true, ContractStatus: "ok",
		StreamLastLine: `{"type":"error","error":{"name":"APIError","data":{"statusCode":402,"message":"insufficient credits"}}}`,
		ExitCode:       0, ExitKnown: true, TestsWritten: true,
	})
	if claimedSuccessButError.Result != "failure" || claimedSuccessButError.Stage != "runtime" {
		t.Fatalf("runtime override = %+v", claimedSuccessButError)
	}
	verifyFailed := DeriveOutcome(Evidence{
		Role: "builder", ReportResult: "success", HasReportResult: true, ContractStatus: "ok",
		ExitCode: 0, ExitKnown: true, TestsWritten: true,
		VerifyFrames: []VerifyFrame{{Command: "go test", Result: RunResult{Code: 1, Stderr: "FAIL"}}},
	})
	if verifyFailed.Result != "failure" || verifyFailed.Stage != "verify" || !strings.Contains(verifyFailed.Diagnostic, "go test exit 1") {
		t.Fatalf("verify override = %+v", verifyFailed)
	}
	labelless := DeriveOutcome(Evidence{
		Role: "builder", ContractStatus: "invalid", ExitCode: 0, ExitKnown: true,
		TestsWritten: true, IsDescendant: true,
	})
	if labelless.Result != "success" || labelless.Stage != "report" || labelless.Diagnostic != "report invalid" {
		t.Fatalf("labelless = %+v", labelless)
	}
	noCommit := DeriveOutcome(Evidence{
		Role: "builder", ContractStatus: "invalid", ExitCode: 0, ExitKnown: true, TestsWritten: true,
	})
	if noCommit.Result != "failure" || noCommit.Diagnostic != "no commit beyond base" {
		t.Fatalf("no commit = %+v", noCommit)
	}
	reviewer := DeriveOutcome(Evidence{
		Role: "reviewer", ContractStatus: "missing", ExitCode: 0, ExitKnown: true, TestsWritten: true,
	})
	if reviewer.Result != "" || reviewer.Stage != "report" || reviewer.Diagnostic != "report missing" {
		t.Fatalf("reviewer = %+v", reviewer)
	}
}

func TestRuntimeErrorDiagnosticCompatibility(t *testing.T) {
	multibyteLine := fmt.Sprintf(`{"type":"error","data":{"message":%q}}`, strings.Repeat("🌿", 301))
	multibyteWant := strings.Repeat("🌿", 300)
	cases := []struct {
		name        string
		lastLine    string
		wantRuntime bool
		wantDiag    string
	}{
		{
			name:        "empty error",
			lastLine:    `{"type":"error"}`,
			wantRuntime: true,
			wantDiag:    "runtime error — no cause emitted",
		},
		{
			name:        "nested error overrides outer name",
			lastLine:    `{"type":"error","name":"Outer","error":{"name":"Inner","data":{"message":"boom"}}}`,
			wantRuntime: true,
			wantDiag:    "Inner boom",
		},
		{
			name:        "flat error with controls and numeric status",
			lastLine:    `{"type":"error","name":"APIError","data":{"statusCode":402,"message":"bad\tkey\nnow"}}`,
			wantRuntime: true,
			wantDiag:    "APIError 402 bad key now",
		},
		{
			name:        "missing status",
			lastLine:    `{"type":"error","name":"APIError","data":{"message":"oops"}}`,
			wantRuntime: true,
			wantDiag:    "APIError oops",
		},
		{
			name:        "301 multibyte characters",
			lastLine:    multibyteLine,
			wantRuntime: true,
			wantDiag:    multibyteWant,
		},
		{
			name:     "invalid json",
			lastLine: `{not json`,
		},
		{
			name:     "text event",
			lastLine: `{"type":"text","part":{"text":"working"}}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			normal := DeriveOutcome(Evidence{
				Role: "builder", ReportResult: "success", HasReportResult: true, ContractStatus: "ok",
				StreamLastLine: tc.lastLine, ExitCode: 0, ExitKnown: true, TestsWritten: true,
			})
			ctx := &workerSignalContext{phase: "p1", role: "reviewer", kind: "diff", outcome: "no verdict"}
			payload := interruptedPayload(nil, ctx, "SIGTERM", tc.lastLine)
			if tc.wantRuntime {
				if normal.Result != "failure" || normal.Stage != "runtime" || normal.Diagnostic != tc.wantDiag {
					t.Fatalf("DeriveOutcome = %+v, want failure/runtime/%q", normal, tc.wantDiag)
				}
				if payload["stage"] != "runtime" || payload["diagnostic"] != tc.wantDiag {
					t.Fatalf("interruptedPayload = %+v, want runtime/%q", payload, tc.wantDiag)
				}
				if payload["summary"] != flatBound(tc.wantDiag, 200) {
					t.Fatalf("summary = %v, want %q", payload["summary"], flatBound(tc.wantDiag, 200))
				}
				return
			}
			if normal.Result != "success" || !normal.HasResult || normal.Stage != "" {
				t.Fatalf("DeriveOutcome = %+v, want normal success", normal)
			}
			if payload["stage"] != "worker" || payload["diagnostic"] != "worker interrupted by SIGTERM" {
				t.Fatalf("interruptedPayload = %+v, want worker signal fallback", payload)
			}
		})
	}
}

func TestCapPayloadBytesDropsSupplementaryKeys(t *testing.T) {
	payload := map[string]any{
		"summary":     "keep",
		"tail":        strings.Repeat("x", 20000),
		"tally":       "tally line",
		"log_context": []string{"chunk"},
	}
	capPayloadBytes(payload, 1024)
	if _, ok := payload["log_context"]; ok {
		t.Fatal("log_context survived")
	}
	if _, ok := payload["tally"]; ok {
		t.Fatal("tally survived")
	}
	if payload["summary"] != "keep" {
		t.Fatal("identity dropped")
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) > 1024 {
		t.Fatalf("serialized payload exceeded limit: %d > 1024", len(raw))
	}
}

func TestCapPayloadBytesTrimsMultiByteUnicodeTail(t *testing.T) {
	payload := map[string]any{
		"phase":           "wave3a-p3",
		"exit_code":       1,
		"contract_status": "missing",
		"report_path":     "/tmp/repo/.local/reports/aaaaaaaaaaaa.md",
		"summary":         "builder exited without a report",
		"head_sha":        strings.Repeat("a", 40),
		"result":          "failure",
		"reason":          "crash",
		"tail":            strings.Repeat("🚀", 4096),
		"log_context":     []string{"chunk-1", "chunk-2"},
		"tally":           "1 HIGH",
	}
	capPayloadBytes(payload, runFinishedPayloadMax)
	if _, ok := payload["log_context"]; ok {
		t.Fatal("log_context survived")
	}
	if _, ok := payload["tally"]; ok {
		t.Fatal("tally survived")
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) > runFinishedPayloadMax {
		t.Fatalf("serialized payload = %d bytes, want <= %d", len(raw), runFinishedPayloadMax)
	}
	if !utf8.Valid(raw) {
		t.Fatal("serialized payload is not valid UTF-8")
	}
	tail, ok := payload["tail"].(string)
	if !ok || tail == "" || !utf8.ValidString(tail) {
		t.Fatalf("trimmed tail invalid or unexpectedly empty: ok=%v len=%d", ok, len(tail))
	}
	if payload["summary"] != "builder exited without a report" {
		t.Fatalf("summary dropped: %v", payload["summary"])
	}

	// Extreme case: required fields leave no room for tail at all.
	tight := map[string]any{
		"summary": strings.Repeat("a", 100),
		"tail":    strings.Repeat("🚀", 50),
	}
	capPayloadBytes(tight, 120)
	if _, exists := tight["tail"]; exists {
		t.Fatalf("tail survived when no room remained: %v", tight["tail"])
	}
	tightRaw, err := json.Marshal(tight)
	if err != nil {
		t.Fatal(err)
	}
	if len(tightRaw) > 120 {
		t.Fatalf("tight payload = %d bytes, want <= 120", len(tightRaw))
	}
}

func TestLogDiagnosisProviderLimit(t *testing.T) {
	e, _, _ := testEnv(t)
	e.ReadSettings = func() (core.GeneralSettings, error) {
		return core.GeneralSettings{Integrations: core.Integrations{Classifier: true}}, nil
	}
	payload := map[string]any{}
	logDiagnosis(e, payload, "hello\ninsufficient_quota\n", 1, true, "missing")
	if payload["reason"] != "provider-limit" {
		t.Fatalf("reason = %v", payload["reason"])
	}
	if !strings.Contains(payload["tail"].(string), "insufficient_quota") {
		t.Fatalf("tail = %v", payload["tail"])
	}
	payload2 := map[string]any{}
	logDiagnosis(e, payload2, "plain crash\n", 1, true, "missing")
	if payload2["reason"] != "crash" {
		t.Fatalf("reason = %v", payload2["reason"])
	}
	e.JevChoice = func(window, base string) string { return "hung" }
	logDiagnosis(e, payload2, "plain crash\n", 1, true, "missing")
	if payload2["reason"] != "hung" {
		t.Fatalf("refined reason = %v", payload2["reason"])
	}
}
