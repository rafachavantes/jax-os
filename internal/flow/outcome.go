package flow

import (
	"fmt"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

// VerifyFrame carries one verify/build command and its captured result.
type VerifyFrame struct {
	Command string
	Result  RunResult
}

// Evidence is the input to the outcome decision table.
type Evidence struct {
	Role            string
	ReportResult    string
	HasReportResult bool
	ReportSummary   string
	ContractStatus  string
	StreamLastLine  string
	ExitCode        int
	ExitKnown       bool
	Signal          string
	VerifyFrames    []VerifyFrame
	TestsWritten    bool
	IsDescendant    bool
	LastStreamText  string
	HasLastText     bool
}

// Outcome is the derived decision; an empty Stage means "omit stage/diagnostic".
type Outcome struct {
	Result     string // builder result; empty for reviewer rows
	HasResult  bool
	Stage      string
	Diagnostic string
}

func runtimeExitSignalDiagnostic(exitCode int, exitKnown bool, signalName, lastText string) string {
	head := fmt.Sprintf("exit %d", exitCode)
	if !exitKnown {
		head = "exit 1"
	}
	if signalName != "" {
		head = "signal " + signalName
	}
	firstLine := ""
	if lastText != "" {
		firstLine = strings.TrimSpace(strings.SplitN(lastText, "\n", 2)[0])
	}
	body := head + " — no cause emitted"
	if firstLine != "" {
		body = head + " — " + firstLine
	}
	return flatBound(flattenDiagnostic(body), 300)
}

func verifyCommandDiagnostic(command string, result RunResult) string {
	output := result.Stdout + result.Stderr
	lastLine := ""
	lines := strings.Split(output, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.TrimSpace(lines[i]) != "" {
			lastLine = lines[i]
			break
		}
	}
	text := fmt.Sprintf("%s exit %d: %s", core.RedactSecrets(command), result.Code, core.RedactSecrets(strings.TrimSpace(lastLine)))
	return flatBound(flattenDiagnostic(text), 300)
}

func runtimeRow(evidence Evidence) (stage, diagnostic string, ok bool) {
	if message, ok := workflow.RuntimeErrorDiagnostic(evidence.StreamLastLine); ok {
		return "runtime", message, true
	}
	if evidence.Signal != "" || (evidence.ExitKnown && evidence.ExitCode != 0) {
		return "runtime", runtimeExitSignalDiagnostic(evidence.ExitCode, evidence.ExitKnown, evidence.Signal, evidence.LastStreamText), true
	}
	return "", "", false
}

func verifyBuildRow(evidence Evidence) (stage, diagnostic string, ok bool) {
	var buildFrame, verifyFrame *VerifyFrame
	if len(evidence.VerifyFrames) > 1 {
		buildFrame = &evidence.VerifyFrames[1]
	}
	if len(evidence.VerifyFrames) > 0 {
		verifyFrame = &evidence.VerifyFrames[0]
	}
	if buildFrame != nil && buildFrame.Result.Code != 0 {
		return "build", verifyCommandDiagnostic(buildFrame.Command, buildFrame.Result), true
	}
	verifyRed := verifyFrame != nil && verifyFrame.Result.Code != 0
	if verifyRed || !evidence.TestsWritten {
		if verifyFrame != nil && verifyRed {
			return "verify", verifyCommandDiagnostic(verifyFrame.Command, verifyFrame.Result), true
		}
		return "verify", "verify evidence file failed to write", true
	}
	return "", "", false
}

// DeriveOutcome runs the normal-completion decision table (never the signal path).
func DeriveOutcome(evidence Evidence) Outcome {
	reportResult := evidence.ReportResult
	hasReportResult := evidence.HasReportResult
	if evidence.Role == "builder" && hasReportResult &&
		reportResult != "blocked" && reportResult != "failure" && reportResult != "success" {
		reportResult, hasReportResult = "", false
	}
	if evidence.Role == "builder" && hasReportResult {
		if reportResult == "blocked" || reportResult == "failure" {
			diagnostic := evidence.ReportSummary
			if diagnostic == "" {
				diagnostic = reportResult + " — no summary"
			}
			return Outcome{Result: reportResult, HasResult: true, Stage: "report", Diagnostic: diagnostic}
		}
		if stage, diagnostic, ok := runtimeRow(evidence); ok {
			return Outcome{Result: "failure", HasResult: true, Stage: stage, Diagnostic: diagnostic}
		}
		if stage, diagnostic, ok := verifyBuildRow(evidence); ok {
			return Outcome{Result: "failure", HasResult: true, Stage: stage, Diagnostic: diagnostic}
		}
		return Outcome{Result: "success", HasResult: true}
	}
	if evidence.Role == "builder" {
		if stage, diagnostic, ok := runtimeRow(evidence); ok {
			return Outcome{Result: "failure", HasResult: true, Stage: stage, Diagnostic: diagnostic}
		}
		if stage, diagnostic, ok := verifyBuildRow(evidence); ok {
			return Outcome{Result: "failure", HasResult: true, Stage: stage, Diagnostic: diagnostic}
		}
		if evidence.IsDescendant {
			return Outcome{Result: "success", HasResult: true, Stage: "report", Diagnostic: reportStageDiagnostic(evidence.ContractStatus)}
		}
		return Outcome{Result: "failure", HasResult: true, Stage: "report", Diagnostic: "no commit beyond base"}
	}
	if stage, diagnostic, ok := runtimeRow(evidence); ok {
		return Outcome{Stage: stage, Diagnostic: diagnostic}
	}
	return Outcome{Stage: "report", Diagnostic: reportStageDiagnostic(evidence.ContractStatus)}
}

func reportStageDiagnostic(contractStatus string) string {
	if contractStatus == "missing" {
		return "report missing"
	}
	return "report invalid"
}
