package flow

import (
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	findingsCountMax  = 999
	reportSummaryMax  = 300
	reportFinalizeCap = 4 << 20
)

var builderReportKeys = map[string]bool{
	"run_id": true, "project": true, "role": true, "phase": true, "result": true, "summary": true,
}

var reviewerReportKeys = map[string]bool{
	"run_id": true, "project": true, "role": true, "phase": true, "verdict": true, "summary": true,
}

var builderResults = map[string]bool{"success": true, "failure": true, "blocked": true}

var reviewerVerdicts = map[string]bool{"approve": true, "approve-with-changes": true, "reject": true}

var looseMarkupRe = regexp.MustCompile(`^(?:[-+*]\s+|\d+[.)]\s+|#{1,6}\s+)*`)

// ReportValidation is the outcome of the shared two-stage report validator.
type ReportValidation struct {
	Status  string // ok | missing | invalid
	Summary string
	Outcome string // the found result/verdict label, "" when none
}

type frontmatterCandidate struct {
	fields map[string]string
}

func frontmatterCandidates(text string, expected map[string]bool) []frontmatterCandidate {
	lines := strings.Split(text, "\n")
	var dashIndices []int
	for i, line := range lines {
		if line == "---" {
			dashIndices = append(dashIndices, i)
		}
	}
	var out []frontmatterCandidate
	for i := 0; i+1 < len(dashIndices); i++ {
		openIdx, closeIdx := dashIndices[i], dashIndices[i+1]
		fields := map[string]string{}
		valid := true
		for _, line := range lines[openIdx+1 : closeIdx] {
			if line == "" {
				continue
			}
			idx := strings.Index(line, ": ")
			if idx < 0 {
				valid = false
				break
			}
			key, value := line[:idx], line[idx+2:]
			if _, dup := fields[key]; dup {
				valid = false
				break
			}
			fields[key] = value
		}
		if !valid || len(fields) != len(expected) {
			continue
		}
		matches := true
		for key := range fields {
			if !expected[key] {
				matches = false
				break
			}
		}
		if matches {
			out = append(out, frontmatterCandidate{fields: fields})
		}
	}
	return out
}

func iterScannableLines(text string) []string {
	var out []string
	fence := ""
	for _, line := range strings.Split(text, "\n") {
		stripped := strings.TrimSpace(line)
		if fence == "" && (strings.HasPrefix(stripped, "```") || strings.HasPrefix(stripped, "~~~")) {
			if len(stripped) >= 3 {
				fence = stripped[:3]
			}
			continue
		}
		if fence != "" {
			if strings.HasPrefix(stripped, fence) {
				fence = ""
			}
			continue
		}
		if strings.HasPrefix(stripped, ">") {
			continue
		}
		out = append(out, line)
	}
	return out
}

// splitLooseLabel mirrors _split_loose_label: first ":" splits label from value.
func splitLooseLabel(line string) (string, string) {
	idx := strings.IndexByte(line, ':')
	if idx < 0 {
		return "", ""
	}
	left := line[:idx]
	right := line[idx+1:]
	leftStripped := strings.TrimSpace(left)
	value := right
	openingLen := 0
	for openingLen < len(leftStripped) && leftStripped[openingLen] == '*' {
		openingLen++
	}
	if openingLen > 0 && !strings.Contains(leftStripped[openingLen:], "*") {
		rightTrimmed := strings.TrimLeft(right, " \t")
		leadingWS := right[:len(right)-len(rightTrimmed)]
		closingLen := 0
		for closingLen < len(rightTrimmed) && rightTrimmed[closingLen] == '*' {
			closingLen++
		}
		if closingLen == openingLen {
			value = leadingWS + rightTrimmed[closingLen:]
		}
	}
	leftClean := looseMarkupRe.ReplaceAllString(leftStripped, "")
	var letters strings.Builder
	for _, r := range leftClean {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') {
			letters.WriteRune(r)
		}
	}
	label := strings.ToLower(letters.String())
	if label != "result" && label != "verdict" && label != "summary" {
		return "", ""
	}
	return label, strings.TrimSpace(value)
}

func stageTwoScan(text, role string) (outcome string, hasOutcome bool, summary string, summaryFound bool) {
	ownKey := "result"
	if role != "builder" {
		ownKey = "verdict"
	}
	for _, line := range iterScannableLines(text) {
		label, value := splitLooseLabel(strings.TrimSpace(line))
		if label == ownKey && !hasOutcome {
			outcome, hasOutcome = value, true
		}
		if label == "summary" && !summaryFound {
			summaryFound = true
			summary = value
		}
	}
	return
}

func summaryFallbackLine(text string) string {
	for _, line := range iterScannableLines(text) {
		candidate := strings.TrimSpace(line)
		if candidate == "" || strings.HasPrefix(candidate, "#") {
			continue
		}
		if label, _ := splitLooseLabel(candidate); label != "" {
			continue
		}
		return candidate
	}
	return ""
}

func validSummary(summary string) bool {
	if summary == "" || utf8.RuneCountInString(summary) > reportSummaryMax {
		return false
	}
	for _, r := range summary {
		if r < 32 {
			return false
		}
	}
	return true
}

func stageTwoValidate(text, role string) ReportValidation {
	enum := builderResults
	if role != "builder" {
		enum = reviewerVerdicts
	}
	outcome, hasOutcome, summary, summaryFound := stageTwoScan(text, role)
	status := "invalid"
	if hasOutcome && enum[outcome] {
		status = "ok"
	}
	if summaryFound {
		if validSummary(summary) {
			return ReportValidation{Status: status, Summary: summary, Outcome: outcome}
		}
		return ReportValidation{Status: "invalid", Summary: "Report invalid", Outcome: outcome}
	}
	fallback := summaryFallbackLine(text)
	resolved := "no summary in report"
	if fallback != "" {
		resolved = bound(fallback, reportSummaryMax)
	}
	return ReportValidation{Status: "invalid", Summary: resolved, Outcome: outcome}
}

// ValidateReport runs the strict frontmatter parse then the loose whole-text scan.
func ValidateReport(text, runID, project, role, phase string) ReportValidation {
	expected := builderReportKeys
	resultKey := "result"
	enum := builderResults
	if role != "builder" {
		expected = reviewerReportKeys
		resultKey = "verdict"
		enum = reviewerVerdicts
	}
	candidates := frontmatterCandidates(text, expected)
	if len(candidates) == 1 {
		fields := candidates[0].fields
		summary := fields["summary"]
		if fields["run_id"] == runID && fields["project"] == project &&
			fields["role"] == role && fields["phase"] == phase &&
			enum[fields[resultKey]] && validSummary(summary) {
			return ReportValidation{Status: "ok", Summary: summary, Outcome: fields[resultKey]}
		}
	}
	return stageTwoValidate(text, role)
}

var findingLineRe = regexp.MustCompile(`^F\d+[.\-— ]+(HIGH|MEDIUM|LOW)\b`)

var summaryCountRe = regexp.MustCompile(`(\d+)\s+(HIGH|MEDIUM|LOW)\b`)

// CountFindings counts per-severity findings, or nil when neither grammar matches.
func CountFindings(text, summary string) map[string]int {
	counts := map[string]int{"high": 0, "medium": 0, "low": 0}
	found := false
	for _, line := range strings.Split(text, "\n") {
		m := findingLineRe.FindStringSubmatch(strings.TrimSpace(line))
		if m != nil {
			found = true
			counts[strings.ToLower(m[1])]++
		}
	}
	if !found {
		matches := summaryCountRe.FindAllStringSubmatch(summary, -1)
		if len(matches) == 0 {
			return nil
		}
		counts = map[string]int{"high": 0, "medium": 0, "low": 0}
		for _, match := range matches {
			var n int
			_, _ = fmt.Sscanf(match[1], "%d", &n)
			counts[strings.ToLower(match[2])] += n
		}
	}
	for _, value := range counts {
		if value > findingsCountMax {
			return nil
		}
	}
	return counts
}

var findingIDRe = regexp.MustCompile(`^(F\d+)[.\-— ]+(?:HIGH|MEDIUM|LOW)\b`)

// ExtractFindings maps each F<n> finding to its full body (through the next finding).
func ExtractFindings(text string) map[string]string {
	lines := strings.Split(text, "\n")
	type start struct {
		index int
		id    string
	}
	var starts []start
	for i, line := range lines {
		if m := findingIDRe.FindStringSubmatch(strings.TrimSpace(line)); m != nil {
			starts = append(starts, start{i, m[1]})
		}
	}
	findings := map[string]string{}
	for i, s := range starts {
		end := len(lines)
		if i+1 < len(starts) {
			end = starts[i+1].index
		}
		findings[s.id] = strings.TrimSpace(strings.Join(lines[s.index:end], "\n"))
	}
	return findings
}

// ParseTestsFrames returns one exit code per expected command, or a parse-failure reason.
func ParseTestsFrames(text string, expectedCommands []string) ([]int, string) {
	if len(expectedCommands) == 0 {
		return nil, "no-commands"
	}
	lines := strings.Split(text, "\n")
	opening := make([]string, len(expectedCommands))
	for i, cmd := range expectedCommands {
		opening[i] = "COMMAND: " + cmd
	}
	var starts []int
	for i, line := range lines {
		if line == opening[0] {
			starts = append(starts, i)
			break
		}
	}
	if len(starts) == 0 {
		return nil, "frame-1-missing"
	}
	for _, line := range lines[:starts[0]] {
		if strings.TrimSpace(line) != "" {
			return nil, "leading-content"
		}
	}
	for k := 1; k < len(expectedCommands); k++ {
		found := false
		for i := starts[len(starts)-1] + 1; i < len(lines); i++ {
			if lines[i] == opening[k] {
				starts = append(starts, i)
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Sprintf("frame-%d-missing", k+1)
		}
	}
	starts = append(starts, len(lines))
	frames := make([]int, 0, len(expectedCommands))
	for k := range expectedCommands {
		content := lines[starts[k]+1 : starts[k+1]]
		exitCode := -1
		found := false
		for _, line := range content {
			if strings.HasPrefix(line, "EXIT: ") {
				var parsed int
				if _, err := fmt.Sscanf(line[len("EXIT: "):], "%d", &parsed); err == nil {
					exitCode, found = parsed, true
				}
			}
		}
		if !found {
			return nil, fmt.Sprintf("frame-%d-no-exit", k+1)
		}
		frames = append(frames, exitCode)
	}
	return frames, ""
}
