package core

import (
	"regexp"
	"strconv"
)

// Shared workflow vocabulary, mirroring src/lib/workflow.ts. Everything in
// this file is pure data so internal/workflow and internal/db can both depend
// on it with zero DAG cycles.

var EventTypes = []string{
	"run-started", "run-finished", "question", "question-resolved",
	"attention-needed", "turn-stopped", "turn-started", "question-answered",
	"merge-approved", "gc-removed",
	"tool-used", "subagent-started", "subagent-stopped",
	"mission-status-updated", "mission-finished", "pr-opened",
	"builder-launched",
}

var Emitters = []string{
	"wrapper", "claude-pretool", "claude-posttool", "claude-notification",
	"claude-stop", "codex-stop", "codex-permission",
	"claude-userprompt", "codex-userprompt", "jaxos",
	"claude-toolused", "codex-toolused", "claude-subagentstart", "codex-subagentstart",
	"claude-subagentstop", "codex-subagentstop",
	"agy-pretool", "agy-posttool", "agy-stop", "agy-userprompt", "agy-toolused",
}

var Sources = []string{"deterministic", "behavioral"}

var Roles = []string{"builder", "reviewer", "lead", "adhoc"}

var Runtimes = []string{"opencode-grok", "opencode-deepseek", "opencode-builder", "codex", "claude", "agy"}

var ContractStatuses = []string{"ok", "missing", "invalid", "cancelled", "interrupted"}

var Stages = []string{"runtime", "verify", "build", "worker", "report"}

var CodexEmitters = []string{
	"codex-stop", "codex-permission", "codex-userprompt",
	"codex-toolused", "codex-subagentstart", "codex-subagentstop",
}

var AgyEmitters = []string{
	"agy-pretool", "agy-posttool", "agy-stop", "agy-userprompt", "agy-toolused",
}

func IsCodexEmitter(emitter string) bool { return containsString(CodexEmitters, emitter) }
func IsAgyEmitter(emitter string) bool   { return containsString(AgyEmitters, emitter) }

var RunKinds = []string{"spec", "plan", "diff", "build", "merge"}
var Callers = []string{"claude", "codex", "agy", "jaxos"}
var Verdicts = []string{"approve", "approve-with-changes", "reject"}
var Results = []string{"success", "failure", "blocked"}

var ChildLogReasons = []string{
	"provider-limit", "crash", "no-report", "unknown", "hung", "test-failure", "contract-violation",
}

var Deliveries = []string{"pending", "delivered", "local", "suppressed"}

var SourceByEmitter = map[string]string{
	"wrapper":              "deterministic",
	"claude-pretool":       "deterministic",
	"claude-posttool":      "deterministic",
	"claude-notification":  "behavioral",
	"claude-stop":          "deterministic",
	"codex-stop":           "deterministic",
	"codex-permission":     "deterministic",
	"claude-userprompt":    "deterministic",
	"codex-userprompt":     "deterministic",
	"jaxos":                "deterministic",
	"claude-toolused":      "deterministic",
	"codex-toolused":       "deterministic",
	"claude-subagentstart": "deterministic",
	"codex-subagentstart":  "deterministic",
	"claude-subagentstop":  "deterministic",
	"codex-subagentstop":   "deterministic",
	"agy-pretool":          "deterministic",
	"agy-posttool":         "deterministic",
	"agy-stop":             "deterministic",
	"agy-userprompt":       "deterministic",
	"agy-toolused":         "deterministic",
}

// MatrixRow is one EVENT_MATRIX row.
type MatrixRow struct {
	Emitters                  []string
	Roles                     []string
	RunScoped                 bool
	Policy                    string
	SuppressWhileQuestionOpen bool
}

var EventMatrix = map[string]MatrixRow{
	"run-started":            {Emitters: []string{"wrapper"}, Roles: []string{"builder", "reviewer"}, RunScoped: true, Policy: "local"},
	"run-finished":           {Emitters: []string{"wrapper"}, Roles: []string{"builder", "reviewer"}, RunScoped: true, Policy: "forward"},
	"question":               {Emitters: []string{"claude-pretool", "agy-pretool"}, Roles: []string{"lead", "adhoc"}, Policy: "forward"},
	"question-resolved":      {Emitters: []string{"claude-posttool", "agy-posttool"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"attention-needed":       {Emitters: []string{"claude-notification", "codex-permission", "jaxos"}, Roles: []string{"lead", "adhoc"}, Policy: "forward", SuppressWhileQuestionOpen: true},
	"turn-stopped":           {Emitters: []string{"claude-stop", "codex-stop", "agy-stop"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"turn-started":           {Emitters: []string{"claude-userprompt", "codex-userprompt", "agy-userprompt"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"question-answered":      {Emitters: []string{"jaxos"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"merge-approved":         {Emitters: []string{"wrapper"}, Roles: []string{"lead"}, Policy: "forward"},
	"mission-status-updated": {Emitters: []string{"wrapper"}, Roles: []string{"lead"}, Policy: "forward"},
	"mission-finished":       {Emitters: []string{"wrapper"}, Roles: []string{"lead"}, Policy: "forward"},
	"pr-opened":              {Emitters: []string{"wrapper"}, Roles: []string{"lead"}, Policy: "forward"},
	"gc-removed":             {Emitters: []string{"wrapper"}, Roles: []string{"lead"}, Policy: "local"},
	"tool-used":              {Emitters: []string{"claude-toolused", "codex-toolused", "agy-toolused"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"subagent-started":       {Emitters: []string{"claude-subagentstart", "codex-subagentstart"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"subagent-stopped":       {Emitters: []string{"claude-subagentstop", "codex-subagentstop"}, Roles: []string{"lead", "adhoc"}, Policy: "local"},
	"builder-launched":       {Emitters: []string{"wrapper"}, Roles: []string{"builder"}, RunScoped: true, Policy: "local"},
}

// Workflow input caps, mirroring LIMITS in src/lib/workflow.ts.
const (
	WorkflowRequestBytes          = 64 * 1024
	WorkflowPayloadBytes          = 16 * 1024
	WorkflowLimitProject          = 64
	WorkflowLimitRunID            = 64
	WorkflowLimitPhase            = 64
	WorkflowLimitReportPath       = 512
	WorkflowLimitSummary          = 200
	WorkflowLimitToolUseID        = 128
	WorkflowLimitQuestions        = 10
	WorkflowLimitQuestionText     = 2000
	WorkflowLimitHeader           = 64
	WorkflowLimitOptions          = 10
	WorkflowLimitOptionLabel      = 200
	WorkflowLimitOptionDesc       = 1000
	WorkflowLimitReason           = 300
	WorkflowLimitAttentionExcerpt = 2000
	WorkflowLimitCapsuleExcerpt   = 200
	WorkflowLimitMessageTail      = 2000
	WorkflowLimitHarnessSession   = 128
	WorkflowLimitError            = 500
	WorkflowLimitTmuxTarget       = 128
	WorkflowLimitPane             = 12
	WorkflowLimitPollMax          = 100
	WorkflowLimitAckMax           = 100
	WorkflowLimitAnswerValue      = 2000
	WorkflowLimitAnswerReply      = 20500
	WorkflowLimitFreeformReply    = 2000
	WorkflowLimitTarget           = 512
	WorkflowLimitCallerSession    = 128
	WorkflowLimitCallerPane       = 128
	WorkflowLimitModel            = 384
	WorkflowLimitEffort           = 64
	WorkflowLimitVerify           = 500
	WorkflowLimitBuild            = 500
	WorkflowLimitSession          = 80
	WorkflowLimitRepo             = 200
	WorkflowLimitChildTail        = 4096
	WorkflowLimitLogChunk         = 500
	WorkflowLimitLogMax           = 6
	WorkflowLimitTally            = 300
	WorkflowLimitTool             = 64
	WorkflowLimitAgentID          = 128
	WorkflowLimitAgentType        = 64
	WorkflowLimitChecks           = 2000
	WorkflowLimitFocus            = 2000
	WorkflowLimitWhitelist        = 4096
	WorkflowLimitPRURL            = 300
	WorkflowFindingsCountMax      = 999
)

var (
	RunIDRe        = regexp.MustCompile(`^[0-9a-f]{12}$`)
	UUIDRe         = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
	PaneRe         = regexp.MustCompile(`^%[0-9]{1,10}$`)
	IncarnationRe  = regexp.MustCompile(`^[0-9]{1,10}:[0-9]{1,20}$`)
	ControlCharsRe = regexp.MustCompile(`[\x00-\x09\x0b\x0c\x0e-\x1f\x7f]`)
)

func PaneKey(pane, incarnation string) string { return pane + ":" + incarnation }

// IngressEvent is one validated event on its way into the DB.
type IngressEvent struct {
	RunID           *string
	Project         string
	Role            string
	Type            string
	Source          string
	Emitter         string
	Payload         map[string]any
	Pane            *string
	TmuxIncarnation *string
	HarnessSession  *string
}

// WorkflowEventRow is a stored workflow_events row with a parsed payload.
type WorkflowEventRow struct {
	ID              int64
	Ts              string
	RunID           *string
	Project         string
	Role            string
	Type            string
	Source          string
	Emitter         string
	Payload         map[string]any
	Delivery        string
	ForwardedAt     *string
	Pane            *string
	TmuxIncarnation *string
	HarnessSession  *string
}

type WorkflowSessionInput struct {
	Project         string `json:"project"`
	Session         string `json:"session"`
	Pane            string `json:"pane"`
	Role            string `json:"role"`
	TmuxIncarnation string `json:"tmux_incarnation"`
}

type AnswerRequest struct {
	QuestionEventID int64
	Reply           string
}

type QuestionShape struct {
	MultiSelect bool
	OptionCount int
}

type QuestionAnswer struct {
	QuestionNumber int
	Kind           string
	Value          string
	Values         []int
}

type CodexThread struct {
	ThreadID             string
	Cwd                  string
	Owner                *string
	Source               string
	Status               string
	ActiveFlags          []string
	CanAcceptDirectInput bool
}

type CodexSnapshot struct {
	Ok              bool
	Ts              string
	Threads         []CodexThread
	Truncated       bool
	LoadedThreadIDs []string
	Error           string
}

// ParseIndexedReply parses the "1: 2" / "2: 1,3" answer grammar against the
// question shapes recorded on the question event.
func ParseIndexedReply(reply string, shapes []QuestionShape) ([]QuestionAnswer, error) {
	lines := make([]string, 0)
	for _, line := range splitReplyLines(reply) {
		if line != "" {
			lines = append(lines, line)
		}
	}
	if len(lines) != len(shapes) {
		return nil, errReplyIncomplete
	}
	byNumber := make(map[int]QuestionAnswer, len(lines))
	for _, line := range lines {
		m := indexedLineRe.FindStringSubmatch(line)
		if m == nil {
			return nil, errReplyMalformed
		}
		number, err := strconv.Atoi(m[1])
		if err != nil {
			return nil, errReplyMalformed
		}
		value := TrimJSWhitespace(m[2])
		if value == "" {
			return nil, errReplyMalformed
		}
		if _, dup := byNumber[number]; dup {
			return nil, errReplyMalformed
		}
		if number < 1 || number > len(shapes) {
			return nil, errReplyMalformed
		}
		shape := shapes[number-1]
		if optionsRe.MatchString(value) {
			parts := optionsSplitRe.Split(value, -1)
			values := make([]int, 0, len(parts))
			seen := make(map[int]struct{}, len(parts))
			for _, part := range parts {
				n, err := strconv.Atoi(part)
				if err != nil || n < 1 || n > shape.OptionCount {
					return nil, errReplyMalformed
				}
				if _, dup := seen[n]; dup {
					return nil, errReplyMalformed
				}
				seen[n] = struct{}{}
				values = append(values, n)
			}
			if shape.MultiSelect {
				if len(values) < 1 {
					return nil, errReplyMalformed
				}
			} else if len(values) != 1 {
				return nil, errReplyMalformed
			}
			sortInts(values)
			byNumber[number] = QuestionAnswer{QuestionNumber: number, Kind: "options", Values: values}
		} else {
			if UTF16Len(value) > WorkflowLimitAnswerValue {
				return nil, errReplyMalformed
			}
			byNumber[number] = QuestionAnswer{QuestionNumber: number, Kind: "text", Value: value}
		}
	}
	for i := 1; i <= len(shapes); i++ {
		if _, ok := byNumber[i]; !ok {
			return nil, errReplyIncomplete
		}
	}
	answers := make([]QuestionAnswer, 0, len(byNumber))
	for i := 1; i <= len(shapes); i++ {
		answers = append(answers, byNumber[i])
	}
	return answers, nil
}

var (
	indexedLineRe      = regexp.MustCompile(`^[Qq]?([1-9]|10):[ \t]*(.+)$`)
	optionsRe          = regexp.MustCompile(`^[0-9]+(?:[ \t]*,[ \t]*[0-9]+)*$`)
	optionsSplitRe     = regexp.MustCompile(`[ \t]*,[ \t]*`)
	errReplyIncomplete = &parseReplyError{msg: "reply incomplete"}
	errReplyMalformed  = &parseReplyError{msg: "reply malformed"}
)

type parseReplyError struct{ msg string }

func (e *parseReplyError) Error() string { return e.msg }

var replyLineSplitRe = regexp.MustCompile(`\r\n|\r|\n`)

func splitReplyLines(reply string) []string {
	return replyLineSplitRe.Split(reply, -1)
}

func sortInts(values []int) {
	for i := 1; i < len(values); i++ {
		for j := i; j > 0 && values[j] < values[j-1]; j-- {
			values[j], values[j-1] = values[j-1], values[j]
		}
	}
}

func containsString(values []string, want string) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}
