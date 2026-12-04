package workflow

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
)

// Ingress validation for POST /api/workflow/events — the event matrix as
// code. Pure: body in, normalized event or a reason out. Every check is a hard
// reject (no trimming, no defaults beyond run_id=null / payload={}).

var (
	tokenRe        = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
	toolUseIDRe    = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
	tmuxTargetRe   = regexp.MustCompile(`^[\x21-\x7e]+$`)
	projectLabelRe = regexp.MustCompile(`^[\x20-\x7e]{1,64}$`)
	sha40Re        = regexp.MustCompile(`^[0-9a-f]{40}$`)
	githubPRURLRe  = regexp.MustCompile(`^https://github\.com/[\w.-]+/[\w.-]+/pull/[1-9][0-9]*$`)
	mergeRefRe     = regexp.MustCompile(`^[A-Za-z0-9._/-]+$`)
	mergeHeadShaRe = regexp.MustCompile(`^[0-9a-f]{7,40}$`)
	noControlRe    = regexp.MustCompile(`^[^\x00-\x1f\x7f]+$`)
	controlAnyRe   = regexp.MustCompile(`[\x00-\x1f]`)
)

type invalidError struct{ msg string }

func (e *invalidError) Error() string { return e.msg }

func fail(format string, args ...any) {
	panic(&invalidError{msg: fmt.Sprintf(format, args...)})
}

func oneOf(value any, list []string) (string, bool) {
	s, ok := value.(string)
	if !ok {
		return "", false
	}
	for _, item := range list {
		if item == s {
			return s, true
		}
	}
	return "", false
}

func onlyKeys(obj map[string]any, allowed ...string) {
	for k := range obj {
		found := false
		for _, a := range allowed {
			if k == a {
				found = true
				break
			}
		}
		if !found {
			fail("unknown key %s", k)
		}
	}
}

func optStr(obj map[string]any, key string, max int, pattern *regexp.Regexp) *string {
	raw, present := obj[key]
	if !present {
		return nil
	}
	if raw == nil {
		fail("%s must not be null", key)
	}
	s, ok := raw.(string)
	if !ok || s == "" {
		fail("%s must be a non-empty string", key)
	}
	if core.UTF16Len(s) > max {
		fail("%s exceeds %d chars", key, max)
	}
	if pattern != nil && !pattern.MatchString(s) {
		fail("%s malformed", key)
	}
	return &s
}

func reqStr(obj map[string]any, key string, max int, pattern *regexp.Regexp) string {
	s := optStr(obj, key, max, pattern)
	if s == nil {
		fail("%s required", key)
	}
	return *s
}

func numberValue(raw any) (float64, bool) {
	switch n := raw.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	}
	return 0, false
}

func posInt(obj map[string]any, key string) int64 {
	v, ok := numberValue(obj[key])
	if !ok || math.Trunc(v) != v || v <= 0 || v > 9007199254740991 {
		fail("%s must be a positive integer", key)
	}
	return int64(v)
}

func nonNegInt(obj map[string]any, key string) int64 {
	v, ok := numberValue(obj[key])
	if !ok || math.Trunc(v) != v || v < 0 || v > 9007199254740991 {
		fail("%s must be a non-negative integer", key)
	}
	return int64(v)
}

func isObj(v any) (map[string]any, bool) {
	m, ok := v.(map[string]any)
	return m, ok
}

func payloadBytes(payload map[string]any) (int, bool) {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return 0, false
	}
	encoded := strings.TrimSuffix(b.String(), "\n")
	return len(encoded), true
}

func runeLen(s string) int { return len([]rune(s)) }

// ParseIngress validates one raw JSON object.
func ParseIngress(raw map[string]any) (event core.IngressEvent, err error) {
	defer func() {
		if r := recover(); r != nil {
			if inv, ok := r.(*invalidError); ok {
				err = errors.New(inv.msg)
				return
			}
			err = errors.New("input rejected")
		}
	}()
	if raw == nil {
		fail("body must be a JSON object")
	}
	onlyKeys(raw, "project", "run_id", "role", "type", "source", "emitter", "payload", "pane", "tmux_incarnation", "harness_session")
	eventType, ok := oneOf(raw["type"], core.EventTypes)
	if !ok {
		fail("type not allowed")
	}
	rule := core.EventMatrix[eventType]
	emitter, ok := oneOf(raw["emitter"], core.Emitters)
	if !ok {
		fail("emitter not allowed")
	}
	if !contains(rule.Emitters, emitter) {
		fail("emitter %s cannot emit %s", emitter, eventType)
	}
	source, ok := oneOf(raw["source"], core.Sources)
	if !ok {
		fail("source not allowed")
	}
	if eventType != "turn-stopped" && source != core.SourceByEmitter[emitter] {
		fail("source must be %s for emitter %s", core.SourceByEmitter[emitter], emitter)
	}
	role, ok := oneOf(raw["role"], core.Roles)
	if !ok {
		fail("role not allowed")
	}
	if !contains(rule.Roles, role) {
		fail("role %s not allowed for %s", role, eventType)
	}
	project := reqStr(raw, "project", core.WorkflowLimitProject, projectLabelRe)
	runID := optStr(raw, "run_id", core.WorkflowLimitRunID, tokenRe)
	if rule.RunScoped && runID == nil {
		fail("run_id required")
	}
	if !rule.RunScoped && runID != nil {
		fail("run_id only for run events")
	}
	harnessSession := optStr(raw, "harness_session", core.WorkflowLimitHarnessSession, nil)

	paneRaw, panePresent := raw["pane"]
	var pane *string
	if role == "lead" || role == "adhoc" {
		switch {
		case emitter == "jaxos" || emitter == "wrapper":
			if panePresent {
				if s, ok := paneRaw.(string); ok && core.PaneRe.MatchString(s) {
					pane = &s
				} else {
					fail("pane malformed")
				}
			}
		case core.IsCodexEmitter(emitter):
			if panePresent {
				if s, ok := paneRaw.(string); ok && core.PaneRe.MatchString(s) {
					pane = &s
				} else {
					fail("pane malformed")
				}
			}
			if harnessSession == nil || !core.UUIDRe.MatchString(*harnessSession) {
				fail("codex event requires a canonical session uuid")
			}
		case core.IsAgyEmitter(emitter):
			s, ok := paneRaw.(string)
			if !ok || !core.PaneRe.MatchString(s) {
				fail("pane required")
			}
			pane = &s
			if harnessSession == nil || !core.UUIDRe.MatchString(*harnessSession) {
				fail("agy event requires a canonical session uuid")
			}
		default:
			s, ok := paneRaw.(string)
			if !ok || !core.PaneRe.MatchString(s) {
				fail("pane required")
			}
			pane = &s
		}
	} else if panePresent {
		fail("pane only for role lead or adhoc")
	}

	incarnationRaw, incarnationPresent := raw["tmux_incarnation"]
	var incarnation *string
	if incarnationPresent {
		if pane == nil {
			fail("tmux_incarnation only permitted alongside pane")
		}
		s, ok := incarnationRaw.(string)
		if !ok || !core.IncarnationRe.MatchString(s) {
			fail("tmux_incarnation malformed")
		}
		incarnation = &s
	}

	payload := map[string]any{}
	if rawPayload, present := raw["payload"]; present && rawPayload != nil {
		m, ok := isObj(rawPayload)
		if !ok {
			fail("payload must be an object")
		}
		payload = m
	}
	encodedLen, ok := payloadBytes(payload)
	if !ok {
		fail("payload not serializable")
	}
	if encodedLen > core.WorkflowPayloadBytes {
		fail("payload exceeds %d bytes", core.WorkflowPayloadBytes)
	}
	validatePayload(eventType, role, source, payload)
	return core.IngressEvent{
		RunID:           runID,
		Project:         project,
		Role:            role,
		Type:            eventType,
		Source:          source,
		Emitter:         emitter,
		Payload:         payload,
		Pane:            pane,
		TmuxIncarnation: incarnation,
		HarnessSession:  harnessSession,
	}, nil
}

// ParseSessionBody validates POST /api/workflow/sessions.
func ParseSessionBody(raw map[string]any) (sess core.WorkflowSessionInput, err error) {
	defer func() {
		if r := recover(); r != nil {
			if inv, ok := r.(*invalidError); ok {
				err = errors.New(inv.msg)
				return
			}
			err = errors.New("input rejected")
		}
	}()
	if raw == nil {
		fail("body must be a JSON object")
	}
	onlyKeys(raw, "project", "session", "pane", "role", "tmux_incarnation")
	project := reqStr(raw, "project", core.WorkflowLimitProject, projectLabelRe)
	session := reqStr(raw, "session", core.WorkflowLimitTmuxTarget, tmuxTargetRe)
	pane := reqStr(raw, "pane", core.WorkflowLimitPane, core.PaneRe)
	role, ok := oneOf(raw["role"], []string{"lead", "adhoc"})
	if !ok {
		fail("role not allowed")
	}
	incarnation := reqStr(raw, "tmux_incarnation", 32, core.IncarnationRe)
	return core.WorkflowSessionInput{Project: project, Session: session, Pane: pane, Role: role, TmuxIncarnation: incarnation}, nil
}

// ParseAnswerBody validates POST /api/workflow/answer.
func ParseAnswerBody(raw map[string]any) (answer core.AnswerRequest, err error) {
	defer func() {
		if r := recover(); r != nil {
			if inv, ok := r.(*invalidError); ok {
				err = errors.New(inv.msg)
				return
			}
			err = errors.New("input rejected")
		}
	}()
	if raw == nil {
		fail("body must be a JSON object")
	}
	onlyKeys(raw, "question_event_id", "event_id", "reply")
	qRaw, hasQ := raw["question_event_id"]
	eRaw, hasE := raw["event_id"]
	if !hasQ && !hasE {
		fail("event id must be a positive integer")
	}
	if hasQ && hasE {
		qn, qok := numberValue(qRaw)
		en, eok := numberValue(eRaw)
		if !qok || !eok || qn != en {
			fail("event_id and question_event_id disagree")
		}
	}
	idRaw := qRaw
	if hasE {
		idRaw = eRaw
	}
	if _, ok := numberValue(idRaw); !ok {
		fail("event id must be a positive integer")
	}
	id := posInt(map[string]any{"id": idRaw}, "id")
	reply, ok := raw["reply"].(string)
	if !ok || reply == "" {
		fail("reply must be a non-empty string")
	}
	if core.UTF16Len(reply) > core.WorkflowLimitAnswerReply {
		fail("reply exceeds %d chars", core.WorkflowLimitAnswerReply)
	}
	if core.ControlCharsRe.MatchString(reply) {
		fail("reply contains control characters")
	}
	lines := 0
	for _, line := range strings.Split(strings.ReplaceAll(reply, "\r\n", "\n"), "\n") {
		line = strings.TrimSuffix(line, "\r")
		if line != "" {
			lines++
		}
	}
	if lines < 1 || lines > core.WorkflowLimitQuestions {
		fail("reply must have 1-%d non-empty lines", core.WorkflowLimitQuestions)
	}
	return core.AnswerRequest{QuestionEventID: id, Reply: reply}, nil
}

func contains(values []string, want string) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}

func isInteger(v any) (int64, bool) {
	n, ok := numberValue(v)
	if !ok || math.Trunc(n) != n || n > 9007199254740991 || n < -9007199254740991 {
		return 0, false
	}
	return int64(n), true
}

func isISOUTCTimestamp(s string) bool {
	if !strings.HasSuffix(s, "Z") {
		return false
	}
	_, err := time.Parse(time.RFC3339Nano, s)
	return err == nil
}

func hasKey(obj map[string]any, key string) bool {
	_, ok := obj[key]
	return ok
}

func hasControl(s string) bool { return controlAnyRe.MatchString(s) }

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

// ForwardBody is the wire shape shared by the push webhook and the poll.
type ForwardBody struct {
	EventID int64          `json:"event_id"`
	Ts      string         `json:"ts"`
	Type    string         `json:"type"`
	Project string         `json:"project"`
	RunID   *string        `json:"run_id"`
	Role    string         `json:"role"`
	Source  string         `json:"source"`
	Emitter string         `json:"emitter"`
	Message string         `json:"message"`
	Payload map[string]any `json:"payload"`
}

func renderString(payload map[string]any, key string) string {
	s, _ := payload[key].(string)
	return s
}

func renderValue(value any) string {
	if value == nil {
		return ""
	}
	return fmt.Sprint(value)
}

// RenderMessage composes the one-line notification body for an event.
func RenderMessage(ev core.WorkflowEventRow, viewerURL, sessionName string) string {
	p := ev.Payload
	proj := ev.Project
	if sessionName != "" {
		proj = ev.Project + " · " + sessionName
	}
	viewer := "Open the tmux viewer in Jax OS."
	if viewerURL != "" {
		viewer = "Viewer: " + viewerURL
	}
	s := func(k string) string { return renderString(p, k) }
	switch ev.Type {
	case "run-started":
		return fmt.Sprintf("Project %s (phase %s): %s run started on %s.", proj, s("phase"), ev.Role, s("runtime"))
	case "run-finished":
		contractStatus := s("contract_status")
		if contractStatus == "cancelled" {
			return fmt.Sprintf("Project %s (phase %s): %s run cancelled: %s.", proj, s("phase"), ev.Role, s("summary"))
		}
		outcome := "no result"
		if ev.Role == "reviewer" {
			outcome = "no verdict"
			if contractStatus == "ok" && s("verdict") != "" {
				outcome = s("verdict")
			}
		} else if s("result") != "" {
			outcome = s("result")
		}
		stage := s("stage")
		diagnostic := s("diagnostic")
		stageDiag := ""
		if stage != "" || diagnostic != "" {
			stageDiag = " · " + stage + " — " + diagnostic
		}
		if contractStatus == "interrupted" {
			return fmt.Sprintf("Project %s (phase %s): %s run interrupted — %s%s.", proj, s("phase"), ev.Role, outcome, stageDiag)
		}
		reportFlag := ""
		if contractStatus == "missing" || contractStatus == "invalid" {
			reportFlag = " [report " + contractStatus + "]"
		}
		return fmt.Sprintf("Project %s (phase %s): %s run finished — %s%s, exit %s%s. Report at %s.",
			proj, s("phase"), ev.Role, outcome, stageDiag, renderValue(p["exit_code"]), reportFlag, s("report_path"))
	case "question":
		questions, _ := p["questions"].([]any)
		lines := make([]string, 0, len(questions))
		for i, raw := range questions {
			q, _ := isObj(raw)
			head := fmt.Sprintf("Q%d: %s", i+1, renderString(q, "question"))
			if multi, _ := q["multiSelect"].(bool); multi {
				head += " (choose one or more)"
			}
			opts, _ := q["options"].([]any)
			body := make([]string, 0, len(opts))
			for j, rawOpt := range opts {
				o, _ := isObj(rawOpt)
				line := fmt.Sprintf("  %d) %s", j+1, renderString(o, "label"))
				if desc := renderString(o, "description"); desc != "" {
					line += " — " + desc
				}
				body = append(body, line)
			}
			lines = append(lines, strings.Join(append([]string{head}, body...), "\n"))
		}
		return fmt.Sprintf("Project %s: the tech lead asks —\n%s\nReply to this message once, one line per question: \"1: 2\" or \"2: 1,3\"; text is also allowed after the colon.", proj, strings.Join(lines, "\n"))
	case "question-resolved":
		return fmt.Sprintf("Project %s: question %s resolved.", proj, s("tool_use_id"))
	case "attention-needed":
		return fmt.Sprintf("Project %s: the tech lead needs attention (%s). %s", proj, s("reason"), viewer)
	case "turn-stopped":
		proposal := ""
		if s("excerpt") != "" {
			proposal = " Proposal: " + s("excerpt")
		}
		return fmt.Sprintf("Project %s: tech lead turn ended.%s %s", proj, proposal, viewer)
	case "turn-started":
		return fmt.Sprintf("Project %s: tech lead turn started.", proj)
	case "tool-used":
		return fmt.Sprintf("Project %s: tool %s used.", proj, s("tool"))
	case "subagent-started":
		return fmt.Sprintf("Project %s: subagent %s started.", proj, s("agent_type"))
	case "subagent-stopped":
		return fmt.Sprintf("Project %s: subagent stopped.", proj)
	case "question-answered":
		if p["ok"] == true {
			return fmt.Sprintf("Project %s: answer injected for question #%s (ok).", proj, renderValue(p["question_event_id"]))
		}
		return fmt.Sprintf("Project %s: answer injected for question #%s (failed: %s).", proj, renderValue(p["question_event_id"]), s("error"))
	case "merge-approved":
		return fmt.Sprintf("Project %s (phase %s): %s merged into %s as %s, approved by %s.", proj, s("phase"), s("branch"), s("target"), s("merge_sha"), s("approved_by"))
	case "pr-opened":
		return fmt.Sprintf("Project %s: PR #%s opened (%s → %s). %s", proj, renderValue(p["pr_number"]), s("branch"), s("base"), s("pr_url"))
	case "gc-removed":
		return fmt.Sprintf("Project %s: worktree %s removed (branch %s, %s).", proj, s("worktree"), s("branch"), s("reason"))
	case "builder-launched":
		return fmt.Sprintf("Project %s: builder launched on %s (%s).", proj, s("runtime_model"), s("model"))
	case "mission-status-updated":
		return fmt.Sprintf("Project %s: mission status updated.", proj)
	case "mission-finished":
		return fmt.Sprintf("Project %s: mission finished.", proj)
	}
	return ""
}

// ToForwardBody projects one stored row into the shared forward shape.
func ToForwardBody(row core.WorkflowEventRow, viewerURL, sessionName string) ForwardBody {
	message := RenderMessage(row, viewerURL, sessionName)
	if row.Type == "question" || row.Type == "turn-stopped" || row.Type == "attention-needed" {
		message = fmt.Sprintf("Workflow event #%d\n%s", row.ID, message)
	}
	return ForwardBody{
		EventID: row.ID,
		Ts:      row.Ts,
		Type:    row.Type,
		Project: row.Project,
		RunID:   row.RunID,
		Role:    row.Role,
		Source:  row.Source,
		Emitter: row.Emitter,
		Message: message,
		Payload: core.ProjectPayload(row.Type, row.Payload),
	}
}
