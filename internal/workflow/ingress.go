package workflow

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// Ingress validation for POST /api/workflow/events — the event matrix as
// code. Pure: body in, normalized event or a reason out. Every check is a hard
// reject (no trimming, no defaults beyond run_id=null / payload={}).

var (
	tokenRe        = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
	tmuxTargetRe   = regexp.MustCompile(`^[\x21-\x7e]+$`)
	projectLabelRe = regexp.MustCompile(`^[\x20-\x7e]{1,64}$`)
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

func contains(values []string, want string) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}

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
	lines := len(strings.FieldsFunc(reply, func(r rune) bool { return r == '\r' || r == '\n' }))
	if lines < 1 || lines > core.WorkflowLimitQuestions {
		fail("reply must have 1-%d non-empty lines", core.WorkflowLimitQuestions)
	}
	return core.AnswerRequest{QuestionEventID: id, Reply: reply}, nil
}
