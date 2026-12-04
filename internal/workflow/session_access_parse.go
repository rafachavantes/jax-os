package workflow

import (
	"encoding/json"
	"errors"
	"net/url"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

var sessionTargetQueryFields = map[string]bool{
	"kind": true, "project": true, "harnessSession": true, "pane": true,
	"incarnation": true, "session": true, "expectedTarget": true, "expectedIncarnation": true,
}

type SessionAccessQuery struct {
	Selector SessionAccessSelector
	Expected *ExpectedSessionTarget
}

func ptrEqual(a, b *string) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == *b
}

// ParseTargetQuery applies the target endpoint's strict query grammar.
func ParseTargetQuery(u *url.URL) (SessionAccessQuery, bool) {
	if u == nil || len(u.RawQuery) > SessionQueryCap {
		return SessionAccessQuery{}, false
	}
	values, err := url.ParseQuery(u.RawQuery)
	if err != nil {
		return SessionAccessQuery{}, false
	}
	fields := make(map[string]string, len(values))
	for key, all := range values {
		if !sessionTargetQueryFields[key] || len(all) != 1 {
			return SessionAccessQuery{}, false
		}
		fields[key] = all[0]
	}
	selector, ok := SessionAccessSelectorValue(fields)
	if !ok {
		return SessionAccessQuery{}, false
	}
	if selector.Kind == "card" {
		if _, present := fields["session"]; present {
			return SessionAccessQuery{}, false
		}
	} else {
		for _, key := range []string{"project", "harnessSession", "pane", "incarnation"} {
			if _, present := fields[key]; present {
				return SessionAccessQuery{}, false
			}
		}
	}
	target, targetPresent := fields["expectedTarget"]
	incarnation, incPresent := fields["expectedIncarnation"]
	if targetPresent != incPresent {
		return SessionAccessQuery{}, false
	}
	for key := range fields {
		if strings.HasPrefix(key, "expected") && key != "expectedTarget" && key != "expectedIncarnation" {
			return SessionAccessQuery{}, false
		}
	}
	query := SessionAccessQuery{Selector: selector}
	if targetPresent {
		if !TargetRe.MatchString(target) || len(target) > 35 || !core.IncarnationRe.MatchString(incarnation) {
			return SessionAccessQuery{}, false
		}
		query.Expected = &ExpectedSessionTarget{Target: target, Incarnation: incarnation}
	}
	return query, true
}

type TakeControlParse struct {
	Kind     string // "exact" or "legacy"
	Selector SessionAccessSelector
	Expected ExpectedSessionTarget
}

// ParseTakeControlBody parses the exact `{selector, expected}` shape or the
// legacy `{session}` shape. Mixing them is refused, never guessed at.
func ParseTakeControlBody(obj map[string]json.RawMessage) (TakeControlParse, bool) {
	if _, hasSelector := obj["selector"]; !hasSelector {
		if _, hasExpected := obj["expected"]; hasExpected {
			return TakeControlParse{}, false
		}
		return TakeControlParse{Kind: "legacy"}, true
	}
	if _, hasSession := obj["session"]; hasSession {
		return TakeControlParse{}, false
	}
	selector, ok := SessionAccessSelectorRaw(obj["selector"])
	if !ok {
		return TakeControlParse{}, false
	}
	expected, ok := expectedTargetRaw(obj["expected"])
	if !ok {
		return TakeControlParse{}, false
	}
	return TakeControlParse{Kind: "exact", Selector: selector, Expected: expected}, true
}

func SessionAccessSelectorRaw(raw json.RawMessage) (SessionAccessSelector, bool) {
	var decoded any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		return SessionAccessSelector{}, false
	}
	obj, ok := decoded.(map[string]any)
	if !ok {
		return SessionAccessSelector{}, false
	}
	return SessionAccessSelectorValue(obj)
}

func expectedTargetRaw(raw json.RawMessage) (ExpectedSessionTarget, bool) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || len(obj) != 2 {
		return ExpectedSessionTarget{}, false
	}
	targetRaw, hasTarget := obj["target"]
	incRaw, hasInc := obj["incarnation"]
	if !hasTarget || !hasInc {
		return ExpectedSessionTarget{}, false
	}
	var target, incarnation string
	if err := json.Unmarshal(targetRaw, &target); err != nil || len(target) > 35 || !TargetRe.MatchString(target) {
		return ExpectedSessionTarget{}, false
	}
	if err := json.Unmarshal(incRaw, &incarnation); err != nil || !core.IncarnationRe.MatchString(incarnation) {
		return ExpectedSessionTarget{}, false
	}
	return ExpectedSessionTarget{Target: target, Incarnation: incarnation}, true
}

// BuildTtydFrameURL assembles the one frame URL from a validated native target.
func BuildTtydFrameURL(base, target string) (string, error) {
	if !TargetRe.MatchString(target) || len(target) > 35 {
		return "", errors.New("invalid target")
	}
	parsed, err := url.Parse(base)
	if err != nil {
		return "", errors.New("invalid base")
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return "", errors.New("invalid base")
	}
	if parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
		return "", errors.New("invalid base")
	}
	if !strings.HasSuffix(parsed.Path, "/") {
		parsed.Path += "/"
	}
	query := url.Values{}
	query.Set("arg", target)
	query.Set("disableReconnect", "true")
	parsed.RawQuery = query.Encode()
	return parsed.String(), nil
}
