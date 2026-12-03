package httpapi

import (
	"encoding/json"
	"net/http"
	"regexp"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

var (
	paneRe        = regexp.MustCompile(`^%[0-9]{1,10}$`)
	incarnationRe = regexp.MustCompile(`^[0-9]{1,10}:[0-9]{1,20}$`)
	targetRe      = regexp.MustCompile(`^\$[0-9]{1,10}:@[0-9]{1,10}\.%[0-9]{1,10}$`)
	controlChars  = regexp.MustCompile(`[\x00-\x1f]`)
)

func boundedText(value string, cap int) bool {
	return value != "" && len(value) <= cap && !controlChars.MatchString(value)
}

type releaseSelector struct {
	Kind           string
	Project        string
	HarnessSession *string
	Pane           string
	Incarnation    string
	Session        string
}

func parseReleaseSelector(raw json.RawMessage) (*releaseSelector, bool) {
	fields, ok := strictEntries(raw)
	if !ok {
		return nil, false
	}
	switch fields["kind"] {
	case "card":
		project := fields["project"]
		if !boundedText(project, 256) || !paneRe.MatchString(fields["pane"]) || !incarnationRe.MatchString(fields["incarnation"]) {
			return nil, false
		}
		selector := &releaseSelector{Kind: "card", Project: project, Pane: fields["pane"], Incarnation: fields["incarnation"]}
		harness, present := fields["harnessSession"]
		if present && harness != "" {
			if !boundedText(harness, 512) {
				return nil, false
			}
			value := harness
			selector.HarnessSession = &value
		}
		return selector, true
	case "tmux":
		session := fields["session"]
		if !boundedText(session, 256) {
			return nil, false
		}
		return &releaseSelector{Kind: "tmux", Session: session}, true
	}
	return nil, false
}

// strictEntries accepts only an object whose values are strings or null.
func strictEntries(raw json.RawMessage) (map[string]string, bool) {
	obj, ok := parsePlainObject(raw)
	if !ok {
		return nil, false
	}
	out := make(map[string]string, len(obj))
	for key, value := range obj {
		if string(value) == "null" {
			out[key] = ""
			continue
		}
		decoded, ok := decodeStrictString(value)
		if !ok {
			return nil, false
		}
		out[key] = decoded
	}
	return out, true
}

func parseExpectedTarget(raw json.RawMessage) (string, string, bool) {
	obj, ok := parsePlainObject(raw)
	if !ok {
		return "", "", false
	}
	targetRaw, hasTarget := obj["target"]
	incarnationRaw, hasIncarnation := obj["incarnation"]
	if len(obj) != 2 || !hasTarget || !hasIncarnation {
		return "", "", false
	}
	target, ok := decodeStrictString(targetRaw)
	if !ok || len(target) > 35 || !targetRe.MatchString(target) {
		return "", "", false
	}
	incarnation, ok := decodeStrictString(incarnationRaw)
	if !ok || !incarnationRe.MatchString(incarnation) {
		return "", "", false
	}
	return target, incarnation, true
}

// parseExactControl returns either the exact shape or the legacy session shape.
func parseExactControl(obj map[string]json.RawMessage) (selector *releaseSelector, target, incarnation string, legacy, ok bool) {
	selectorRaw, hasSelector := obj["selector"]
	if !hasSelector {
		if _, hasExpected := obj["expected"]; hasExpected {
			return nil, "", "", false, false
		}
		return nil, "", "", true, true
	}
	if _, hasSession := obj["session"]; hasSession {
		return nil, "", "", false, false
	}
	selector, ok = parseReleaseSelector(selectorRaw)
	if !ok {
		return nil, "", "", false, false
	}
	expectedRaw, hasExpected := obj["expected"]
	if !hasExpected {
		return nil, "", "", false, false
	}
	target, incarnation, ok = parseExpectedTarget(expectedRaw)
	if !ok {
		return nil, "", "", false, false
	}
	return selector, target, incarnation, false, true
}

func (s *Server) handleTmuxPanesTail(w http.ResponseWriter, r *http.Request) {
	tails, err := host.CapturePanesTail(r.Context(), s.hostRunner)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, tails)
}

func (s *Server) handleTmuxReleaseControl(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	selector, target, incarnation, legacy, ok := parseExactControl(obj)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	entry := db.MutationEntry{"ts": core.FormatTS(s.opts.Now()), "kind": "release-control"}
	if legacy {
		session, ok := decodeStrictString(obj["session"])
		if !ok || !boundedTextRaw(session, 256) {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		entry["session"] = session
	} else {
		if selector.Kind == "tmux" {
			entry["session"] = selector.Session
		} else {
			entry["session"] = selector.Project
			entry["project"] = selector.Project
			entry["harnessSession"] = selector.HarnessSession
			entry["pane"] = selector.Pane
			entry["incarnation"] = selector.Incarnation
		}
		entry["selector"] = selector.Kind
		entry["target"] = target
		entry["targetIncarnation"] = incarnation
		entry["targetPresent"] = "unverified"
	}
	if _, err := db.InsertMutation(r.Context(), s.opts.DB.Writer(), entry, s.opts.Now()); err != nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok": false, "code": "audit-unavailable", "effect": "not-applied", "audit": "unavailable",
			"error": "control record unavailable",
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

// boundedTextRaw mirrors boundedString(session, 256): non-empty, <= cap bytes,
// with no control-character filter.
func boundedTextRaw(value string, cap int) bool {
	return value != "" && len(value) <= cap
}
