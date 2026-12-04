package hook

import (
	"context"
	"regexp"
	"strings"
	"sync"

	"github.com/rafachavantes/jax-os/internal/core"
)

const messageTailMax = 2000

var (
	capsuleRe = sync.OnceValue(func() *regexp.Regexp {
		return regexp.MustCompile(`^\[JAXFLOW: (done|needs_input|blocked|waiting ~?\d{1,3}[mh])\]`)
	})
	durationRe = sync.OnceValue(func() *regexp.Regexp {
		return regexp.MustCompile(`waiting ~?(\d{1,3})([mh])`)
	})
	mergeQuestionRe = sync.OnceValue(func() *regexp.Regexp {
		return regexp.MustCompile(
			"(?i:posso mergear|may i merge) `([A-Za-z0-9._/-]{1,200})`" +
				"(?: \\(`([0-9a-f]{7,40})`\\))? (?:em|into) `([A-Za-z0-9._/-]{1,200})`[^\\n?]*\\?")
	})
	gitSHARe = sync.OnceValue(func() *regexp.Regexp {
		return regexp.MustCompile(`^[0-9a-f]{40}$`)
	})
)

// classifyTurnStopped decides only the capsule rung; every other rung is the
// server's. Redaction runs once on the whole message before slicing.
func classifyTurnStopped(message any) (map[string]any, string) {
	text, ok := message.(string)
	if !ok || text == "" {
		return map[string]any{}, "behavioral"
	}
	stripped := core.RedactSecrets(strings.TrimSpace(text))
	if stripped == "" {
		return map[string]any{}, "behavioral"
	}
	prefix := truncateRunes(stripped, 64)
	match := capsuleRe().FindStringSubmatch(prefix)
	if match == nil {
		return map[string]any{"message_tail": tailRunes(stripped, messageTailMax)}, "behavioral"
	}
	tag := match[1]
	var payload map[string]any
	if strings.HasPrefix(tag, "waiting") {
		duration := durationRe().FindStringSubmatch(tag)
		if duration == nil {
			return map[string]any{"message_tail": tailRunes(stripped, messageTailMax)}, "behavioral"
		}
		n, unit := atoi(duration[1]), duration[2]
		bound := 480
		if unit == "h" {
			bound = 8
		}
		if n < 1 || n > bound {
			return map[string]any{"message_tail": tailRunes(stripped, messageTailMax)}, "behavioral"
		}
		minutes := n
		if unit == "h" {
			minutes = n * 60
		}
		payload = map[string]any{
			"capsule_status": "waiting", "capsule_minutes": minutes, "capsule_rule": "tag",
		}
	} else {
		payload = map[string]any{"capsule_status": tag, "capsule_rule": "tag"}
	}
	head := truncateRunes(stripped, len([]rune(stripped)))
	_ = head
	rest := stripLeadingSpaceAfter(stripped, match[0])
	excerpt := truncateRunes(strings.SplitN(rest, "\n", 2)[0], 200)
	if excerpt != "" {
		payload["excerpt"] = excerpt
	}
	return payload, "deterministic"
}

// stripLeadingSpaceAfter removes the matched tag prefix and then trims the
// ECMAScript-equivalent leading whitespace Python's str.lstrip removed.
func stripLeadingSpaceAfter(text, tag string) string {
	rest := strings.TrimPrefix(text, tag)
	return strings.TrimLeftFunc(rest, core.IsJSWhitespace)
}

func findMergeQuestion(text string) (string, string, bool) {
	matches := mergeQuestionRe().FindAllStringSubmatch(text, -1)
	if len(matches) == 0 {
		return "", "", false
	}
	last := matches[len(matches)-1]
	return last[1], last[3], true
}

func stopPayload(mode string, payload map[string]any, run Runner) (map[string]any, string) {
	eventPayload, source := classifyTurnStopped(payload["last_assistant_message"])
	text := turnText(mode, payload)
	if branch, target, found := findMergeQuestion(core.RedactSecrets(text)); found {
		sha := mergeHeadSHA(branch, stringField(payload, "cwd"), run)
		var shaValue any
		if sha != "" {
			shaValue = sha
		}
		return map[string]any{
			"capsule_status": "needs_input", "capsule_rule": "merge-question", "capsule_attempts": 0,
			"merge_ask": 1, "merge_branch": branch, "merge_target": target,
			"merge_head_sha": shaValue,
		}, "deterministic"
	}
	if len(eventPayload) > 0 {
		eventPayload["merge_ask"] = 0
	}
	return eventPayload, source
}

func turnText(mode string, payload map[string]any) string {
	last := stringField(payload, "last_assistant_message")
	if mode == "claude-stop" {
		if path := stringField(payload, "transcript_path"); path != "" {
			if text, ok := transcriptTurnText(path); ok && text != "" {
				return text + "\n" + last
			}
		}
	}
	return last
}

func mergeHeadSHA(branch, cwd string, run Runner) string {
	if strings.HasPrefix(branch, "-") {
		return ""
	}
	result, err := run(context.Background(), []string{"git", "rev-parse", "--verify", branch + "^{commit}"}, cwd)
	if err != nil || result.Code != 0 {
		return ""
	}
	sha := strings.TrimSpace(result.Stdout)
	if !gitSHARe().MatchString(sha) {
		return ""
	}
	return sha
}

func tailRunes(text string, limit int) string {
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[len(runes)-limit:])
}

func atoi(s string) int {
	value := 0
	for _, r := range s {
		if r < '0' || r > '9' {
			return 0
		}
		value = value*10 + int(r-'0')
	}
	return value
}
